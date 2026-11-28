"""
Cheaper leapfrog step on the neural-network surrogate (2026-11-27, note 46): the three library changes and
what they must keep.

1. ``Normal(mean=, cov=)`` factorises the covariance once (Cholesky at construction, ``cho_solve`` with
   ``check_finite=False`` per call); the factor is kept out of ``__dict__`` and out of the pickle.
2. ``Evaluator.vjp_from_output(x, vector_function)``: the gradient ``J(x)^T vector_function(y(x))`` in one
   recorded pass for ``PyTorchNNEvaluator``; the base-class default is the pre-2026-11-27 computation of
   ``AlgorithmBase._compute_surrogate_log_likelihood_gradient`` (``__call__``, then ``vjp`` or ``jacobian``).
3. ``PyTorchNNEvaluator.jacobian`` / ``vjp`` work in the model's own precision (float32 for a network built
   here) without converting the weights per call; a float64 model stays float64.

Pinned here: (a) ``Normal`` against ``np.linalg.solve`` (random SPD and condition number ~1e8), non-finite
input does not raise, a non-symmetric or indefinite covariance raises; (b) the new gradient against the
pre-change path (float64 network, relative 1e-5) and against finite differences; (c) the averaged
evaluator's gradient is the one of its own values; (d) pickles: no larger than before, pickles written by
the library at d2cb8eb load; (e) a float64 model stays float64.
"""

from __future__ import annotations

import base64
import copy
import pickle
import zlib
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from surrDAMH.configuration import normalize_for_comparison
from surrDAMH.distributions.normal import Normal
from surrDAMH.modules.algorithms import AlgorithmBase
from surrDAMH.modules.error_model import ErrorModel, corrected_likelihood
from surrDAMH.surrogates.parent import Evaluator
from surrDAMH.surrogates.torch_perceptron_minibatches import PyTorchMLP, PyTorchNNEvaluator

pytestmark = pytest.mark.unit


def _spd(n: int, condition: float, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    q, _ = np.linalg.qr(rng.normal(size=(n, n)))
    eigenvalues = np.logspace(0.0, np.log10(condition), n)
    cov = (q * eigenvalues) @ q.T
    return 0.5 * (cov + cov.T)


def _relative_error(value, reference) -> float:
    return float(np.linalg.norm(np.asarray(value) - reference) / np.linalg.norm(reference))


# ---------------------------------------------------------------------------------------------
# (a) Normal with a full covariance
# ---------------------------------------------------------------------------------------------

@pytest.mark.parametrize("condition, tolerance", [(10.0, 1e-12), (1e8, 1e-6)], ids=["cond1e1", "cond1e8"])
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_full_covariance_matches_linalg_solve(condition, tolerance, seed):
    n = 40
    cov = _spd(n, condition, seed)
    rng = np.random.default_rng(100 + seed)
    mean = rng.normal(size=n)
    normal = Normal(mean=mean, cov=cov)
    for _ in range(5):
        sample = mean + rng.normal(size=n)
        v = mean - sample
        reference = np.linalg.solve(cov, v)
        assert _relative_error(normal.grad_logpdf(sample), reference) < tolerance
        logpdf = normal.logpdf(sample)
        assert abs(logpdf - (-0.5 * np.dot(v, reference))) <= tolerance * abs(logpdf)


@pytest.mark.parametrize("value", [np.inf, -np.inf, np.nan])
def test_full_covariance_nonfinite_sample_does_not_raise(value):
    normal = Normal(mean=np.zeros(4), cov=_spd(4, 10.0, 3))
    sample = np.array([0.1, value, 0.2, 0.3])
    assert not np.isfinite(normal.logpdf(sample))
    assert not np.all(np.isfinite(normal.grad_logpdf(sample)))
    # the 2-D (1, n) observation layout too (``sample.ravel()``)
    assert not np.isfinite(normal.logpdf(sample.reshape(1, -1)))


def test_non_symmetric_covariance_raises():
    cov = _spd(3, 10.0, 4)
    cov[0, 2] += 1e-3
    with pytest.raises(ValueError, match="symmetric"):
        Normal(mean=np.zeros(3), cov=cov)


@pytest.mark.parametrize("cov", [np.diag([1.0, -1.0, 2.0]), np.zeros((3, 3)), np.ones((3, 3))],
                         ids=["indefinite", "zero", "singular"])
def test_not_positive_definite_covariance_raises(cov):
    with pytest.raises(ValueError, match="positive definite"):
        Normal(mean=np.zeros(3), cov=cov)


@pytest.mark.parametrize("cov", [np.ones((3, 2)), np.array([[1.0, np.nan], [np.nan, 1.0]])],
                         ids=["not_square", "nan"])
def test_malformed_covariance_raises(cov):
    with pytest.raises(ValueError, match="covariance"):
        Normal(mean=np.zeros(cov.shape[0]), cov=cov)


def test_scalar_and_diagonal_branches_unchanged():
    sample = np.array([0.3, -0.2, 1.0])
    for normal in (Normal(mean=np.zeros(3), sd=0.5), Normal(mean=np.zeros(3), sd=np.array([0.5, 1.0, 2.0]))):
        assert "cov" not in normal.__dict__
        np.testing.assert_array_equal(normal.grad_logpdf(sample), -sample / normal.sd ** 2)


def test_corrected_normal_factorises_once_and_keeps_its_methods(monkeypatch):
    import surrDAMH.distributions.normal as normal_module
    calls = []
    original = normal_module.cho_factor

    def counting(*args, **kwargs):
        calls.append(1)
        return original(*args, **kwargs)

    monkeypatch.setattr(normal_module, "cho_factor", counting)
    noise = _spd(5, 50.0, 5)
    likelihood = Normal(mean=np.arange(5.0), cov=noise)
    calls.clear()
    error_model = ErrorModel(bias=0.1 * np.ones(5), cov=0.2 * np.eye(5))
    corrected = corrected_likelihood(likelihood, error_model)
    assert len(calls) == 1
    # CorrectedNormal's own logpdf (with log_normalization) / grad_logpdf, not the instance-bound ones
    assert "logpdf" not in corrected.__dict__ and "grad_logpdf" not in corrected.__dict__
    sample = np.linspace(-1.0, 1.0, 5)
    v = corrected.mean - sample
    reference = np.linalg.solve(corrected.cov, v)
    np.testing.assert_allclose(corrected.grad_logpdf(sample), reference, rtol=1e-12)
    np.testing.assert_allclose(corrected.logpdf(sample), -0.5 * v @ reference + corrected.log_normalization,
                               rtol=1e-12)
    # the parent's factor and CorrectedNormal's are the same object (no second factorisation)
    assert corrected._cho is corrected._cov_factor
    restored = pickle.loads(pickle.dumps(corrected))
    assert restored.logpdf(sample) == corrected.logpdf(sample)
    np.testing.assert_array_equal(restored.grad_logpdf(sample), corrected.grad_logpdf(sample))


# ---------------------------------------------------------------------------------------------
# (d) pickles: size and pickles written by the library at d2cb8eb
# ---------------------------------------------------------------------------------------------

#: ``pickle.dumps(Normal(mean=[0.5, -1, 2], cov=_OLD_COV))`` written by the library at commit d2cb8eb
#: (zlib + base64); 623 bytes.
_OLD_COV = np.array([[2.0, 0.3, -0.1], [0.3, 1.5, 0.2], [-0.1, 0.2, 1.1]])
_OLD_NORMAL_PICKLE = (
    "eNqFUbFOAkEQBQ6QCCFWhpjQWGFzFjYWJmgwkXjxCn/gsne3cJvc7ZG9XRIKEy1ASbZjLPRPrKit/QE/ATs7XW5BMJI4xc7OvPdmZmdv849+"
    "LpOarCeCsfOzq7bpk4Qz4gpOYpqYNGYRCkEWbX2ZwMEd3EBDVn0SYZooktNhGMNYbjuEEu4g1k1SRj7CiILcpSLqDUzHixk2IxFyghhDA5AV"
    "h2FP9eBMeFwVloWUCXKL+poyASszhFbWhXu4hoaVtYwhBBVZ8Pmgh+eSXOcYxg8aNWT2BGzbvvxSlh5WhoM7btX0G9+b2s+m2mdOQcEyl/hw"
    "0ZzplAhKQTmoztsGO+tNa/+VyVJQExhe3IcNFSxjlNZoLzVHqb01n5/m9jJdxhr+XORff/Df8Ucz7VkM427P74AsuYKoxdJELa+LOeKcqe0E"
    "hqx7KPREiDh2NNdJf6CPGFE5GKn5ZLnLkL+AIThUqv2Vag3bIDVYP9GSvZVE5f5ShWt+AwCt6Us=")
#: ``pickle.dumps`` of ``PyTorchNNEvaluator(2, 2, PyTorchMLP(2, 2, (3,), "silu", seed=5),
#: output_mean=[0.1, -0.2], output_scale=[0.3, 0.4])`` written at d2cb8eb (zlib + base64); 2922 bytes.
_OLD_EVALUATOR_PICKLE = (
    "eNrVVt9rHEUcv729/OAu16QJTWvij4qIF8QjP2qaQnNB01ZxkzM2CvegDLO7czdr9nZvZ2cTrhCJD6mJjBTsCK34KCIi+OCjkApKkZKCf4MI"
    "Ij4I+lQaqN/dvUvuklSfVLJw9535/prvfOf7+c6spT5CmUT0iVE/YOzCC/Mv58OBW8Gc+HnuMoOiGmEGqXHmOqhqOZaOuUGJL0X/Qv31UKFY"
    "vLiM7QCDtrwuR96VqzInso6LapjhKuGE+VJLil7guLpP2DLmlutEvI6qaxJb0oRIN5zNzy3sOenmDMOKTkVuikyru1UpupEelMuNyTByIDoI"
    "1Ld8ThzelCGfcHlNigGkY2NpBTMT1RhB1HWXYAMZw7VtYsTRiMyrzCSMmBcsg4chXJaid88sNqGDIXsQWT4qB7bdLpZFcQyVXXZAf6idi1Ys"
    "TlFoV2lqPLpPA9sruO4jA0N8ZkOnf1dnbwux5PGDkkPWOI58DqeKTNhfm/mJVsF+30PIdrH5dxrDBzVcv32FbgTnHNgkOqsuh/AVly2B76i+"
    "8o6Tb4jzhutwOHHCpEgvEi+Ao7SwvVsQtGeTZlcl7YXf8WuSDkTu6amYDBXpcDx6LCZPxOTJmDwVk6dj8kxMRmLybEyeC4tOGZXi5IHIbIgK"
    "Q1idc/FgX0g50blCrArlUvTEtijglh2iBDGiB5Zt7tUvGNO5FgFUrO8ytDwOAkBObO8DwRUiRV+c3zJzq0ivAyxB68WMkkisJd9P2zufXLp3"
    "+u3PFx7JryXnf1Xhf9VL5Ep9gOkac7kLJY6WQ1y4jqeAQikLEtvi3CaIOKaFHS+5UUoDk9drBPnWFeJ76qqXypU6gOlTl3GvQ0uWVJhZDvc6"
    "tVQpFfpwnYrXpaWCANbMlbpC5ThkL2FEW0hfgsD5YsxMe0q0ytjo5NTzk2Pj5ya92KdRCzxV6yxyL/UaeHrLS+zXU3C+M+5Sia3Tvxe+fbPr"
    "Vt/6wMzPn/1S2Dl5aiZ7J31LrsvLUktoqpa8Cn1FU67KzehIOfA3otF7MBIp3cJQlEW6kKOLsw+OagYnJyampkZH2zKoHpLBph5kUG1k8Avl"
    "z61PL35Z+O1ebi9r61JT1g/NWPBvYk1kLAeVCeYBI9F10OMGvIWhBrpQxqDDHEAjhqYdXyNwpovW3Bv/ZYsQXZZTs7FB5GYY4LikL7X3Aqo1"
    "Kuxow/TsOHxn/hmmDb0WmI6c6J8xvro/PfL1jek/7uxsfVA5X7h97p1Cs+CSmgowVR8GU4qaCL1/lJN3dqK9xyUfkrxQD5KXbCTvwxvfTP80"
    "cmxmN1n/EzppXVPpFS0Z6EGg+yINRQ/oNGyrBg+dxixMZQjcDAC3dZ6llmkSB9m4Hr3+oMOIdBtofcsOJMCnaVklGNiDTlCt1fPIcBnJVwMb"
    "bn/GcB0uVbgs4XHgcxZErzPREWmGrwkzVrkOuVqXs4oeZSanKWHi6PeiwwwPPTRJls/IzY1YqgrlvCwWi688gC/60xJc6puz3Xe3t6fvbs9t"
    "Qar1qCFF+4KXGJH0O3o7XIT+0LrEj2D08c2bBTAsREbZwCeowrBpwfPFlxuBnv8Lpizzvw==")


def _old_pickle(text: str) -> bytes:
    return zlib.decompress(base64.b64decode(text))


def test_normal_pickle_is_no_larger_and_old_pickles_load():
    old_bytes = _old_pickle(_OLD_NORMAL_PICKLE)
    mean = np.array([0.5, -1.0, 2.0])
    normal = Normal(mean=mean, cov=_OLD_COV)
    new_bytes = pickle.dumps(normal)
    assert len(new_bytes) <= len(old_bytes)
    sample = np.array([0.1, 0.2, 0.3])
    old = pickle.loads(old_bytes)
    assert old.logpdf(sample) == normal.logpdf(sample)
    np.testing.assert_array_equal(old.grad_logpdf(sample), normal.grad_logpdf(sample))
    round_trip = pickle.loads(new_bytes)
    assert round_trip.logpdf(sample) == normal.logpdf(sample)
    for copied in (copy.copy(normal), copy.deepcopy(normal)):
        assert copied.logpdf(sample) == normal.logpdf(sample)
    # the cross-rank configuration fingerprint (normalize_for_comparison of __dict__) is that of d2cb8eb
    assert set(normal.__dict__) == set(old.__dict__)
    assert normalize_for_comparison(normal) == normalize_for_comparison(old)


def test_evaluator_pickle_is_no_larger_and_old_pickles_load():
    old_bytes = _old_pickle(_OLD_EVALUATOR_PICKLE)
    old = pickle.loads(old_bytes)
    assert type(old) is PyTorchNNEvaluator
    x = np.array([0.3, -0.7])
    # values printed by the library at d2cb8eb for this evaluator (float32 path, unchanged)
    np.testing.assert_array_equal(old(x[None])[0], np.array([0.13338938355445862, 0.021498173475265503],
                                                            dtype=np.float32))
    likelihood = Normal(mean=np.array([0.2, 0.0]), sd=0.1)
    gradient = old.vjp_from_output(x, lambda y: -likelihood.grad_logpdf(y))
    assert gradient.shape == (2,) and np.all(np.isfinite(gradient))
    old.vjp(x, np.ones(2))
    old.jacobian(x)
    rebuilt = PyTorchNNEvaluator(2, 2, old.model, output_mean=old.output_mean, output_scale=old.output_scale)
    assert len(pickle.dumps(rebuilt)) <= len(old_bytes)
    assert len(pickle.dumps(old)) <= len(old_bytes)


# ---------------------------------------------------------------------------------------------
# (b) the new gradient against the pre-change path and finite differences
# ---------------------------------------------------------------------------------------------

def _network_evaluator(seed=0, no_parameters=6, no_observations=5, hidden=(16, 16)):
    rng = np.random.default_rng(seed)
    model = PyTorchMLP(no_parameters, no_observations, hidden, "silu", seed=seed)
    return PyTorchNNEvaluator(no_parameters, no_observations, model,
                              output_mean=rng.normal(size=no_observations),
                              output_scale=0.5 + rng.uniform(size=no_observations))


def _likelihood(evaluator, seed=0):
    m = evaluator.no_observations
    rng = np.random.default_rng(50 + seed)
    return Normal(mean=rng.normal(size=m), cov=0.05 * _spd(m, 20.0, seed))


def _float64_reference(evaluator, x, likelihood):
    """The pre-2026-11-27 path: value from ``__call__``, vector from it, ``vjp`` in a float64 copy of the
    network (what ``vjp`` did with ``model.double()``); returns (gradient, float64 forward function)."""
    model = copy.deepcopy(evaluator.model).double()
    scale = torch.tensor(evaluator.output_scale, dtype=torch.float64)
    mean = torch.tensor(evaluator.output_mean, dtype=torch.float64)

    def forward(point):
        return model(point).reshape(evaluator.no_observations) * scale + mean

    vector = -likelihood.grad_logpdf(evaluator(np.array([x]))[0])
    point = torch.tensor(np.asarray(x, dtype=np.float32), dtype=torch.float64, requires_grad=True)
    gradient = torch.autograd.grad(forward(point), point,
                                   grad_outputs=torch.tensor(np.asarray(vector, dtype=np.float32),
                                                             dtype=torch.float64))[0]
    return gradient.numpy(), forward


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_network_gradient_matches_the_pre_change_path_and_finite_differences(seed):
    evaluator = _network_evaluator(seed)
    likelihood = _likelihood(evaluator, seed)
    x = np.random.default_rng(seed).normal(size=evaluator.no_parameters)
    gradient = evaluator.vjp_from_output(x, lambda y: -likelihood.grad_logpdf(y))
    assert gradient.shape == (evaluator.no_parameters,)
    reference, forward = _float64_reference(evaluator, x, likelihood)
    assert _relative_error(gradient, reference) < 1e-5
    # and the algorithm's gradient function is this method
    fake_self = SimpleNamespace(conf=SimpleNamespace(transform_before_surrogate=False),
                                surrogate_evaluator=evaluator, likelihood_surrogate=likelihood)
    np.testing.assert_array_equal(AlgorithmBase._compute_surrogate_log_likelihood_gradient(fake_self, x), gradient)

    # central finite differences of -log L(G(x)) on the float64 copy of the network
    def potential(point):
        with torch.no_grad():
            value = forward(torch.tensor(point, dtype=torch.float64)).numpy()
        return -likelihood.logpdf(value)

    h = 1e-6
    finite_differences = np.array([(potential(x + h * e) - potential(x - h * e)) / (2 * h)
                                   for e in np.eye(evaluator.no_parameters)])
    assert _relative_error(gradient, finite_differences) < 1e-4


class _JacobianOnly(Evaluator):
    def __init__(self, A):
        super().__init__(A.shape[1], A.shape[0])
        self.A = A

    def __call__(self, datapoints):
        return np.tanh(np.asarray(datapoints, dtype=float) @ self.A.T)

    def jacobian(self, datapoints):
        x = np.asarray(datapoints, dtype=float).reshape(-1)
        y = np.tanh(self.A @ x)
        return (1.0 - y ** 2)[:, None] * self.A, y


class _WithVjp(_JacobianOnly):
    def vjp(self, datapoint, vector):
        jacobian, evaluation = self.jacobian(datapoint)
        return jacobian.T @ vector, 1.0001 * evaluation  # the returned evaluation must not be used


@pytest.mark.parametrize("cls", [_JacobianOnly, _WithVjp])
def test_base_class_default_is_the_pre_change_computation_bit_for_bit(cls):
    rng = np.random.default_rng(7)
    evaluator = cls(rng.normal(size=(4, 3)))
    likelihood = Normal(mean=rng.normal(size=4), cov=_spd(4, 30.0, 7))
    for _ in range(5):
        x = rng.normal(size=3)
        evaluation = evaluator(np.array([x]))[0]
        vector = -likelihood.grad_logpdf(evaluation)
        try:
            expected, _ = evaluator.vjp(np.array(x), vector)
        except NotImplementedError:
            jacobian, evaluation = evaluator.jacobian(np.array(x))
            expected = - jacobian.T @ likelihood.grad_logpdf(evaluation)
        got = evaluator.vjp_from_output(x, lambda y: -likelihood.grad_logpdf(y))
        np.testing.assert_array_equal(got, expected)


# ---------------------------------------------------------------------------------------------
# (c) the averaged evaluator's gradient is the one of its own values
# ---------------------------------------------------------------------------------------------

def test_averaged_network_gradient_is_that_of_its_values():
    first, second = _network_evaluator(3), _network_evaluator(4)
    second.output_mean, second.output_scale = first.output_mean.copy(), first.output_scale.copy()
    states = [first.averageable_state(), second.averageable_state()]
    averaged = first.with_averageable_state({name: 0.5 * (states[0][name] + states[1][name]) for name in states[0]})
    likelihood = _likelihood(averaged, 3)
    rng = np.random.default_rng(3)
    for _ in range(3):
        x = rng.normal(size=averaged.no_parameters)
        gradient = averaged.vjp_from_output(x, lambda y: -likelihood.grad_logpdf(y))
        reference, forward = _float64_reference(averaged, x, likelihood)
        assert _relative_error(gradient, reference) < 1e-5
        with torch.no_grad():
            values64 = forward(torch.tensor(x, dtype=torch.float64)).numpy()
        np.testing.assert_allclose(averaged(x[None])[0], values64, rtol=1e-5, atol=1e-6)
        for component in (first, second):
            other = component.vjp_from_output(x, lambda y: -likelihood.grad_logpdf(y))
            assert _relative_error(other, reference) > 1e-2


# ---------------------------------------------------------------------------------------------
# (e) a float64 model stays float64; vjp, jacobian and the recorded pass share one precision
# ---------------------------------------------------------------------------------------------

def test_float64_model_stays_float64():
    evaluator = _network_evaluator(5)
    evaluator.model.double()
    x = np.random.default_rng(5).normal(size=evaluator.no_parameters)
    v = np.arange(1.0, evaluator.no_observations + 1.0)
    gradient, evaluation = evaluator.vjp(x, v)
    jacobian, evaluation_j = evaluator.jacobian(x)
    g_from_output = evaluator.vjp_from_output(x, lambda y: v)
    assert all(p.dtype == torch.float64 for p in evaluator.model.parameters())
    assert gradient.dtype == evaluation.dtype == jacobian.dtype == g_from_output.dtype == np.float64
    np.testing.assert_array_equal(g_from_output, gradient)
    np.testing.assert_allclose(gradient, jacobian.T @ v, rtol=1e-12)
    np.testing.assert_array_equal(evaluation, evaluation_j)


def test_float32_model_is_not_converted_and_paths_agree():
    evaluator = _network_evaluator(6)
    x = np.random.default_rng(6).normal(size=evaluator.no_parameters)
    v = np.linspace(-1.0, 1.0, evaluator.no_observations)
    parameters_before = [p.detach().clone() for p in evaluator.model.parameters()]
    gradient, evaluation = evaluator.vjp(x, v)
    jacobian, evaluation_j = evaluator.jacobian(x)
    g_from_output = evaluator.vjp_from_output(x, lambda y: v)
    assert all(p.dtype == torch.float32 for p in evaluator.model.parameters())
    assert all(torch.equal(a, b) for a, b in zip(parameters_before, evaluator.model.parameters()))
    assert gradient.dtype == evaluation.dtype == jacobian.dtype == np.float32
    np.testing.assert_array_equal(g_from_output, gradient)
    np.testing.assert_array_equal(evaluation, evaluation_j)
    # the recorded pass sees the same values as __call__ up to float32 rounding
    np.testing.assert_allclose(evaluation, evaluator(x[None])[0], rtol=1e-6, atol=1e-6)

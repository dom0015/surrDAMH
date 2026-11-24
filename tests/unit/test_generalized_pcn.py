#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Generalized pCN (Rudolf & Sprungk 2018; 2026-11-24): ``surrDAMH.proposals.PCN(reference_cov=Sigma)``,
``x' = m + A (x - m) + B xi`` with ``A = (I - beta^2 Sigma)^(1/2)``, ``B = beta Sigma^(1/2)`` (symmetric
roots through the eigen-decomposition of ``Sigma``), acceptance = likelihood ratio.

Pinned here:
* algebra: the map ``propose_sample`` implements (read off column by column with the noise mocked)
  has a symmetric ``A``, ``A A^T + B B^T = I``, ``A^2 = I - beta^2 Sigma``, ``B^2 = beta^2 Sigma``, both
  positive semi-definite (the principal roots), for spectra with eigenvalues exactly 1 and several
  ``beta``, also after ``beta`` is changed on the object (the adaptive class changes it);
* ``Sigma = I`` reproduces plain pCN bit for bit (runtime classes, fixed and adaptive, and a whole
  ``run_sampling_local`` stage); ``reference_cov=None`` is plain pCN (repr, runtime class, carry-over key);
* posterior recovery on linear-Gaussian problems with an approximate ``Sigma``: MH and DAMH (sub-chain
  K = 5, inexact surrogate) through ``run_sampling_local`` (non-zero PHYSICAL prior mean), and a
  hand-written MH loop around ``build_proposal`` with a non-zero INTERNAL prior mean;
* adaptive ``beta`` on a d = 30 problem built so that the 0.234 target is attainable (all 30
  directions reduced, posterior mean shifted): the frozen stage that takes the carried ``beta``
  accepts at the target;
* validation errors and the carry-over rule (own key ``"beta_generalized"`` + fingerprint of ``Sigma``).
"""

from __future__ import annotations

import json
import os
import types

import numpy as np
import pytest

import surrDAMH
from helpers_statistics import (FixedInitialSample, assert_matches_closed_form, chain_statistics,
                                max_deviation_in_se, read_weighted_samples)
from surrDAMH.distributions.normal import Normal
from surrDAMH.modules import manifest
from surrDAMH.modules.continuation import load_carry_over
from surrDAMH.modules.proposal_builder import build_proposal
from surrDAMH.modules.proposals import PCN as RuntimePCN
from surrDAMH.modules.proposals import (BlockProposal, PCN_adaptive, generalized_pcn_reference,
                                        reference_cov_fingerprint)
from surrDAMH.proposals import PCN, Block, Mixture, RandomWalk
from surrDAMH.solvers import Solver
from surrDAMH.stages import Stage
from surrDAMH.surrogates.parent import Evaluator

pytestmark = pytest.mark.unit


def _random_reference(d: int, rng: np.random.Generator, no_unit: int = 0, low: float = 0.05,
                      high: float = 0.95) -> np.ndarray:
    """``Q diag(c) Q^T`` with ``c`` uniform in ``(low, high)`` and ``no_unit`` eigenvalues exactly 1."""
    q, _ = np.linalg.qr(rng.normal(size=(d, d)))
    c = rng.uniform(low, high, size=d)
    c[:no_unit] = 1.0
    return (q * c) @ q.T


class _MockNoise:
    """Stands in for the proposal's ``RandomState``: ``normal`` returns a set vector."""

    def __init__(self, d: int) -> None:
        self.xi = np.zeros(d)

    def normal(self, mean, sd):
        assert np.all(np.asarray(sd) == 1.0)
        return self.xi.copy()


def _implemented_maps(proposal: RuntimePCN, mean: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """``(A, B)`` of ``x' = m + A (x - m) + B xi`` read off ``propose_sample`` column by column."""
    d = proposal.no_parameters
    mock = _MockNoise(d)
    proposal._generator = mock
    A, B = np.empty((d, d)), np.empty((d, d))
    for j in range(d):
        e = np.zeros(d)
        e[j] = 1.0
        mock.xi = np.zeros(d)
        A[:, j] = proposal.propose_sample(mean + e) - mean
        mock.xi = e
        B[:, j] = proposal.propose_sample(mean.copy()) - mean
    return A, B


def _assert_principal_root(M: np.ndarray, square: np.ndarray, label: str) -> None:
    np.testing.assert_allclose(M, M.T, rtol=0, atol=1e-14, err_msg=f"{label} not symmetric")
    np.testing.assert_allclose(M @ M, square, rtol=0, atol=1e-13, err_msg=f"{label}^2")
    assert np.linalg.eigvalsh(M).min() > -1e-13, f"{label} not positive semi-definite"


# ---------------------------------------------------------------------------------------------
# 1. algebra
# ---------------------------------------------------------------------------------------------

@pytest.mark.parametrize("beta", [0.05, 0.3, 0.7, 0.99, 1.0])
def test_implemented_map_has_symmetric_A_and_A_squared_plus_B_squared_identity(beta):
    d = 7
    sigma = _random_reference(d, np.random.default_rng(11), no_unit=2)
    vectors, eigenvalues = generalized_pcn_reference(sigma)
    assert vectors.shape == (d, d - 2) and eigenvalues.shape == (d - 2,)  # the two unit directions are plain pCN
    mean = np.linspace(-1.0, 2.0, d)  # non-zero prior mean: the map acts on x - m
    proposal = RuntimePCN(d, beta, mean, 1.0, seed=0, reference_cov=sigma)
    A, B = _implemented_maps(proposal, mean)
    np.testing.assert_allclose(A @ A.T + B @ B.T, np.eye(d), rtol=0, atol=1e-13)
    _assert_principal_root(A, np.eye(d) - beta ** 2 * sigma, "A")
    _assert_principal_root(B, beta ** 2 * sigma, "B")

    # the map is affine in (x, xi) exactly as read off: random x and xi
    rng = np.random.default_rng(5)
    x, xi = rng.normal(size=d), rng.normal(size=d)
    proposal._generator.xi = xi
    np.testing.assert_allclose(proposal.propose_sample(x), mean + A @ (x - mean) + B @ xi, rtol=0, atol=1e-13)


def test_coefficients_follow_the_current_beta_not_the_constructed_one():
    d = 5
    sigma = _random_reference(d, np.random.default_rng(3))
    proposal = PCN_adaptive(d, 0.2, np.zeros(d), 1.0, seed=0, reference_cov=sigma)
    proposal.beta = 0.8  # what the Robbins-Monro recursion does
    A, B = _implemented_maps(proposal, np.zeros(d))
    _assert_principal_root(A, np.eye(d) - 0.64 * sigma, "A")
    _assert_principal_root(B, 0.64 * sigma, "B")


# ---------------------------------------------------------------------------------------------
# 2. Sigma = I is plain pCN, bit for bit; reference_cov=None is plain pCN
# ---------------------------------------------------------------------------------------------

@pytest.mark.parametrize("mean", [np.zeros(4), np.array([1.0, -2.0, 0.5, 3.0])], ids=["zero_mean", "mean"])
@pytest.mark.parametrize("adaptive", [False, True], ids=["fixed", "adaptive"])
def test_identity_reference_reproduces_plain_pcn_bit_for_bit(mean, adaptive):
    cls = PCN_adaptive if adaptive else RuntimePCN
    plain = cls(4, 0.35, mean, 1.0, seed=17)
    generalized = cls(4, 0.35, mean, 1.0, seed=17, reference_cov=np.eye(4))
    assert generalized.generalized and generalized._reference_vectors is None  # r = 0
    rng = np.random.default_rng(0)
    x = mean.copy()
    for i in range(300):
        proposed_plain, proposed_generalized = plain.propose_sample(x), generalized.propose_sample(x)
        assert np.array_equal(proposed_plain, proposed_generalized), i
        if adaptive:
            log_alpha = float(np.log(rng.uniform(0.01, 1.2)))
            subchain = None if i % 2 else [float(np.log(rng.uniform(0.01, 1.2))) for _ in range(3)]
            plain.adapt(proposed_plain, log_alpha, x, subchain)
            generalized.adapt(proposed_generalized, log_alpha, x, subchain)
            assert plain.beta == generalized.beta
        x = proposed_plain
    if adaptive:
        assert plain.carry_over() == {"beta": plain.beta}
        assert generalized.carry_over() == {"beta_generalized": plain.beta,
                                            "beta_generalized_reference": reference_cov_fingerprint(np.eye(4))}


def _two_d_problem(prior_means=(0.0, 0.0)):
    prior = surrDAMH.distributions.PriorIndependentComponents(
        [surrDAMH.distributions.NormalComponent(mu, 1.0) for mu in prior_means])
    return surrDAMH.Problem(prior, surrDAMH.distributions.Normal(mean=OBSERVED_2D, sd=OBS_SD_2D),
                            solver=_LinearSolver(A_2D))


def _conf(path, initial=(0.3, -0.2), **kwargs):
    return surrDAMH.Configuration(output_dir=str(path), use_collector=False, use_solvers_pool=False,
                                  initial_sample_type="user_specified",
                                  initial_samples_distribution=FixedInitialSample(list(initial)), **kwargs)


def test_identity_reference_stage_writes_the_same_samples_as_plain_pcn(tmp_path):
    """A whole adaptive MH stage: ``PCN(reference_cov=I)`` writes byte-identical sample files."""
    texts = []
    for name, spec in (("plain", PCN()), ("identity", PCN(reference_cov=np.eye(2)))):
        run = _two_d_problem().run_sampling_local(_conf(tmp_path / name),
                                                 [Stage(algorithm="MH", proposal=spec, max_evaluations=800)])
        stage_name = run.stage_results[0].name
        with open(os.path.join(str(tmp_path / name), "sampling_output", "samples", stage_name, "rank0000.csv")) as f:
            texts.append(f.read())
        carried = load_carry_over(str(tmp_path / name), stage_name)[0]
        if name == "plain":
            beta = carried["beta"]
            assert "beta_generalized" not in carried
        else:
            assert carried["beta_generalized"] == beta and "beta" not in carried
            assert carried["beta_generalized_reference"] == reference_cov_fingerprint(np.eye(2))
    assert texts[0] == texts[1]


def test_reference_cov_none_is_plain_pcn():
    spec = PCN()
    assert spec.reference_cov is None
    assert repr(spec) == "PCN(beta=None, adaptive=True, target_rate=None)"  # unchanged repr
    assert repr(PCN(beta=0.3)) == "PCN(beta=0.3, adaptive=False, target_rate=None)"
    proposal = build_proposal(Stage(algorithm="MH", proposal=spec), _conf_ns(2),
                              surrDAMH.distributions.PriorIndependentComponents(
                                  [surrDAMH.distributions.NormalComponent(0.0, 1.0)] * 2), seed=1)
    assert type(proposal) is PCN_adaptive and not proposal.generalized
    assert proposal.carry_over() == {"beta": 0.5}


# ---------------------------------------------------------------------------------------------
# 3. posterior recovery
# ---------------------------------------------------------------------------------------------

A_2D = np.array([[1.0, 0.5], [0.0, 1.0]])
OBS_SD_2D = np.array([0.3, 0.3])
PRIOR_MEAN_2D = np.array([0.8, -0.5])  # physical prior mean (internal prior N(0, I))
OBSERVED_2D = A_2D @ np.array([0.7, -0.4])


def _closed_form(A, obs_sd, prior_mean, observed):
    """Posterior of prior N(prior_mean, I), likelihood N(A x, diag(obs_sd^2))."""
    precision = np.eye(A.shape[1]) + A.T @ np.diag(obs_sd ** -2.0) @ A
    cov = np.linalg.inv(precision)
    return cov @ (prior_mean + A.T @ np.diag(obs_sd ** -2.0) @ observed), cov


POSTERIOR_MEAN_2D, POSTERIOR_COV_2D = _closed_form(A_2D, OBS_SD_2D, PRIOR_MEAN_2D, OBSERVED_2D)
#: an approximate "Laplace" reference covariance (posterior covariance of a 25 % weaker likelihood),
#: deliberately not the exact posterior covariance: correctness must not depend on it
SIGMA_2D = np.linalg.inv(np.eye(2) + 0.75 * A_2D.T @ np.diag(OBS_SD_2D ** -2.0) @ A_2D)


class _LinearSolver(Solver):
    def __init__(self, A):
        self.A = np.asarray(A, dtype=float)

    def set_parameters(self, parameters):
        self.parameters = np.asarray(parameters, dtype=float)

    def get_observations(self):
        return self.A @ self.parameters


class _OffsetLinearEvaluator(Evaluator):
    """Surrogate in the INTERNAL space (``transform_before_surrogate=False``): ``A' (z + mu)``."""

    def __init__(self, A, offset):
        super().__init__(no_parameters=A.shape[1], no_observations=A.shape[0])
        self.A, self.offset = np.asarray(A, dtype=float), np.asarray(offset, dtype=float)

    def __call__(self, datapoints):
        return (np.atleast_2d(np.asarray(datapoints, dtype=float)) + self.offset) @ self.A.T


def _check_posterior(output_dir, stage_name, d, mean, cov, label):
    statistics = chain_statistics(read_weighted_samples(output_dir, stage_name, d))
    print(f"[{label}] {statistics.no_samples} samples: max |mean dev|/SE "
          f"{max_deviation_in_se(statistics.mean, mean, statistics.se_mean):.2f}, max |cov dev|/SE "
          f"{max_deviation_in_se(statistics.cov, cov, statistics.se_cov):.2f}")
    assert_matches_closed_form(statistics, mean, cov, label)


def test_mh_generalized_pcn_samples_the_closed_form_posterior(tmp_path):
    stages = [Stage(algorithm="MH", proposal=PCN(reference_cov=SIGMA_2D), max_evaluations=1500, burn_in=True),
              Stage(algorithm="MH", proposal=PCN(reference_cov=SIGMA_2D, adaptive=False), max_evaluations=12000)]
    run = _two_d_problem(PRIOR_MEAN_2D).run_sampling_local(_conf(tmp_path), stages)
    beta = load_carry_over(str(tmp_path), run.stage_results[0].name)[0]["beta_generalized"]
    result = run.stage_results[1]
    acceptance = result.counter_accepted / (result.counter_accepted + result.counter_rejected)
    print(f"[MH generalized pCN] carried beta {beta:.4f}, frozen-stage acceptance {acceptance:.3f}")
    _check_posterior(tmp_path, result.name, 2, POSTERIOR_MEAN_2D, POSTERIOR_COV_2D, "MH generalized pCN")


def test_damh_generalized_pcn_subchain_samples_the_closed_form_posterior(tmp_path):
    """K = 5 sub-chain on an INEXACT surrogate (A off by 15 %): the exact second stage corrects it."""
    evaluator = _OffsetLinearEvaluator(1.15 * A_2D, PRIOR_MEAN_2D)
    stages = [Stage(algorithm="MH", proposal=PCN(reference_cov=SIGMA_2D), max_evaluations=1000, burn_in=True),
              Stage(algorithm="DAMH", proposal=PCN(reference_cov=SIGMA_2D), max_evaluations=6000,
                    subchain_length=5)]
    run = _two_d_problem(PRIOR_MEAN_2D).run_sampling_local(_conf(tmp_path), stages, surrogate_evaluator=evaluator)
    result = run.stage_results[1]
    beta = load_carry_over(str(tmp_path), result.name)[0]["beta_generalized"]
    print(f"[DAMH generalized pCN] sub-chain-adapted beta {beta:.4f}, acc/rej/prerej "
          f"{result.counter_accepted}/{result.counter_rejected}/{result.counter_prerejected}")
    _check_posterior(tmp_path, result.name, 2, POSTERIOR_MEAN_2D, POSTERIOR_COV_2D, "DAMH generalized pCN K=5")


def _conf_ns(d):
    return types.SimpleNamespace(no_parameters=d, use_surrogate_gradients=False)


def test_non_zero_internal_prior_mean_hand_written_mh(capsys):
    """A raw (unstandardized) ``Normal(mean=m, sd=1)`` prior has internal mean ``m != 0``: the builder
    accepts it and the proposal is centred at ``m``. Hand-written MH with the likelihood ratio only."""
    d = 3
    m = np.array([1.5, -1.0, 0.5])
    A = np.array([[1.0, 0.3, 0.0], [0.0, 1.0, -0.4], [0.2, 0.0, 1.0]])
    obs_sd = np.full(3, 0.5)
    observed = A @ np.array([0.2, 0.4, -0.3])
    mean, cov = _closed_form(A, obs_sd, m, observed)
    sigma = np.linalg.inv(np.eye(d) + 0.6 * A.T @ np.diag(obs_sd ** -2.0) @ A)
    proposal = build_proposal(Stage(algorithm="MH", proposal=PCN(beta=0.6, reference_cov=sigma)), _conf_ns(d),
                              Normal(mean=m, sd=1.0), seed=21)
    assert proposal.generalized and np.array_equal(proposal.prior_mean, m)

    def log_likelihood(x):
        r = (A @ x - observed) / obs_sd
        return -0.5 * float(r @ r)

    uniform = np.random.default_rng(4)
    x = m.copy()
    log_l = log_likelihood(x)
    chain = np.empty((40000, d))
    accepted = 0
    for i in range(len(chain)):
        y = proposal.propose_sample(x)
        log_l_y = log_likelihood(y)
        likelihood_part, prior_part = proposal.get_log_acceptance_probability(log_l_y, log_l, 0.0, 0.0)
        assert prior_part == 0.0
        if np.log(uniform.uniform()) < likelihood_part:
            x, log_l = y, log_l_y
            accepted += 1
        chain[i] = x
    statistics = chain_statistics(chain)
    print(f"[internal mean m] acceptance {accepted / len(chain):.3f}, max |mean dev|/SE "
          f"{max_deviation_in_se(statistics.mean, mean, statistics.se_mean):.2f}, max |cov dev|/SE "
          f"{max_deviation_in_se(statistics.cov, cov, statistics.se_cov):.2f}")
    assert_matches_closed_form(statistics, mean, cov, "generalized pCN, internal prior mean m")


# ---------------------------------------------------------------------------------------------
# 4. adaptive beta settles at the target (attainable by construction)
# ---------------------------------------------------------------------------------------------

def _thirty_d_problem():
    """d = 30, prior N(0, I), posterior N(mu, Sigma) with Sigma's eigenvalues 0.05..0.9 (all 30 directions
    reduced) and mu ~ 1.5 prior sd per eigen-direction: the acceptance falls below 0.234 well before
    beta reaches 1 (measured with the runtime class: 0.42 at beta 0.3, 0.10 at 0.6, 0.002 at 0.9)."""
    d = 30
    rng = np.random.default_rng(0)
    q, _ = np.linalg.qr(rng.normal(size=(d, d)))
    c = np.linspace(0.05, 0.9, d)
    sigma = (q * c) @ q.T
    mu = q @ (1.5 * rng.normal(size=d))
    # posterior precision I + A^T A (obs sd 1) = Sigma^-1  =>  A = diag(sqrt(1/c - 1)) Q^T
    A = np.sqrt(1.0 / c - 1.0)[:, None] * q.T
    observed = np.linalg.solve(A.T, np.linalg.solve(sigma, mu))  # posterior mean Sigma A^T y = mu
    prior = surrDAMH.distributions.PriorIndependentComponents([surrDAMH.distributions.NormalComponent(0.0, 1.0)] * d)
    problem = surrDAMH.Problem(prior, surrDAMH.distributions.Normal(mean=observed, sd=1.0), solver=_LinearSolver(A))
    return problem, sigma, mu


def test_adaptive_beta_reaches_the_target_acceptance(tmp_path):
    problem, sigma, mu = _thirty_d_problem()
    stages = [Stage(algorithm="MH", proposal=PCN(reference_cov=sigma), max_evaluations=6000, burn_in=True),
              Stage(algorithm="MH", proposal=PCN(reference_cov=sigma, adaptive=False), max_evaluations=4000)]
    run = problem.run_sampling_local(_conf(tmp_path, initial=mu), stages)
    carried = load_carry_over(str(tmp_path), run.stage_results[0].name)[0]
    beta = float(carried["beta_generalized"])
    frozen = run.stage_results[1]
    acceptance = frozen.counter_accepted / (frozen.counter_accepted + frozen.counter_rejected)
    print(f"[adaptive generalized pCN d=30] final beta {beta:.4f}, frozen-stage acceptance {acceptance:.3f}")
    assert 0.0 < beta < 0.95
    assert abs(acceptance - 0.234) < 0.04, acceptance


# ---------------------------------------------------------------------------------------------
# 5. validation and carry-over
# ---------------------------------------------------------------------------------------------

@pytest.mark.parametrize("matrix, message", [
    (np.array([[0.5, 0.1], [0.0, 0.5]]), "symmetric"),
    (np.diag([0.5, 1.1]), "1.1"),
    (np.diag([0.5, 0.0]), "positive definite"),
    (np.diag([0.5, -0.2]), "-0.2"),
    (np.ones((2, 3)) * 0.1, "square"),
    (np.array([0.5, 0.5]), "square"),
    (np.array([[0.5, np.nan], [np.nan, 0.5]]), "non-finite"),
], ids=["asymmetric", "eigenvalue_above_1", "eigenvalue_0", "eigenvalue_negative", "not_square", "vector",
        "nan"])
def test_invalid_reference_cov_is_refused_at_spec_construction(matrix, message):
    with pytest.raises(ValueError, match=message):
        PCN(reference_cov=matrix)


def test_tiny_asymmetry_and_tiny_excess_over_one_are_accepted():
    sigma = np.diag([0.5, 1.0 + 5e-9])
    sigma[0, 1] = 1e-12
    vectors, eigenvalues = generalized_pcn_reference(sigma)
    assert eigenvalues.shape == (1,) and abs(eigenvalues[0] - 0.5) < 1e-11  # clipped direction is plain pCN
    PCN(reference_cov=sigma)  # no error


def test_wrong_dimension_is_refused_at_build_time():
    prior = surrDAMH.distributions.PriorIndependentComponents([surrDAMH.distributions.NormalComponent(0.0, 1.0)] * 3)
    with pytest.raises(ValueError, match=r"\(3, 3\)"):
        build_proposal(Stage(algorithm="MH", proposal=PCN(reference_cov=np.eye(2) * 0.5)), _conf_ns(3), prior, seed=0)


@pytest.mark.parametrize("prior", [Normal(mean=0.0, sd=2.0, dim=2), Normal(mean=np.zeros(2), cov=np.diag([1.0, 4.0]))],
                         ids=["sd2", "cov"])
def test_non_unit_prior_covariance_is_refused(prior):
    with pytest.raises(ValueError, match="identity"):
        build_proposal(Stage(algorithm="MH", proposal=PCN(reference_cov=SIGMA_2D)), _conf_ns(2), prior, seed=0)
    # the runtime class refuses it too
    with pytest.raises(ValueError, match="identity"):
        RuntimePCN(2, 0.5, np.zeros(2), np.array([1.0, 2.0]), reference_cov=SIGMA_2D)


def test_block_refuses_a_generalized_pcn():
    with pytest.raises(ValueError, match="Block"):
        Block(groups=[[0], [1]], proposals=[PCN(reference_cov=[[0.5]]), RandomWalk()])
    # a spec mutated after its validation is caught by the builder
    block = Block(groups=[[0], [1]], proposals=[PCN(), RandomWalk()])
    block.proposals[0].reference_cov = np.array([[0.5]])
    prior = surrDAMH.distributions.PriorIndependentComponents([surrDAMH.distributions.NormalComponent(0.0, 1.0)] * 2)
    with pytest.raises(ValueError, match="Block"):
        build_proposal(Stage(algorithm="MH", proposal=block), _conf_ns(2), prior, seed=0)


def test_mixture_component_builds_and_hands_over_under_the_generalized_key():
    prior = surrDAMH.distributions.PriorIndependentComponents([surrDAMH.distributions.NormalComponent(0.0, 1.0)] * 2)
    spec = Mixture([RandomWalk(scale=0.1), PCN(reference_cov=SIGMA_2D)], probabilities=[0.2, 0.8])
    proposal = build_proposal(Stage(algorithm="MH", proposal=spec), _conf_ns(2), prior, seed=3)
    assert isinstance(proposal, BlockProposal) and proposal.list_of_proposals[1].generalized
    assert proposal.carry_over() == {"beta_generalized": 0.5,
                                     "beta_generalized_reference": reference_cov_fingerprint(SIGMA_2D)}


def _built_beta(spec, carried):
    prior = surrDAMH.distributions.PriorIndependentComponents([surrDAMH.distributions.NormalComponent(0.0, 1.0)] * 2)
    return build_proposal(Stage(algorithm="MH", proposal=spec), _conf_ns(2), prior, seed=0, carried=carried).beta


def test_carry_over_never_crosses_between_plain_and_generalized_pcn(capsys):
    fingerprint = reference_cov_fingerprint(SIGMA_2D)
    other = SIGMA_2D * 0.9
    from_plain = {"beta": 0.9}
    from_generalized = {"beta_generalized": 0.8, "beta_generalized_reference": fingerprint}
    for adaptive in (False, True):
        # plain -> generalized: not used
        assert _built_beta(PCN(reference_cov=SIGMA_2D, adaptive=adaptive), from_plain) == 0.5
        # generalized -> plain: not used
        assert _built_beta(PCN(adaptive=adaptive), from_generalized) == 0.5
        # generalized -> generalized, same Sigma: carried
        assert _built_beta(PCN(reference_cov=SIGMA_2D.copy(), adaptive=adaptive), from_generalized) == 0.8
        # generalized -> generalized, different Sigma: not used, with a note
        assert _built_beta(PCN(reference_cov=other, adaptive=adaptive), from_generalized) == 0.5
        assert "reference_cov differs" in capsys.readouterr().out
        # both keys present (a plain and a generalized stage before): each takes its own
        both = {**from_plain, **from_generalized}
        assert _built_beta(PCN(adaptive=adaptive), both) == 0.9
        assert _built_beta(PCN(reference_cov=SIGMA_2D, adaptive=adaptive), both) == 0.8
    # a pinned beta wins over any carry-over
    assert _built_beta(PCN(beta=0.3, reference_cov=SIGMA_2D), from_generalized) == 0.3


def test_carry_over_through_a_run_and_its_file(tmp_path):
    """Stage 0 adaptive generalized pCN, stage 1 adaptive plain pCN: the carry-over files hold the two keys
    separately, the fingerprint survives the ``.npz`` round trip exactly, and the merged dict (what the next
    stage or a continued run is built from) gives each kind its own beta."""
    stages = [Stage(algorithm="MH", proposal=PCN(reference_cov=SIGMA_2D), max_evaluations=600),
              Stage(algorithm="MH", proposal=PCN(), max_evaluations=600)]
    run = _two_d_problem().run_sampling_local(_conf(tmp_path), stages)
    carried = [load_carry_over(str(tmp_path), result.name)[0] for result in run.stage_results]
    assert carried[0]["beta_generalized_reference"] == reference_cov_fingerprint(SIGMA_2D)
    assert "beta" not in carried[0] and "beta_generalized" not in carried[1]
    beta_generalized, beta_plain = carried[0]["beta_generalized"], carried[1]["beta"]
    assert beta_generalized != 0.5 and beta_plain != 0.5
    merged = {**carried[0], **carried[1]}
    assert _built_beta(PCN(reference_cov=SIGMA_2D), merged) == beta_generalized
    assert _built_beta(PCN(reference_cov=SIGMA_2D * 0.9), merged) == 0.5
    assert _built_beta(PCN(), merged) == beta_plain


def test_describe_and_manifest_show_a_shape_summary():
    stage = Stage(algorithm="MH", proposal=PCN(reference_cov=SIGMA_2D))
    text = stage.describe()
    assert "reference_cov=ndarray(shape=(2, 2))" in text
    assert "generalized PCN with the same reference_cov" in text
    entry = manifest._json_safe(stage.proposal)
    assert entry["type"] == "PCN" and entry["reference_cov"]["shape"] == [2, 2]
    json.dumps(entry)
    mixture = Stage(algorithm="MH", proposal=Mixture([RandomWalk(), PCN(reference_cov=SIGMA_2D)]))
    assert "reference_cov=ndarray(shape=(2, 2))" in mixture.describe()


# ---------------------------------------------------------------------------------------------
# 6. output: reference_cov file + manifest reference, report labels (2026-11-24)
# ---------------------------------------------------------------------------------------------

def _manifest_of(path):
    with open(os.path.join(str(path), "sampling_output", "run_manifest.json")) as f:
        return json.load(f)


def test_reference_cov_is_saved_once_and_referenced_by_the_manifest(tmp_path):
    """Two stages with the same Sigma (one bare, one a Mixture component) share ONE ``.npy`` file that
    equals Sigma bit for bit; both manifest entries name it; a different Sigma gets its own file."""
    other = SIGMA_2D * 0.9
    stages = [Stage(algorithm="MH", proposal=PCN(reference_cov=SIGMA_2D), max_evaluations=60),
              Stage(algorithm="MH", proposal=Mixture([RandomWalk(scale=0.1), PCN(reference_cov=SIGMA_2D.copy())]),
                    max_evaluations=60),
              Stage(algorithm="MH", proposal=PCN(reference_cov=other), max_evaluations=60)]
    _two_d_problem().run_sampling_local(_conf(tmp_path), stages)
    out = os.path.join(str(tmp_path), "sampling_output")
    files = sorted(f for f in os.listdir(out) if f.startswith("reference_cov_"))
    digests = [format(int(reference_cov_fingerprint(m)), "013x") for m in (SIGMA_2D, other)]
    assert files == sorted(f"reference_cov_{d}.npy" for d in digests)
    np.testing.assert_array_equal(np.load(os.path.join(out, f"reference_cov_{digests[0]}.npy")), SIGMA_2D)
    np.testing.assert_array_equal(np.load(os.path.join(out, f"reference_cov_{digests[1]}.npy")), other)
    entries = _manifest_of(tmp_path)["stages"]
    first = entries[0]["proposal"]["reference_cov"]
    assert first["file"] == f"reference_cov_{digests[0]}.npy" and first["fingerprint"] == digests[0]
    assert first["shape"] == [2, 2] and first["dtype"] == "float64"
    component = entries[1]["proposal"]["proposals"][1]["reference_cov"]
    assert component["file"] == first["file"] and component["fingerprint"] == digests[0]
    assert entries[2]["proposal"]["reference_cov"]["file"] == f"reference_cov_{digests[1]}.npy"


def test_run_without_reference_cov_writes_no_file_and_keeps_the_manifest_entry(tmp_path):
    _two_d_problem().run_sampling_local(_conf(tmp_path), [Stage(algorithm="MH", proposal=PCN(), max_evaluations=60)])
    assert not [f for f in os.listdir(os.path.join(str(tmp_path), "sampling_output")) if f.endswith(".npy")]
    proposal = _manifest_of(tmp_path)["stages"][0]["proposal"]
    assert proposal["type"] == "PCN" and proposal["reference_cov"] is None


def test_report_labels_the_fingerprint_as_an_identifier(tmp_path):
    stages = [Stage(algorithm="MH", proposal=PCN(reference_cov=SIGMA_2D), max_evaluations=200),
              Stage(algorithm="MH", proposal=PCN(reference_cov=SIGMA_2D), max_evaluations=100)]
    run = _two_d_problem().run_sampling_local(_conf(tmp_path), stages)
    run.write_report(observations=np.zeros(2), include_expensive_sections=False, no_best_fits=0)
    with open(os.path.join(str(tmp_path), "post_processing_output", "report_extended.html")) as f:
        html = f.read()
    digest = format(int(reference_cov_fingerprint(SIGMA_2D)), "013x")
    assert "<td>beta (generalized pCN)</td>" in html
    assert f"<td>reference_cov fingerprint</td><td>{digest}</td>" in html
    assert "beta_generalized_reference" not in html and "e+15" not in html

#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
2026-11-19: the adaptive random walk's shape estimate shrinks towards the covariance the user
started it with, and ``RandomWalk(adapt_shape=False)`` adapts the scale only.

Pinned here:
* ``PosteriorStatistics.shrunk_covariance(target=C0)``: ``(1 + 1e-6) s C0`` with
  ``s = tr(C0^-1 C) / d`` while ``n <= 2d``, approaches ``C`` for large ``n``, equals the
  target-free result for ``C0 = c I`` up to rounding; without a target bit-identical to the
  formula written out below; degenerate statistics give ``None``;
* ``GaussRandomWalk_adaptive``: a non-isotropic starting covariance is the target of the periodic
  install, of ``set_pooled_state`` and of the builder; a scalar / equal sds / ``c I`` give no
  target; a carried-over covariance (``set_covariance``, the exact step's ``RandomWalk()``) is
  never a target;
* ``adapt_shape=False``: ``base_cov`` keeps the starting covariance through every install site
  while ``log_sigma`` adapts; spec validation, describe note, the builder (bare, Block, Mixture).
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

import surrDAMH
from surrDAMH.modules.posterior_statistics import PosteriorStatistics
from surrDAMH.modules.proposal_builder import build_exact_step_proposal, build_proposal
from surrDAMH.modules.proposals import GaussRandomWalk, GaussRandomWalk_adaptive
from surrDAMH.proposals import Block, Mixture, RandomWalk
from surrDAMH.stages import Stage

pytestmark = pytest.mark.unit


def _feed(states, statistics=None):
    statistics = PosteriorStatistics(states.shape[1]) if statistics is None else statistics
    for state in states:
        statistics.update(state)
    return statistics


def _spd(d, seed=0):
    """A strongly non-isotropic symmetric positive definite matrix."""
    rng = np.random.default_rng(seed)
    Q, _ = np.linalg.qr(rng.normal(size=(d, d)))
    matrix = (Q * np.logspace(-2, 1, d)) @ Q.T
    return 0.5 * (matrix + matrix.T)


def _prior(d):
    return surrDAMH.distributions.PriorIndependentComponents(
        [surrDAMH.distributions.NormalComponent(0.0, 1.0) for _ in range(d)])


def _conf(d):
    return SimpleNamespace(no_parameters=d, use_surrogate_gradients=False)


def _proportional(a, b, rtol=1e-12):
    """``a = c b`` for one scalar ``c > 0``."""
    c = float(np.sum(a * b) / np.sum(b * b))
    return c > 0 and np.allclose(a, c * b, rtol=rtol, atol=0.0)


# ---------------------------------------------------------------------------------------------
# PosteriorStatistics.shrunk_covariance(target=...)
# ---------------------------------------------------------------------------------------------

def _former_shrunk_covariance(n, n_seen, scatter, d):
    """``PosteriorStatistics.shrunk_covariance()`` before 2026-11-19, written out."""
    C = scatter / (n - 1)
    trace_over_d = float(np.trace(C)) / d
    delta = min(1.0, 2.0 * d / max(n, n_seen))
    C = (1.0 - delta) * C + delta * trace_over_d * np.eye(d)
    return C + 1e-6 * trace_over_d * np.eye(d), trace_over_d, delta


@pytest.mark.parametrize("n", [3, 8, 9, 50, 400])
def test_no_target_is_bit_identical_to_the_former_formula(n):
    d = 4
    statistics = _feed(np.random.default_rng(n).normal(size=(n, d)) * [1.0, 2.0, 0.1, 5.0])
    if n == 400:
        statistics.discount(100)  # n_seen > n
    expected = _former_shrunk_covariance(statistics.n, statistics.n_seen, statistics.M2, d)
    for result in (statistics.shrunk_covariance(), statistics.shrunk_covariance(target=None)):
        np.testing.assert_array_equal(result[0], expected[0])
        assert result[1:] == expected[1:]


@pytest.mark.parametrize("n", [2, 5, 8])
def test_target_while_n_at_most_2d_is_the_scaled_target(n):
    d = 4
    C0 = _spd(d)
    statistics = _feed(np.random.default_rng(n).normal(size=(n, d)))
    C = statistics.M2 / (n - 1)
    s = float(np.trace(np.linalg.inv(C0) @ C)) / d
    result, trace_over_d, delta = statistics.shrunk_covariance(target=C0)
    assert delta == 1.0 and trace_over_d == pytest.approx(float(np.trace(C)) / d, rel=1e-15)
    np.testing.assert_allclose(result, (1.0 + 1e-6) * s * C0, rtol=1e-13, atol=0.0)
    # a precomputed Cholesky factor gives the same
    again = statistics.shrunk_covariance(target=C0, target_cholesky=np.linalg.cholesky(C0))
    np.testing.assert_allclose(again[0], result, rtol=1e-14, atol=0.0)


def test_target_result_approaches_the_sample_covariance_for_large_n():
    d = 4
    C0 = _spd(d)
    states = np.random.default_rng(3).normal(size=(20_000, d)) * [1.0, 2.0, 0.1, 5.0]
    errors = []
    for n in (20, 200, 2_000, 20_000):
        statistics = _feed(states[:n])
        C = statistics.M2 / (n - 1)
        result, _, delta = statistics.shrunk_covariance(target=C0)
        assert delta == pytest.approx(min(1.0, 2.0 * d / n))
        errors.append(np.linalg.norm(result - C) / np.linalg.norm(C))
    # result - C = delta (s C0 - C) + 1e-6 s C0: the error falls like delta = 2d/n
    assert all(b < 0.2 * a for a, b in zip(errors, errors[1:])), errors


@pytest.mark.parametrize("n", [3, 8, 50, 400])
def test_isotropic_target_equals_the_target_free_result(n):
    d = 4
    statistics = _feed(np.random.default_rng(n).normal(size=(n, d)) * [1.0, 2.0, 0.1, 5.0])
    plain = statistics.shrunk_covariance()
    for c in (1.0, 0.37, 250.0):
        with_target = statistics.shrunk_covariance(target=c * np.eye(d))
        np.testing.assert_allclose(with_target[0], plain[0], rtol=1e-12, atol=1e-15 * np.max(np.abs(plain[0])))
        assert with_target[1:] == plain[1:]


def test_degenerate_statistics_give_none_with_a_target():
    d = 3
    C0 = _spd(d)
    statistics = PosteriorStatistics(d)
    assert statistics.shrunk_covariance(target=C0) is None  # n = 0
    statistics.update(np.ones(d))
    assert statistics.shrunk_covariance(target=C0) is None  # n = 1
    for _ in range(20):
        statistics.update(np.ones(d))  # a chain that never moved
    assert statistics.shrunk_covariance(target=C0) is None
    nan = _feed(np.random.default_rng(0).normal(size=(10, d)))
    nan.M2[0, 1] = np.nan
    assert nan.shrunk_covariance(target=C0) is None


# ---------------------------------------------------------------------------------------------
# GaussRandomWalk_adaptive: which start is a target, and every install site uses it
# ---------------------------------------------------------------------------------------------

@pytest.mark.parametrize("start", [0.5, np.full(5, 0.3), 0.04 * np.eye(5), 1.0])
def test_isotropic_starts_have_no_target(start):
    walk = GaussRandomWalk_adaptive(no_parameters=5, sd_or_cov=start)
    assert walk.shrinkage_target is None


def test_unequal_sds_are_a_diagonal_target():
    walk = GaussRandomWalk_adaptive(no_parameters=3, sd_or_cov=np.array([0.1, 1.0, 3.0]))
    np.testing.assert_allclose(walk.shrinkage_target, np.diag([0.01, 1.0, 9.0]), rtol=1e-15, atol=0.0)


def test_periodic_install_with_few_states_keeps_the_supplied_shape():
    d = 12
    C0 = _spd(d, seed=1)
    statistics = PosteriorStatistics(d)
    walk = GaussRandomWalk_adaptive(no_parameters=d, sd_or_cov=C0, seed=0, period=5, warmup=20,
                                    statistics=statistics)
    np.testing.assert_array_equal(walk.shrinkage_target, C0)
    rng = np.random.default_rng(2)
    for _ in range(20):  # n = 20 < 2d: delta = 1
        state = rng.normal(size=d)
        statistics.update(state)
        walk.adapt(state, -0.5, state)
    assert walk._shrinkage_delta == 1.0
    assert _proportional(walk.base_cov, C0), "the first install replaced the supplied shape"
    # the same with an isotropic start is a multiple of the identity (the behaviour before)
    iso = GaussRandomWalk_adaptive(no_parameters=d, sd_or_cov=0.3, seed=0, period=5, warmup=20,
                                   statistics=statistics)
    for _ in range(5):
        iso.adapt(state, -0.5, state)
    assert _proportional(iso.base_cov, np.eye(d))


def test_set_pooled_state_installs_towards_the_target():
    d = 12
    C0 = _spd(d, seed=4)
    statistics = _feed(np.random.default_rng(5).normal(size=(20, d)))
    walk = GaussRandomWalk_adaptive(no_parameters=d, sd_or_cov=C0, seed=0, warmup=20, statistics=statistics)
    walk.set_covariance(np.eye(d))  # whatever the stage ended with
    walk.set_pooled_state(np.array([[0.1], [0.3]]))
    assert _proportional(walk.base_cov, C0)
    assert walk._effective_log_scale() == pytest.approx(0.2, abs=1e-12)


def test_builder_spec_scale_is_the_target_but_a_carried_covariance_is_not():
    d = 4
    C0 = _spd(d, seed=6)
    stage = Stage(algorithm="MH", proposal=RandomWalk(scale=C0, adaptive=True))
    walk = build_proposal(stage, _conf(d), _prior(d), seed=1)
    np.testing.assert_array_equal(walk.shrinkage_target, C0)
    np.testing.assert_array_equal(walk.base_cov, C0)
    carried = build_proposal(Stage(algorithm="MH", proposal=RandomWalk()), _conf(d), _prior(d), seed=1,
                             carried={"scale": C0})
    assert carried.shrinkage_target is None
    np.testing.assert_array_equal(carried.base_cov, C0)  # still the starting point


def test_exact_step_construction_install_is_unchanged():
    """The exact step's walk is ``RandomWalk()``: a carried covariance starts it but is no target,
    its construction-time install is the former identity-shrunk estimate."""
    d = 4
    statistics = _feed(np.random.default_rng(7).normal(size=(150, d)) * [1.0, 2.0, 0.1, 5.0])
    walk = build_exact_step_proposal(_conf(d), _prior(d), seed=3, carried={"scale": _spd(d)},
                                     statistics=statistics)
    assert walk.shrinkage_target is None
    np.testing.assert_array_equal(walk.base_cov, 2.38 ** 2 / d * statistics.covariance())


# ---------------------------------------------------------------------------------------------
# adapt_shape=False
# ---------------------------------------------------------------------------------------------

def test_adapt_shape_false_keeps_the_start_through_periodic_installs_and_pooling():
    d = 5
    C0 = _spd(d, seed=8)
    statistics = PosteriorStatistics(d)
    walk = GaussRandomWalk_adaptive(no_parameters=d, sd_or_cov=C0, seed=0, period=5, warmup=20,
                                    statistics=statistics, adapt_shape=False)
    rng = np.random.default_rng(9)
    for _ in range(300):
        state = rng.normal(size=d) * 3.0
        statistics.update(state)
        walk.adapt(state, float(np.log(rng.uniform(0.01, 1.0))), state)
    np.testing.assert_array_equal(walk.base_cov, C0)
    assert walk.log_sigma != 0.0
    np.testing.assert_allclose(walk.sd_or_cov, np.exp(2 * walk.log_sigma) * C0, rtol=1e-14)
    assert len(walk.adaptation_stats_rows) == 60
    assert all(np.isnan(row[3]) and np.isnan(row[4]) for row in walk.adaptation_stats_rows)
    walk.set_pooled_state(np.array([[0.0], [1.0]]))  # the scale is still averaged
    np.testing.assert_array_equal(walk.base_cov, C0)
    assert walk._effective_log_scale() == pytest.approx(0.5, abs=1e-12)


def test_adapt_shape_false_in_deferred_mode():
    d = 3
    statistics = PosteriorStatistics(d)
    walk = GaussRandomWalk_adaptive(no_parameters=d, sd_or_cov=np.array([0.1, 1.0, 2.0]), period=5, warmup=10,
                                    statistics=statistics, adapt_shape=False)
    walk.set_deferred_adaptation(True)
    rng = np.random.default_rng(1)
    for _ in range(50):
        state = rng.normal(size=d)
        statistics.update(state)
        walk.adapt(state, -0.1, state)
    walk.apply_pending_adaptation()
    np.testing.assert_array_equal(walk.base_cov, np.diag(np.array([0.1, 1.0, 2.0]) ** 2))
    np.testing.assert_array_equal(walk._live_L, walk.L)


def test_adapt_shape_false_through_the_builder_with_informative_statistics():
    d = 4
    C0 = _spd(d, seed=10)
    statistics = _feed(np.random.default_rng(11).normal(size=(500, d)))
    stage = Stage(algorithm="MH", proposal=RandomWalk(scale=C0, adaptive=True, adapt_shape=False))
    walk = build_proposal(stage, _conf(d), _prior(d), seed=1, statistics=statistics)
    assert walk.adapt_shape is False
    for _ in range(30):
        statistics.update(np.zeros(d))
        walk.adapt(np.zeros(d), -1.0, np.zeros(d))
    np.testing.assert_array_equal(walk.base_cov, C0)
    # default: the shape is installed at the first period boundary
    default = build_proposal(Stage(algorithm="MH", proposal=RandomWalk(scale=C0, adaptive=True)), _conf(d),
                             _prior(d), seed=1, statistics=statistics)
    assert default.adapt_shape is True
    for _ in range(10):
        statistics.update(np.zeros(d))
        default.adapt(np.zeros(d), -1.0, np.zeros(d))
    assert not np.array_equal(default.base_cov, C0)


@pytest.mark.filterwarnings("ignore:Block proposal")
def test_adapt_shape_reaches_block_and_mixture_components():
    d = 3
    block = build_proposal(Stage(algorithm="MH", proposal=Block(groups=[[0, 1], [2]],
                                                                proposals=[RandomWalk(adapt_shape=False),
                                                                           RandomWalk()])),
                           _conf(d), _prior(d), seed=1)
    assert [p.adapt_shape for p in block.list_of_proposals] == [False, True]
    mixture = build_proposal(Stage(algorithm="MH", proposal=Mixture([RandomWalk(scale=0.1),
                                                                     RandomWalk(adapt_shape=False)])),
                             _conf(d), _prior(d), seed=1)
    fixed, adaptive = mixture.list_of_proposals
    assert type(fixed) is GaussRandomWalk and adaptive.adapt_shape is False


def test_adapt_shape_spec_validation_and_describe():
    assert RandomWalk().adapt_shape is True
    spec = RandomWalk(adapt_shape=np.bool_(False))
    assert spec.adapt_shape is False
    for bad in ("no", 0, None, 1.0):
        with pytest.raises(ValueError, match="adapt_shape must be True or False"):
            RandomWalk(adapt_shape=bad)
    text = Stage(algorithm="MH", proposal=RandomWalk(adapt_shape=False)).describe()
    assert "adapt_shape=False" in text and "only the random walk's scale adapts" in text
    fixed = Stage(algorithm="MH", proposal=RandomWalk(scale=0.5, adapt_shape=False)).describe()
    assert "target_rate is not used (nor adapt_shape)" in fixed

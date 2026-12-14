#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import hashlib
import warnings

import numpy as np
import numpy.typing as npt
from typing import Callable

from surrDAMH.modules.posterior_statistics import PosteriorStatistics


def as_covariance_matrix(sd_or_cov: npt.ArrayLike, no_parameters: int) -> npt.NDArray:
    """
    Normalise a proposal scale to a full ``(no_parameters, no_parameters)`` covariance matrix.

    ``GaussRandomWalk.set_covariance`` accepts a scalar, a vector of standard deviations or a
    covariance matrix; this function turns any of those into the one 2-D spelling.

    History: it was introduced for the per-stage ``Allreduce`` of the adaptive covariance (G2,
    2026-09-17), which used to mix 1-D and 2-D buffers across ranks and abort the job with
    ``Message truncated`` (finding 2.5). That reduction is gone -- the ranks now exchange the
    adaptation's sufficient statistics through ``GaussRandomWalk_adaptive.adapted_state()``,
    whose length is fixed by ``no_parameters`` alone -- and ``GaussRandomWalk_adaptive`` keeps
    ``sd_or_cov`` 2-D at all times, so neither runner needs this any more. It stays because it
    is the one place that defines what an accepted ``sd_or_cov`` is, and the adaptive random
    walk uses it to normalise its initial covariance.

    Args:
        sd_or_cov: scalar standard deviation, 1-D vector of standard deviations, or a 2-D
            covariance matrix.
        no_parameters: dimension of the parameter space.

    Returns:
        A fresh, contiguous ``(no_parameters, no_parameters)`` float64 covariance matrix.
    """
    array = np.asarray(sd_or_cov, dtype=np.float64)
    if array.ndim == 0:
        return np.eye(no_parameters) * float(array) ** 2
    if array.ndim == 1:
        if array.shape != (no_parameters,):
            raise ValueError(f"expected {no_parameters} standard deviations, got shape {array.shape}")
        return np.diag(array ** 2)
    if array.ndim == 2:
        if array.shape != (no_parameters, no_parameters):
            raise ValueError(f"expected a ({no_parameters}, {no_parameters}) covariance matrix, "
                             f"got shape {array.shape}")
        return np.ascontiguousarray(array.copy())
    raise ValueError(f"sd_or_cov must be scalar, 1-D or 2-D, got {array.ndim} dimensions")


def _is_finite(vector: npt.NDArray) -> bool:
    """``True`` iff every entry of ``vector`` is finite (leapfrog divergence check, 2026-09-20)."""
    return bool(np.all(np.isfinite(vector)))


def acceptance_probability(log_acceptance_probability: float) -> float:
    """
    ``min(1, exp(log_acceptance_probability))``, without overflow and without warnings.

    ``-inf`` (DAMH's pre-rejected iterations) maps to ``0.0``, a non-negative log-ratio to
    ``1.0`` without ever calling ``exp`` on a large number, and ``nan`` (which no code path
    should produce) to ``0.0`` rather than propagating.
    """
    value = float(log_acceptance_probability)
    if np.isnan(value):
        return 0.0
    if value >= 0.0:
        return 1.0
    return float(np.exp(value))


_SUBPROPOSAL_SEED_BASE = 2**31  # disjoint from the seed0 = 10*(no_stages*rank + i) family


def subproposal_seed(block_seed: int, index: int) -> int:
    """
    Seed of sub-proposal ``index`` of a ``BlockProposal`` whose own seed is ``block_seed``.

    G5 (2026-09-17): the sub-proposals used to keep whatever seed the user gave them when
    building the ``Stage``, so every MPI rank ran the SAME sub-proposal stream and the chains
    shared their proposal increments (finding 1.9/A13). They are now re-seeded from the
    block's per-rank, per-stage seed instead.

    The map is injective for up to 1000 sub-proposals: ``base + 1000*block_seed + index``
    with ``index < 1000`` determines ``(block_seed, index)`` uniquely. ``base = 2**31``
    keeps the result out of the ``seed0``/``proposal_seed``/``algorithm_seed`` range, so a
    sub-proposal can never share a stream with another chain's top-level proposal either.
    """
    if not 0 <= index < 1000:
        raise ValueError(f"BlockProposal supports at most 1000 sub-proposals, got index {index}")
    return (_SUBPROPOSAL_SEED_BASE + 1000 * int(block_seed) + int(index)) % 2**32


def _own_acceptance_probabilities(log_acceptance_probability: float,
                                  subchain_log_acceptance_probabilities: list[float] | None) -> list[float]:
    """The acceptance probabilities of the moves an adaptive proposal itself generated (S6):
    the outer one in an MH stage (``None``), the sub-chain's per-step ones in a DAMH stage."""
    if subchain_log_acceptance_probabilities is None:
        return [acceptance_probability(log_acceptance_probability)]
    return [acceptance_probability(value) for value in subchain_log_acceptance_probabilities]


class Proposal:
    """Parent class for proposal distributions."""

    # class-level defaults so that subclasses skipping super().__init__() still expose them
    needs_gradients: bool = False
    subchain_length: int = 1

    def __init__(self) -> None:
        self.log_likelihood_gradient: Callable
        self.log_prior_gradient: Callable
        self.no_parameters: int
        self.needs_gradients: bool = False
        self.subchain_length: int = 1
        pass

    def propose_sample(self, current_sample: npt.NDArray) -> npt.NDArray:
        """Gets current sample, returns proposed sample."""
        raise NotImplementedError

    def get_log_acceptance_probability(self, log_likelihood_proposed: float, log_likelihood_current: float,
                                       log_prior_proposed: float, log_prior_current: float) -> tuple[float, float]:
        """
        Gets logarithms of likelihoods and priors of proposed and current sample.
        Returns two parts of log acceptance probability: one related to likelihoods and one related to priors.
        Logarithm of acceptance ratio can be obtained as a sum of output values.
        """
        raise NotImplementedError

    def reseed(self, seed: int) -> None:
        """
        Replace this proposal's random generator by a freshly seeded one (G5).

        Used by ``BlockProposal`` to give each sub-proposal a per-rank, per-stage stream
        instead of whatever seed it was constructed with. Every proposal in this module keeps
        its generator in ``self._generator`` as an ``np.random.RandomState``, which this
        default implementation re-creates. A custom ``Proposal`` that owns a generator under
        a different name must override this method; if it owns none, override it with ``pass``
        to silence the warning below.
        """
        if hasattr(self, "_generator"):
            self._generator = np.random.RandomState(seed=seed)
            return
        warnings.warn(
            f"{type(self).__name__}.reseed() found no '_generator' attribute to re-seed; if this "
            "proposal owns a random generator, override reseed() so that block sub-proposals and "
            "MPI chains do not share random streams (G5)",
            RuntimeWarning,
            stacklevel=2,
        )

    def adapt(self, proposed_sample: npt.NDArray, log_acceptance_probability: float,
              current_sample: npt.NDArray,
              subchain_log_acceptance_probabilities: list[float] | None = None) -> None:
        """
        Feed one accept/reject outcome to the proposal; no-op unless the proposal adapts.

        Called by the algorithms once per (outer) iteration, AFTER the accept/reject decision
        has been applied to the chain (2026-09-20), with

        * ``proposed_sample``: the proposed parameters,
        * ``log_acceptance_probability``: the log of their Metropolis acceptance probability
          (``-inf`` = probability 0, used by DAMH for pre-rejected iterations),
        * ``current_sample``: the chain state AFTER the decision (the proposal if it was
          accepted, the previous state otherwise) -- what a Haario-style covariance estimator
          needs,
        * ``subchain_log_acceptance_probabilities``: in a DAMH stage, the per-step log
          acceptance probabilities the surrogate sub-chain computed (one per sub-chain step,
          in order; ``-inf`` for a non-finite or out-of-bounds sub-chain proposal); ``None`` in
          an MH stage. Passed on EVERY outer iteration, pre-rejected ones included.

        Which signal drives what (S6, 2026-10-10): the proposal that generated the sub-chain
        steps adapts its STEP on the sub-chain probabilities -- they are its own acceptance
        probabilities (``GaussRandomWalk_adaptive`` / ``PCN_adaptive``: one Robbins-Monro step
        per sub-chain step; the Hamiltonian dual averaging: their mean). The outer
        ``log_acceptance_probability`` drives the step only in an MH stage, where it IS the
        proposal's own acceptance probability; in a DAMH stage it measures the surrogate error,
        not the step (``library_notes/16_adaptivity_options_research_2026-09-20.md`` §2 items 1,
        2 and 8). State-based estimates (the random walk's covariance shape) use
        ``current_sample``, once per outer iteration.

        The fixed signature makes a wrong keyword an error for every proposal, not only for
        the adaptive ones.
        """

    def choose_group(self):
        """
        Chooses the group of parameters to update (only for block proposal).
        """
        pass

    def set_gradient_functions(self, log_likelihood_gradient_function: Callable, log_prior_gradient_function: Callable):
        self.log_likelihood_gradient = log_likelihood_gradient_function
        self.log_prior_gradient = log_prior_gradient_function

    def adapted_summary(self) -> dict:
        """
        Diagnostic snapshot of this proposal's adapted state, for the carry-over report
        (2026-09-21); ``{}`` unless overridden. Unlike :meth:`carry_over`, this is NEVER
        consumed by ``build_proposal`` -- it exists only so ``continuation.save_carry_over``
        and the HTML report can show what the pooled adaptation actually looked like (e.g. the
        random walk's ``base_cov``/``log_sigma`` separately from the combined ``sd_or_cov``
        ``carry_over`` hands on). Must be called after ``set_pooled_state`` so the values are
        the pooled ones, and must return only numpy-savable values (floats, ints, arrays).
        """
        return {}

    # -- deferred adaptation (2026-10-23, paper §6.5) -----------------------------------
    def set_deferred_adaptation(self, deferred: bool) -> None:
        """
        Switch deferred adaptation on or off (2026-10-23, paper §6.5, "One step of the
        production stage", step (4)).

        In deferred mode the parameters an adaptive proposal actually proposes with (its LIVE
        parameters) change only at :meth:`apply_pending_adaptation` (= an installation), and
        the acceptance-FEEDBACK recursion (Robbins-Monro scale / logit, dual averaging) advances
        ONCE per installation, on the mean acceptance probability ``adapt()`` gathered since the
        previous one: the recursion's index counts installations, so the adaptation is
        closed-loop at the installation time scale (a per-sub-step recursion fed by acceptances
        of frozen parameters would be open-loop and run off, 2026-10-23 smoke run). State-based
        estimates (the random walk's covariance shape) and the ``adaptation_stats`` periods keep
        following ``adapt()``. Switching it off applies once (with the gathered acceptances)
        and returns to the default behaviour.

        Base implementation: a fixed proposal has nothing to defer, so this does nothing.
        """

    def apply_pending_adaptation(self) -> bool:
        """
        Install the recursion's current values as the live parameters (deferred mode only,
        2026-10-23, paper §6.5); returns ``True`` iff the live parameters changed.

        Base implementation: a fixed proposal has nothing pending, returns ``False``.
        """
        return False

    # accumulator of the acceptance probabilities gathered between installations (deferred mode)
    _deferred_alpha_sum: float = 0.0
    _deferred_alpha_count: int = 0
    _deferred_index: int = 0  # installations that advanced the feedback recursion

    def _gather_deferred_alpha(self, alpha: float) -> None:
        self._deferred_alpha_sum += alpha
        self._deferred_alpha_count += 1

    def _take_deferred_mean_alpha(self) -> float | None:
        """Mean of the gathered acceptance probabilities (``None`` if none), accumulator reset."""
        if self._deferred_alpha_count == 0:
            return None
        mean_alpha = self._deferred_alpha_sum / self._deferred_alpha_count
        self._deferred_alpha_sum = 0.0
        self._deferred_alpha_count = 0
        return mean_alpha


class _MultivariateNormalDraw:
    """
    ``RandomState.multivariate_normal(mean, cov)`` with the factor of ``cov`` cached (2026-11-24).

    numpy's legacy routine runs an SVD of ``cov`` on EVERY call (0.7 ms at d = 137,
    ``library_notes/45_*``); this keeps its factor ``sqrt(s)[:, None] * v`` and repeats its
    arithmetic (a ``standard_normal(d)`` row times the factor, plus the mean), so the draws and the
    random stream are bit for bit those of ``multivariate_normal`` (``tests/unit/test_proposals.py``).
    The factor is recomputed whenever ``cov`` is a different array object than the cached one;
    numpy's "not symmetric positive-semidefinite" warning is then issued once per matrix instead of
    at every draw.
    """

    def __init__(self) -> None:
        self._cov: npt.NDArray | None = None
        self._factor: npt.NDArray | None = None

    def __call__(self, generator: np.random.RandomState, mean: npt.NDArray, cov: npt.NDArray) -> npt.NDArray:
        if cov is not self._cov:
            matrix = np.array(cov).astype(np.double)
            (_, s, v) = np.linalg.svd(matrix)
            if not np.allclose(np.dot(v.T * s, v), matrix, rtol=1e-8, atol=1e-8):
                warnings.warn("covariance is not symmetric positive-semidefinite.", RuntimeWarning)
            self._cov, self._factor = cov, np.sqrt(s)[:, None] * v
        mean = np.array(mean)
        x = generator.standard_normal([mean.shape[0]]).reshape(-1, mean.shape[0])
        x = np.dot(x, self._factor)
        x += mean
        x.shape = (mean.shape[0],)
        return x


class GaussRandomWalk(Proposal):  # initiated by SAMPLERs
    """Symmetric Gaussian random-walk proposal (no prior assumption): ``x' = x + N(0, sd_or_cov)``."""

    def __init__(self, no_parameters, sd_or_cov=1.0, seed=0) -> None:
        super().__init__()
        self.no_parameters = no_parameters
        self._generator = np.random.RandomState(seed=seed)
        self._multivariate_draw = _MultivariateNormalDraw()
        self.set_covariance(sd_or_cov=sd_or_cov)

    def set_covariance(self, sd_or_cov: npt.ArrayLike) -> None:
        # sd_or_cov is scalar/vector/covariance matrix:
        if np.isscalar(sd_or_cov):
            self.sd_or_cov = np.full((self.no_parameters,), sd_or_cov)
        else:
            self.sd_or_cov = np.array(sd_or_cov)
        if self.sd_or_cov.ndim == 1:  # proposal - normal uncorrelated
            self.propose_sample = self._propose_sample_uncorrelated
        else:  # proposal - normal correlated
            self.propose_sample = self._propose_sample_multivariate

    def _propose_sample_uncorrelated(self, current_sample: npt.NDArray) -> npt.NDArray:
        proposed_sample = self._generator.normal(current_sample, self.sd_or_cov)
        return proposed_sample

    def _propose_sample_multivariate(self, current_sample: npt.NDArray) -> npt.NDArray:
        proposed_sample = self._multivariate_draw(self._generator, current_sample, self.sd_or_cov)
        return proposed_sample

    def get_log_acceptance_probability(self, log_likelihood_proposed, log_likelihood_current,
                                       log_prior_proposed, log_prior_current) -> tuple[float, float]:
        # simple since the proposal distribution is symmetrical
        likelihood_part = log_likelihood_proposed - log_likelihood_current
        prior_part = log_prior_proposed - log_prior_current
        return likelihood_part, prior_part


#: generalized pCN (2026-11-24, placeholder): relative tolerance of the symmetry check of ``reference_cov``
#: (``max |S - S^T| <= tol * max(1, max |S|)``); a smaller asymmetry is removed by ``(S + S^T) / 2``
GENERALIZED_PCN_SYMMETRY_RTOL = 1e-8
#: generalized pCN (2026-11-24, placeholder): eigenvalues of ``reference_cov`` above 1 by at most this
#: are clipped to 1; a larger excess raises ``ValueError``
GENERALIZED_PCN_EIGENVALUE_CLIP = 1e-8
#: generalized pCN (2026-11-24, placeholder): directions with ``1 - c_i <=`` this are plain pCN directions
GENERALIZED_PCN_UNIT_TOLERANCE = 1e-12


def generalized_pcn_reference(reference_cov: npt.ArrayLike,
                              no_parameters: int | None = None) -> tuple[npt.NDArray, npt.NDArray]:
    """
    Validate the reference covariance ``Sigma`` of a generalized pCN proposal (Rudolf & Sprungk
    2018; 2026-11-24) and return ``(V_r, c_r)``: the eigenvectors (``d x r``) and eigenvalues of
    ``Sigma = V diag(c) V^T`` whose ``c_i < 1`` (``1 - c_i > GENERALIZED_PCN_UNIT_TOLERANCE``); the
    remaining directions move as plain pCN. ``r = 0`` (e.g. ``Sigma = I``) gives empty arrays.

    Raises ``ValueError`` for a matrix that is not square (or not ``(no_parameters, no_parameters)``
    when given), not finite, not symmetric within ``GENERALIZED_PCN_SYMMETRY_RTOL`` (relative), with an
    eigenvalue ``<= 0`` or one above ``1 + GENERALIZED_PCN_EIGENVALUE_CLIP``; a smaller excess is
    clipped to 1, a tiny asymmetry is symmetrised away.
    """
    matrix = np.array(reference_cov, dtype=float)
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]:
        raise ValueError(f"PCN.reference_cov must be a square matrix, got shape {matrix.shape}")
    if no_parameters is not None and matrix.shape != (no_parameters, no_parameters):
        raise ValueError(f"PCN.reference_cov must have shape ({no_parameters}, {no_parameters}) "
                         f"(the number of parameters), got {matrix.shape}")
    if not np.all(np.isfinite(matrix)):
        raise ValueError("PCN.reference_cov contains non-finite entries")
    asymmetry = float(np.max(np.abs(matrix - matrix.T)))
    if asymmetry > GENERALIZED_PCN_SYMMETRY_RTOL * max(1.0, float(np.max(np.abs(matrix)))):
        raise ValueError(f"PCN.reference_cov must be symmetric, got max |S - S^T| = {asymmetry:.3g}")
    matrix = 0.5 * (matrix + matrix.T)
    eigenvalues, eigenvectors = np.linalg.eigh(matrix)
    if eigenvalues[0] <= 0.0:
        raise ValueError(f"PCN.reference_cov must be positive definite, got the eigenvalue {eigenvalues[0]:.6g} "
                         "(eigenvalues must lie in (0, 1])")
    if eigenvalues[-1] > 1.0 + GENERALIZED_PCN_EIGENVALUE_CLIP:
        raise ValueError(f"PCN.reference_cov must have eigenvalues in (0, 1] (it is a posterior covariance in the "
                         f"prior's internal coordinates, where the prior covariance is I), got the eigenvalue "
                         f"{eigenvalues[-1]:.6g}")
    eigenvalues = np.minimum(eigenvalues, 1.0)
    reduced = 1.0 - eigenvalues > GENERALIZED_PCN_UNIT_TOLERANCE
    return np.ascontiguousarray(eigenvectors[:, reduced]), eigenvalues[reduced].copy()


def reference_cov_fingerprint(reference_cov: npt.ArrayLike) -> float:
    """
    Short fingerprint of a generalized pCN's ``reference_cov`` (2026-11-24): the first 52 bits of
    the SHA-256 of its shape and float64 bytes, as a float (exact in float64). It travels in the
    carry-over next to ``"beta_generalized"`` so that a tuned ``beta`` is handed on only to a
    stage with the same matrix; numeric so that the carry-over prints and ``.npz`` file keep it.
    """
    array = np.ascontiguousarray(np.asarray(reference_cov, dtype=np.float64))
    digest = hashlib.sha256(repr(array.shape).encode() + array.tobytes()).hexdigest()
    return float(int(digest[:13], 16))


def fingerprint_hex(fingerprint: float) -> str:
    """The 13-hex-digit identifier of a :func:`reference_cov_fingerprint` value (2026-11-24): the same
    string names the ``reference_cov_<hex>.npy`` file of the run output and labels the HTML report."""
    return format(int(fingerprint), "013x")


def is_unit_covariance(sd_or_cov: npt.ArrayLike) -> bool:
    """``True`` iff ``sd_or_cov`` (scalar or vector of sds, or a covariance matrix) is exactly the
    identity covariance -- what a generalized pCN needs of the internal prior (2026-11-24)."""
    array = np.asarray(sd_or_cov, dtype=float)
    if array.ndim <= 1:
        return bool(np.all(array == 1.0))
    return array.ndim == 2 and array.shape[0] == array.shape[1] \
        and bool(np.array_equal(array, np.eye(array.shape[0])))


class PCN(Proposal):  # preconditioned Crank-Nicolson proposal
    """
    Preconditioned Crank-Nicolson proposal: ``get_log_acceptance_probability`` drops
    the prior ratio unconditionally, which is only correct when the internal prior
    really is ``N(prior_mean, prior_sd_or_cov)`` -- ``build_proposal`` enforces this by
    only constructing a ``PCN`` for a ``Normal`` or ``PriorIndependentComponents``
    prior (whose internal prior is standard normal by design), see
    ``proposal_builder.py:_prior_is_gaussian``. Constructing this class directly with a
    non-Gaussian prior silently produces an incorrect chain; go through
    ``build_proposal``/``Stage(proposal=surrDAMH.proposals.PCN(...))`` instead of instantiating it by hand.

    Generalized pCN (Rudolf & Sprungk 2018; 2026-11-24): with ``reference_cov = Sigma`` (eigenvalues
    in ``(0, 1]``, prior covariance ``I``) the proposal is ``x' = m + A (x - m) + B xi``,
    ``xi ~ N(0, I)``, with the SYMMETRIC ``A = V diag(sqrt(1 - beta^2 c)) V^T`` and
    ``B = V diag(beta sqrt(c)) V^T`` (``Sigma = V diag(c) V^T``): ``A`` symmetric and ``A^2 + B^2 = I``
    make it reversible w.r.t. ``N(m, I)``, so the acceptance stays the likelihood ratio. Only the
    ``r`` directions with ``c_i < 1`` are stored (``V_r``, ``c_r``); the others are plain pCN, which
    the formula writes as ``a0 = sqrt(1 - beta^2)`` plus corrections in ``V_r``. The coefficients
    are computed from the CURRENT ``self.beta`` at every call (the adaptive subclass changes it).
    ``Sigma = I`` (``r = 0``) proposes exactly what plain pCN proposes, bit for bit.
    """

    def __init__(self, no_parameters: int, beta: float, prior_mean: npt.NDArray,
                 prior_sd_or_cov: npt.ArrayLike, seed: int = 0,
                 reference_cov: npt.ArrayLike | None = None) -> None:
        """
        Args:
            no_parameters: number of parameters
            beta: pCN step size in (0, 1]
            prior_mean: mean of the Gaussian prior
            prior_sd_or_cov: standard deviations (1D) or covariance matrix (2D) of the prior
            seed: random seed for reproducibility
            reference_cov: ``None`` (default) = plain pCN. A ``(d, d)`` symmetric matrix with
                eigenvalues in ``(0, 1]`` = generalized pCN (2026-11-24, see the class
                docstring); needs ``prior_sd_or_cov`` = the identity (``ValueError`` otherwise).
        """
        super().__init__()
        assert 0 < beta <= 1, f"pCN beta must be in (0, 1], got {beta}"
        self.no_parameters = no_parameters
        self.beta = beta
        self.prior_mean = np.array(prior_mean)
        self._generator = np.random.RandomState(seed=seed)
        self._multivariate_draw = _MultivariateNormalDraw()
        self._set_prior_covariance(prior_sd_or_cov)
        # generalized pCN (2026-11-24): eigen-decomposition once; None/empty = plain pCN formula
        self.generalized = reference_cov is not None
        self._reference_vectors: npt.NDArray | None = None
        self._reference_eigenvalues: npt.NDArray | None = None
        self.reference_cov_fingerprint: float | None = None
        if self.generalized:
            if not is_unit_covariance(prior_sd_or_cov):
                raise ValueError("generalized pCN (PCN.reference_cov) needs a prior with identity covariance "
                                 "(any mean)")
            vectors, eigenvalues = generalized_pcn_reference(reference_cov, no_parameters)
            if eigenvalues.size > 0:  # r = 0: nothing to correct, the plain formula is used
                self._reference_vectors, self._reference_eigenvalues = vectors, eigenvalues
            self.reference_cov_fingerprint = reference_cov_fingerprint(reference_cov)

    def _set_prior_covariance(self, sd_or_cov: npt.ArrayLike) -> None:
        if np.isscalar(sd_or_cov):
            self._prior_sd = np.full((self.no_parameters,), sd_or_cov)
            self._is_diagonal = True
        else:
            arr = np.array(sd_or_cov)
            if arr.ndim == 1:
                self._prior_sd = arr
                self._is_diagonal = True
            else:
                self._prior_cov = arr
                self._is_diagonal = False

    def propose_sample(self, current_sample: npt.NDArray) -> npt.NDArray:
        # xi* = m + sqrt(1 - beta^2) * (xi - m) + beta * eta,  eta ~ N(0, C_0)
        shift = current_sample - self.prior_mean
        if self._is_diagonal:
            noise = self._generator.normal(np.zeros(self.no_parameters), self._prior_sd)
        else:
            noise = self._multivariate_draw(self._generator, np.zeros(self.no_parameters), self._prior_cov)
        if self._reference_vectors is None:
            return self.prior_mean + np.sqrt(1 - self.beta**2) * shift + self.beta * noise
        # generalized pCN (2026-11-24): x' = m + A s + B xi with A, B symmetric functions of Sigma,
        # written as plain pCN plus corrections in the r directions with c_i < 1
        V, c = self._reference_vectors, self._reference_eigenvalues
        a0 = np.sqrt(1 - self.beta**2)
        a = np.sqrt(1.0 - self.beta**2 * c)
        b = self.beta * np.sqrt(c)
        return (self.prior_mean + a0 * shift + V @ ((a - a0) * (V.T @ shift))
                + self.beta * noise + V @ ((b - self.beta) * (V.T @ noise)))

    def get_log_acceptance_probability(self, log_likelihood_proposed: float, log_likelihood_current: float,
                                       log_prior_proposed: float, log_prior_current: float) -> tuple[float, float]:
        # pCN: prior cancels by construction, acceptance depends only on likelihood
        return log_likelihood_proposed - log_likelihood_current, 0.0


class GaussRandomWalk_adaptive(GaussRandomWalk):  # initiated by SAMPLERs
    """
    Adaptive Gaussian random walk: shrinkage-regularised Haario covariance for the SHAPE and a
    Robbins-Monro recursion on the log-scale for the SCALE (rewritten 2026-09-20, recommendation
    2 of ``library_notes/16_adaptivity_options_research_2026-09-20.md`` §5; prototype formulas in
    that study's ``proto/RESULTS_PROTO.md`` §1, "AMShrinkRM").

    Per ``adapt()`` call (one per outer iteration of the stage)::

        for alpha in alphas:     (see below: one value in an MH stage, K in a DAMH stage)
            n_scale     += 1
            log_sigma   += n_scale**(-0.7) * (alpha - target_rate)  [Andrieu & Thoms 2008 Alg. 4]
        n           += 1
        (mean, M2)   = Welford update with the POST-decision chain state  [C1: done by the
                       algorithm on the shared PosteriorStatistics, see "Statistics" below]

    and, every ``period`` iterations once ``statistics.n >= warmup``::

        C            = M2 / (n - 1)                               [Haario et al. 2001 estimator]
        delta        = min(1, 2d/n)
        C            = (1 - delta) * C + delta * (tr C / d) * I    [Ledoit-Wolf-style shrinkage]
        base_cov     = (2.38**2/d) * (C + 1e-6 * (tr C / d) * I)   [relative ridge]

    (2026-11-19) started with a non-isotropic ``sd_or_cov`` ``C0``, the shrinkage and the ridge use
    ``s * C0``, ``s = tr(C0^-1 C) / d``, in place of ``(tr C / d) * I`` (``shrinkage_target``);
    ``adapt_shape=False`` installs nothing: only the scale adapts.

    The proposal is ``x' = x + exp(log_sigma) * L z``, ``L L^T = base_cov``, ``z ~ N(0, I)``;
    ``self.sd_or_cov`` is kept equal to ``exp(2*log_sigma) * base_cov`` (always 2-D) so that every
    existing reader of it -- the stage hand-over, ``as_covariance_matrix``, the start-up prints --
    keeps working.

    What was REMOVED with the rewrite (breaking, see CHANGELOG): ``corr_limit`` (the entrywise
    correlation clip, which made the covariance indefinite and had numpy draw ~every proposal
    through an SVD fallback -- 19 750 warnings in a 20 000-evaluation prototype run), the
    ``sample_limit`` bounded history (unstable: a 4-orders-of-magnitude scale blow-up in the
    2026-09-18 study), the ``coef`` acceptance feedback, the stored sample/weight history and the
    degenerate-weights guard they needed. The ridge is RELATIVE to ``tr C / d`` rather than the
    prototype's absolute ``1e-6``, so the regularisation does not depend on the units of the
    parameters.

    Which signal drives what (S6, 2026-10-10). ``alphas`` is

    * MH stage (``subchain_log_acceptance_probabilities is None``): the single value
      ``min(1, exp(log_acceptance_probability))`` -- bit for bit the recursion before S6
      (``n_scale == n`` throughout);
    * DAMH stage: ``min(1, exp(la_j))`` for every sub-chain step ``j = 1..K`` in order, i.e. the
      proposal's OWN per-step acceptance probabilities against the surrogate posterior (``-inf``
      = 0 for a non-finite / out-of-bounds sub-chain proposal), on every outer iteration
      including the pre-rejected ones. The outer (exact) acceptance probability is NOT used for
      the scale: it measures the surrogate error, not the step, and feeding it back made the
      per-step scale 1.5-7x too large for ``K = 5..20`` (S6 evidence in CHANGELOG.md, note 21
      §6 item 4, `16` §2 items 1-2). ``n_scale`` then counts sub-chain steps (``K`` per call), so
      the gain ``n_scale**(-0.7)`` decays per sub-chain step.

    The SHAPE (Welford statistics, covariance install every ``period`` calls once
    ``statistics.n >= warmup``) and the ``adaptation_stats`` rows stay keyed on ``n`` = the number of
    ``adapt()`` calls = outer iterations, in every stage. ``adaptation_stats`` column
    ``mean_acceptance_probability`` is the mean of the ``alphas`` of the period: the outer
    acceptance probability in an MH stage, the sub-chain per-step acceptance probability in a
    DAMH stage. The OUTER acceptance of a DAMH stage is still reported (``notes``,
    ``subchain_stats``) but no longer targeted.

    Statistics (C1, 2026-10-11, author decision D7). The Welford statistics ``(n, mean, M2)`` live
    in a ``PosteriorStatistics`` object (``modules/posterior_statistics.py``). In a sampling stage
    it is the chain's ONE persistent object (``statistics=<shared>``): the algorithm updates it
    once per outer iteration of every stage, BEFORE calling ``adapt()``, and the runners pool it
    across ranks and carry it to the next stage and run. ``adapt()`` then only reads it: the
    install condition is ``statistics.n >= warmup`` (every ``period`` ``adapt()`` calls). In the
    first stage of a run the object starts empty and ``statistics.n == n``, so the stage is bit
    for bit the code before C1; a LATER adaptive random-walk stage starts with the pooled
    statistics of all previous stages and installs its shape at its first period boundary. With
    ``statistics=None`` (default; a stand-alone proposal, the S2 exact step's own random walk)
    the proposal owns a private object and updates it in ``adapt()`` itself, exactly as before.

    Cross-rank hand-over: the runners pool the statistics (one ``Allgather`` of
    ``PosteriorStatistics.as_vector()`` per stage end); ``adapted_state()`` /
    ``set_pooled_state()`` exchange only the effective log-scale (averaged), and with several
    rows ``set_pooled_state`` re-installs the shape from the (already pooled) statistics.
    ``n_scale`` is not pooled.

    Deferred adaptation (2026-10-23, paper §6.5; ``set_deferred_adaptation``): the live pair
    ``(_live_log_sigma, _live_L)`` changes only at ``apply_pending_adaptation``, which makes ONE
    Robbins-Monro step ``log_sigma += j**(-0.7) * (mean alpha - target_rate)`` on the acceptance
    probabilities gathered since the previous installation, ``j`` counting installations
    (closed-loop at the installation time scale); the shape install stays per period.
    """

    #: column names of ``adaptive_stats/<stage>/rank%04d.csv`` (see docs/outputs.md)
    adaptation_stats_header = ["n", "mean_acceptance_probability", "log_sigma",
                              "trace_C_over_d", "shrinkage_delta"]

    #: deferred adaptation (2026-10-23, paper §6.5): ``True`` = ``propose_sample`` draws with the
    #: live pair ``(_live_log_sigma, _live_L)``, changed only by ``apply_pending_adaptation``, and
    #: ``log_sigma`` makes ONE Robbins-Monro step per installation, ``log_sigma += j**(-0.7) *
    #: (mean alpha since the last installation - target_rate)``, ``j = _deferred_index`` counting
    #: installations; the covariance shape is still installed at ``adapt()`` period boundaries
    _deferred_adaptation: bool = False

    def __init__(self, no_parameters: int, sd_or_cov: npt.ArrayLike = 1.0, seed: int = 0,
                 target_rate: float = 0.234, period: int = 10, warmup: int = 100,
                 statistics: PosteriorStatistics | None = None, adapt_shape: bool = True) -> None:
        """
        Args:
            no_parameters: dimension of the parameter space.
            sd_or_cov: initial proposal scale (scalar sd, vector of sds, or covariance matrix).
                Only the starting point of the recursion -- both scale and shape are learned.
                2026-11-19: if it is NOT a multiple of the identity (a vector of unequal sds, a
                non-isotropic matrix), it is also the shrinkage target of every shape install
                (``shrinkage_target``, see :meth:`_install_covariance_from_statistics`); a scalar,
                equal sds or ``c * I`` give ``shrinkage_target = None`` (shrinkage towards the
                identity, as before). Only the value given HERE counts, not a later
                :meth:`set_covariance` (``build_proposal`` passes the stage spec's ``scale``
                here and a carried-over covariance only through ``set_covariance``).
            seed: seed of this proposal's random generator.
            target_rate: target acceptance rate of the Robbins-Monro scale recursion
                (``RandomWalk.target_rate``; 0.234 is the high-dimensional RWM optimum).
            period: re-estimate the covariance every ``period`` ``adapt()`` calls.
            warmup: no covariance is installed before ``statistics.n >= warmup`` (the scale
                recursion runs from the first call).
            statistics: the chain's shared ``PosteriorStatistics`` (updated by the algorithm,
                only read here); ``None`` = a private object updated by ``adapt()`` itself (C1).
            adapt_shape: ``False`` (2026-11-19, ``RandomWalk.adapt_shape``): only the scale
                adapts; ``base_cov`` keeps the starting covariance's shape for good (no install
                in ``adapt()``, ``set_pooled_state`` or ``build_exact_step_proposal``), and the
                ``adaptation_stats`` columns ``trace_C_over_d`` / ``shrinkage_delta`` stay NaN.
        """
        Proposal.__init__(self)  # not GaussRandomWalk.__init__: the covariance is set below
        self.no_parameters = int(no_parameters)
        self._generator = np.random.RandomState(seed=seed)
        self.target_rate = float(target_rate)
        self.period = int(period)
        self.warmup = int(warmup)
        self.scale_factor = 2.38 ** 2 / self.no_parameters

        self.n = 0  # adapt() calls = outer iterations: the period counter
        self.n_scale = 0  # Robbins-Monro steps of log_sigma (= n in MH, sub-chain steps in DAMH)
        self._owns_statistics = statistics is None
        self.statistics = PosteriorStatistics(self.no_parameters) if statistics is None else statistics
        if self.statistics.d != self.no_parameters:
            raise ValueError(f"statistics of dimension {self.statistics.d} for a {self.no_parameters}-D random walk")
        self.log_sigma = 0.0
        self._trace_over_d = np.nan  # of the last installed covariance estimate
        self._shrinkage_delta = np.nan
        self._period_alpha_sum = 0.0
        self._period_alpha_count = 0
        self.adaptation_stats_rows: list[tuple] = []
        self.adapt_shape = bool(adapt_shape)

        self.set_covariance(sd_or_cov=sd_or_cov)
        self._set_shrinkage_target()

    def _set_shrinkage_target(self) -> None:
        """``shrinkage_target`` = the starting ``base_cov`` unless it is a multiple of the identity
        (then ``None``: the shrinkage towards ``(tr C / d) I`` of before, bit for bit), with its
        Cholesky factor (2026-11-19). A starting matrix that is not positive definite cannot be a
        target: ``None`` with a warning."""
        start = self.base_cov
        self.shrinkage_target = None
        self._shrinkage_target_cholesky = None
        if np.array_equal(start, start[0, 0] * np.eye(self.no_parameters)):
            return
        symmetric = 0.5 * (start + start.T)
        try:
            cholesky = np.linalg.cholesky(symmetric)
        except np.linalg.LinAlgError:
            warnings.warn("GaussRandomWalk_adaptive: the starting covariance is not positive definite; the shape "
                          "estimate shrinks towards the identity instead of it", RuntimeWarning, stacklevel=3)
            return
        self.shrinkage_target = symmetric
        self._shrinkage_target_cholesky = cholesky

    # the statistics' mean / scatter, under the names the proposal used before C1
    @property
    def mean(self) -> npt.NDArray:
        return self.statistics.mean

    @mean.setter
    def mean(self, value: npt.NDArray) -> None:
        self.statistics.mean = value

    @property
    def M2(self) -> npt.NDArray:
        return self.statistics.M2

    @M2.setter
    def M2(self, value: npt.NDArray) -> None:
        self.statistics.M2 = value

    # -- proposal -----------------------------------------------------------------------
    def set_covariance(self, sd_or_cov: npt.ArrayLike) -> None:
        """Replace the (unscaled) base covariance; ``log_sigma`` and the statistics are kept.

        Overrides ``GaussRandomWalk.set_covariance``, which would install one of the two
        fixed-covariance ``propose_sample`` implementations as an instance attribute and thereby
        shadow this class's own ``propose_sample``.
        """
        self.base_cov = as_covariance_matrix(sd_or_cov, self.no_parameters)
        self._refactor()

    def _update_public_covariance(self) -> None:
        """``sd_or_cov`` is the covariance the proposal actually draws with, ``exp(2 log_sigma)
        * base_cov``; it depends on the scale, which changes on every ``adapt()`` call."""
        self.sd_or_cov = np.exp(2.0 * self.log_sigma) * self.base_cov

    def _refactor(self) -> None:
        """Recompute the Cholesky factor of ``base_cov`` and the public ``sd_or_cov``.

        Only needed when ``base_cov`` itself changed: ``propose_sample`` multiplies ``L`` by
        ``exp(log_sigma)``, so a scale-only update needs no factorisation.
        """
        symmetric = 0.5 * (self.base_cov + self.base_cov.T)
        try:
            self.L = np.linalg.cholesky(symmetric)
        except np.linalg.LinAlgError:
            # never observed with the shrinkage+ridge above; kept so that a pathological
            # estimate degrades to its PSD projection instead of aborting the run
            eigenvalues, eigenvectors = np.linalg.eigh(symmetric)
            self.L = eigenvectors @ np.diag(np.sqrt(np.clip(eigenvalues, 1e-14, None)))
        self._update_public_covariance()

    def propose_sample(self, current_sample: npt.NDArray) -> npt.NDArray:
        z = self._generator.standard_normal(self.no_parameters)
        if self._deferred_adaptation:
            return current_sample + np.exp(self._live_log_sigma) * (self._live_L @ z)
        return current_sample + np.exp(self.log_sigma) * (self.L @ z)

    # -- deferred adaptation (2026-10-23, paper §6.5) -----------------------------------
    def set_deferred_adaptation(self, deferred: bool) -> None:
        """See ``Proposal.set_deferred_adaptation``. The live parameters are the pair
        ``(_live_log_sigma, _live_L)``; ``log_sigma``, ``L``, ``base_cov`` and ``sd_or_cov`` keep
        following the recursion (so in deferred mode ``sd_or_cov`` is the RECURSION's covariance,
        not the one drawn with -- see :attr:`live_covariance`). ``adapted_state``,
        ``set_pooled_state``, ``carry_over`` and ``adapted_summary`` operate on the recursion."""
        if deferred and not self._deferred_adaptation:
            self._take_deferred_mean_alpha()  # start with an empty accumulator
            self._install_live()
            self._deferred_adaptation = True
        elif not deferred and self._deferred_adaptation:
            self.apply_pending_adaptation()
            self._deferred_adaptation = False

    def _install_live(self) -> bool:
        changed = bool(getattr(self, "_live_log_sigma", None) != self.log_sigma
                       or not np.array_equal(getattr(self, "_live_L", None), self.L))
        self._live_log_sigma = self.log_sigma
        self._live_L = self.L.copy()
        return changed

    def apply_pending_adaptation(self) -> bool:
        """One Robbins-Monro step of ``log_sigma`` on the mean acceptance probability gathered
        since the last installation (if any), then ``(log_sigma, L)`` -> the live pair (deferred
        mode only, 2026-10-23, paper §6.5); ``True`` iff the live pair changed."""
        if not self._deferred_adaptation:
            return False
        mean_alpha = self._take_deferred_mean_alpha()
        if mean_alpha is not None:
            self._deferred_index += 1
            self.log_sigma += self._deferred_index ** (-0.7) * (mean_alpha - self.target_rate)
            self._update_public_covariance()
        return self._install_live()

    @property
    def live_covariance(self) -> npt.NDArray:
        """Diagnostic (2026-10-23, paper §6.5): the covariance ``propose_sample`` actually draws
        with, ``exp(2 log_sigma) L L^T`` of the live pair in deferred mode (of the recursion
        otherwise, where it equals ``sd_or_cov`` up to rounding)."""
        if self._deferred_adaptation:
            return np.exp(2.0 * self._live_log_sigma) * (self._live_L @ self._live_L.T)
        return np.exp(2.0 * self.log_sigma) * (self.L @ self.L.T)

    # -- adaptation ---------------------------------------------------------------------
    def adapt(self, proposed_sample: npt.NDArray, log_acceptance_probability: float,
              current_sample: npt.NDArray,
              subchain_log_acceptance_probabilities: list[float] | None = None) -> None:
        if self._deferred_adaptation:
            # deferred (2026-10-23): gather only; the scale steps once per installation
            for alpha in _own_acceptance_probabilities(log_acceptance_probability,
                                                       subchain_log_acceptance_probabilities):
                self._gather_deferred_alpha(alpha)
                self._period_alpha_sum += alpha
                self._period_alpha_count += 1
        else:
            # scale: one Robbins-Monro step per acceptance probability of THIS proposal's own moves
            for alpha in _own_acceptance_probabilities(log_acceptance_probability,
                                                       subchain_log_acceptance_probabilities):
                self.n_scale += 1
                self.log_sigma += self.n_scale ** (-0.7) * (alpha - self.target_rate)
                self._period_alpha_sum += alpha
                self._period_alpha_count += 1
        self.n += 1

        # Welford update of the POST-decision chain state: done here only for a private object;
        # a shared one has already been updated by the algorithm for this iteration (C1)
        if self._owns_statistics:
            self.statistics.update(current_sample)

        if self.statistics.n >= self.warmup and self.n % self.period == 0 \
                and self._install_covariance_from_statistics():
            self._refactor()  # base_cov changed: re-factorise (once per period at most)
        else:
            self._update_public_covariance()  # scale-only update, no factorisation needed
        if self.n % self.period == 0:
            self.adaptation_stats_rows.append((
                self.n,
                self._period_alpha_sum / max(self._period_alpha_count, 1),
                self.log_sigma,
                self._trace_over_d,
                self._shrinkage_delta,
            ))
            self._period_alpha_sum = 0.0
            self._period_alpha_count = 0

    def _install_covariance_from_statistics(self, n: int | None = None,
                                            scatter: npt.NDArray | None = None) -> bool:
        """``base_cov`` = ``2.38^2/d * statistics.covariance()``: the Welford scatter with shrinkage
        towards ``(tr C / d) I`` plus a relative ridge (``PosteriorStatistics.shrunk_covariance``).
        ``n``/``scatter`` given: from those instead of ``self.statistics`` (kept for the reference
        implementations in the tests).

        The scale recursion learns ``log_sigma`` RELATIVE to ``base_cov``, so replacing
        ``base_cov`` by an estimate of a different magnitude would apply the learned scale to the
        wrong base and make the effective covariance ``exp(2 log_sigma) * base_cov`` jump by the
        ratio of the two traces (2026-09-21: from an initial sd of 0.001 on a unit-scale target the
        effective sd jumped 0.8 -> 776 at ``n = warmup`` and the chain froze for thousands of
        iterations). ``log_sigma`` is therefore shifted so that the trace of the effective
        covariance is continuous across the install: the shape update changes only the shape and
        the scale stays with the Robbins-Monro recursion. The starting ``sd_or_cov`` then matters
        only during the warm-up.

        Shrinkage target (2026-11-19): with a non-isotropic starting covariance
        (``shrinkage_target`` set in ``__init__``) the estimate shrinks towards it,
        ``(1 - delta) C + delta s C0`` with ``s = tr(C0^-1 C) / d``, instead of towards
        ``(tr C / d) I``, so an informative start (e.g. a Laplace approximation) is not replaced by
        a multiple of the identity while ``delta`` is large. ``adapt_shape=False``: nothing is ever
        installed (returns ``False``).

        Returns ``True`` iff a new ``base_cov`` was installed (so the caller knows whether the
        Cholesky factor has to be recomputed)."""
        if not self.adapt_shape:
            return False
        statistics = self.statistics
        if n is not None:
            statistics = PosteriorStatistics(self.no_parameters)
            statistics.n, statistics.M2 = int(n), np.asarray(scatter, dtype=float)
        if self.shrinkage_target is None:
            estimate = statistics.shrunk_covariance()
        else:
            estimate = statistics.shrunk_covariance(target=self.shrinkage_target,
                                                    target_cholesky=self._shrinkage_target_cholesky)
        if estimate is None:
            # n < 2, a chain that never moved, or a non-finite statistic: keep the previous
            # covariance instead of installing a singular one the proposal could never leave
            return False
        C_regularised, trace_over_d, delta = estimate
        previous_trace = float(np.trace(self.base_cov))
        self.base_cov = self.scale_factor * C_regularised
        # keep exp(2 log_sigma) * tr(base_cov) unchanged (see the docstring)
        self.log_sigma += 0.5 * np.log(previous_trace / float(np.trace(self.base_cov)))
        self._trace_over_d = trace_over_d
        self._shrinkage_delta = delta
        return True

    # -- cross-rank hand-over -----------------------------------------------------------
    def _effective_log_scale(self) -> float:
        """``log_sigma + 0.5 log tr(base_cov)`` = half the log of the effective trace
        ``tr(sd_or_cov)``; the base-independent quantity the ranks agree on (2026-09-21)."""
        return float(self.log_sigma + 0.5 * np.log(float(np.trace(self.base_cov))))

    def adapted_state(self) -> npt.NDArray:
        """``[effective log-scale]`` -- length 1, same on every rank (C1: the Welford statistics
        are pooled by the runner, ``PosteriorStatistics``, not through this vector).

        The entry is ``log_sigma + 0.5 log tr(base_cov)`` rather than ``log_sigma`` itself
        (2026-09-21): ``log_sigma`` is only meaningful relative to this rank's own ``base_cov``,
        which differs between ranks at the end of an adaptive stage, so averaging it would give
        the pooled proposal a rank-dependent scale once the pooled covariance is installed."""
        return np.array([self._effective_log_scale()])

    def set_pooled_state(self, states: npt.NDArray) -> None:
        """
        Combine the ``adapted_state()`` rows of all chains into this proposal. The runner has
        ALREADY replaced ``self.statistics`` by the pooled statistics of all chains (C1).

        With several rows the pooled covariance is installed from those statistics (once
        ``statistics.n >= warmup``) and the averaged effective log-scale is converted back to the
        ``log_sigma`` that reproduces it with the pooled base -- so every rank ends with the same
        ``sd_or_cov`` whatever its own ``base_cov`` was before (2026-09-21). Pooling the SAMPLES
        (rather than averaging per-rank covariances) is what Craiu et al. (2009) / Solonen et al.
        (2012) recommend and what removes the 6-17x rank disagreement the 2026-09-18 study
        measured.

        With a single row there is nothing to pool: the adapted covariance is left EXACTLY as the
        stage ended it (a covariance rebuilt at an arbitrary ``n`` would differ from the one
        installed at the last period boundary). That keeps ``run_local`` reproducing MPI chain 0
        of a one-sampler run.
        """
        states = np.atleast_2d(np.asarray(states, dtype=float))
        if states.shape[1] != 1:
            raise ValueError(f"expected adapted-state rows of length 1, got {states.shape}")
        if states.shape[0] > 1:
            if self.statistics.n >= self.warmup:
                # the install shifts log_sigma against THIS rank's previous base_cov; the
                # assignment below overrides that with the rank-independent pooled scale
                self._install_covariance_from_statistics()
            pooled_effective_log_scale = float(states[:, -1].mean())
            self.log_sigma = pooled_effective_log_scale - 0.5 * np.log(float(np.trace(self.base_cov)))
        # single row: this chain's own log_sigma and base_cov are kept exactly as they are
        self._refactor()
        if self._deferred_adaptation:
            # stage over: live = pooled recursion, gathered acceptances dropped (2026-10-23)
            self._take_deferred_mean_alpha()
            self._install_live()

    def carry_over(self) -> dict:
        """Stage fields this adapted proposal hands to the following stages."""
        return {"scale": self.sd_or_cov}  # key = RandomWalk.scale (2026-09-21)

    def adapted_summary(self) -> dict:
        """Diagnostic-only snapshot (see ``Proposal.adapted_summary``): the pooled shape
        (``base_cov``) and scale (``log_sigma``) separately, plus ``n_pooled`` (the pooled
        chain-iteration count) and the pooled ``mean`` -- everything ``carry_over``'s single
        ``scale = exp(2 log_sigma) * base_cov`` (the carried covariance) folds together."""
        return {"base_cov": self.base_cov, "log_sigma": float(self.log_sigma),
                "n_pooled": int(self.statistics.n), "mean": self.statistics.mean}


class PCN_adaptive(PCN):
    """
    ``PCN`` whose step size ``beta`` is adapted by a Robbins-Monro recursion on its logit
    (new 2026-09-20, recommendation 6 of `16` §5; prototype `RESULTS_PROTO.md` §1 "P6", §7),
    per ``adapt()`` call::

        for alpha in alphas:
            n_scale     += 1
            logit_beta  += n_scale**(-0.7) * (alpha - target_rate)
        n           += 1
        beta         = sigmoid(logit_beta)

    Adapting the logit keeps ``beta`` in ``(0, 1)`` by construction, so no clipping is needed.
    Target 0.234 (not 0.5) is what the prototype measured: it recovers 0.77-0.99 of the ESS of
    the best fixed ``beta`` on every problem and beats target 0.5 by 1.03-2.14x, while the
    optimal ``beta`` spans 0.1-0.8 across problems, i.e. a fixed default cannot serve them all.

    ``alphas`` as in ``GaussRandomWalk_adaptive`` (S6, 2026-10-10): in an MH stage the outer
    acceptance probability (bit for bit the recursion before S6), in a DAMH stage the K per-step
    acceptance probabilities of the sub-chain, which are this proposal's own; the outer DAMH
    acceptance is reported, not targeted. ``n`` (outer iterations) keys the ``adaptation_stats``
    rows, whose ``mean_acceptance_probability`` is the mean of the period's ``alphas``.

    Deferred adaptation (2026-10-23, paper §6.5): ``beta`` changes only at
    ``apply_pending_adaptation``, which makes ONE step ``logit_beta += j**(-0.7) * (mean alpha -
    target_rate)``, ``j`` counting installations.
    """

    adaptation_stats_header = ["n", "mean_acceptance_probability", "beta"]

    #: deferred adaptation (2026-10-23, paper §6.5): ``True`` = ``adapt()`` only gathers the
    #: acceptance probabilities; ``apply_pending_adaptation`` makes ONE Robbins-Monro step
    #: ``logit_beta += j**(-0.7) * (mean alpha - target_rate)`` (``j = _deferred_index`` counts
    #: installations) and installs the live ``beta``
    _deferred_adaptation: bool = False

    def __init__(self, no_parameters: int, beta: float, prior_mean: npt.NDArray,
                 prior_sd_or_cov: npt.ArrayLike, seed: int = 0,
                 target_rate: float = 0.234, period: int = 10,
                 reference_cov: npt.ArrayLike | None = None) -> None:
        if not 0.0 < beta < 1.0:
            raise ValueError(f"adaptive pCN needs an initial beta strictly inside (0, 1), got {beta}")
        super().__init__(no_parameters=no_parameters, beta=beta, prior_mean=prior_mean,
                         prior_sd_or_cov=prior_sd_or_cov, seed=seed, reference_cov=reference_cov)
        self.target_rate = float(target_rate)
        self.period = int(period)
        self.n = 0  # adapt() calls = outer iterations (adaptation_stats period)
        self.n_scale = 0  # Robbins-Monro steps of logit_beta (= n in MH, sub-chain steps in DAMH)
        self.logit_beta = float(np.log(beta / (1.0 - beta)))
        self._period_alpha_sum = 0.0
        self._period_alpha_count = 0
        self.adaptation_stats_rows: list[tuple] = []

    def adapt(self, proposed_sample: npt.NDArray, log_acceptance_probability: float,
              current_sample: npt.NDArray,
              subchain_log_acceptance_probabilities: list[float] | None = None) -> None:
        if self._deferred_adaptation:
            # deferred (2026-10-23): gather only; the logit steps once per installation
            for alpha in _own_acceptance_probabilities(log_acceptance_probability,
                                                       subchain_log_acceptance_probabilities):
                self._gather_deferred_alpha(alpha)
                self._period_alpha_sum += alpha
                self._period_alpha_count += 1
        else:
            for alpha in _own_acceptance_probabilities(log_acceptance_probability,
                                                       subchain_log_acceptance_probabilities):
                self.n_scale += 1
                self.logit_beta += self.n_scale ** (-0.7) * (alpha - self.target_rate)
                self._period_alpha_sum += alpha
                self._period_alpha_count += 1
        self.n += 1
        if self._deferred_adaptation:
            recursion_beta = self._beta_from_logit()  # recorded, not installed (2026-10-23)
        else:
            self._set_beta_from_logit()
            recursion_beta = self.beta
        if self.n % self.period == 0:
            self.adaptation_stats_rows.append((
                self.n, self._period_alpha_sum / max(self._period_alpha_count, 1), recursion_beta))
            self._period_alpha_sum = 0.0
            self._period_alpha_count = 0

    def _beta_from_logit(self) -> float:
        # numerically stable sigmoid: never 0 or 1 for a finite logit
        if self.logit_beta >= 0.0:
            return 1.0 / (1.0 + float(np.exp(-self.logit_beta)))
        exponential = float(np.exp(self.logit_beta))
        return exponential / (1.0 + exponential)

    def _set_beta_from_logit(self) -> None:
        self.beta = self._beta_from_logit()

    # -- deferred adaptation (2026-10-23, paper §6.5) -----------------------------------
    def set_deferred_adaptation(self, deferred: bool) -> None:
        """See ``Proposal.set_deferred_adaptation``. The live parameter is ``beta``; the
        recursion is ``logit_beta`` (``adapted_state``, ``set_pooled_state``, ``carry_over`` and
        ``adapted_summary`` follow the recursion)."""
        if deferred and not self._deferred_adaptation:
            self._take_deferred_mean_alpha()  # start with an empty accumulator
        if not deferred and self._deferred_adaptation:
            self.apply_pending_adaptation()
        self._deferred_adaptation = bool(deferred)

    def apply_pending_adaptation(self) -> bool:
        """One Robbins-Monro step of ``logit_beta`` on the mean acceptance probability gathered
        since the last installation (if any), then ``beta = sigmoid(logit_beta)`` (deferred mode
        only, 2026-10-23, paper §6.5); ``True`` iff ``beta`` changed."""
        if not self._deferred_adaptation:
            return False
        mean_alpha = self._take_deferred_mean_alpha()
        if mean_alpha is None:
            return False
        self._deferred_index += 1
        self.logit_beta += self._deferred_index ** (-0.7) * (mean_alpha - self.target_rate)
        previous = self.beta
        self._set_beta_from_logit()
        return bool(self.beta != previous)

    def adapted_state(self) -> npt.NDArray:
        return np.array([float(self.n), float(self.logit_beta)])

    def set_pooled_state(self, states: npt.NDArray) -> None:
        """Average the logit over the chains (``n`` stays this chain's own count)."""
        states = np.atleast_2d(np.asarray(states, dtype=float))
        if states.shape[1] != 2:
            raise ValueError(f"expected adapted-state rows of length 2, got {states.shape}")
        self.logit_beta = float(states[:, 1].mean())
        self._set_beta_from_logit()
        self._take_deferred_mean_alpha()  # stage over: gathered acceptances dropped (2026-10-23)

    def carry_over(self) -> dict:
        if self._deferred_adaptation:
            beta = self._beta_from_logit()  # the recursion's value (2026-10-23)
        else:
            beta = self.beta
        if self.generalized:
            # 2026-11-24: a generalized pCN's beta means something else than a plain one's: own key,
            # with the fingerprint of its reference_cov (handed on only to a stage with the same matrix)
            return {"beta_generalized": beta, "beta_generalized_reference": self.reference_cov_fingerprint}
        return {"beta": beta}  # key = PCN.beta (2026-09-21)

    def adapted_summary(self) -> dict:
        """Diagnostic-only snapshot (see ``Proposal.adapted_summary``)."""
        if self._deferred_adaptation:
            beta = float(self._beta_from_logit())
        else:
            beta = float(self.beta)
        return {"beta_generalized": beta} if self.generalized else {"beta": beta}


#: upper bound on ``num_steps`` derived from ``Hamiltonian(integration_time=T)``: a dual averaging
#: that transiently drives the step very small would otherwise make one proposal cost
#: ``T / step_size`` gradient evaluations without bound (C1 safety cap, 2026-10-11)
INTEGRATION_TIME_MAX_STEPS = 1000


def num_steps_for_integration_time(integration_time: float, step_size: float,
                                   max_num_steps: int | None = INTEGRATION_TIME_MAX_STEPS) -> int:
    """``num_steps = max(1, round(T / step_size))``, capped at ``max_num_steps`` (default
    ``INTEGRATION_TIME_MAX_STEPS``; ``None``: no cap). ``1`` for a non-finite ratio (with a cap, an
    infinite ratio gives the cap; without one it is an error)."""
    ratio = float(integration_time) / float(step_size)
    if not np.isfinite(ratio):
        if ratio != np.inf:
            return 1
        if max_num_steps is None:
            raise ValueError(f"integration_time={integration_time} / step_size={step_size} is infinite and "
                             "max_num_steps=None sets no cap")
        return int(max_num_steps)
    steps = max(1, round(ratio))
    return int(steps if max_num_steps is None else min(max_num_steps, steps))


class Hamiltonian(Proposal):
    """
    Standard Hamiltonian (leapfrog) proposal with mass matrix ``sd_or_cov``.
    ``needs_gradients=True``: requires ``set_gradient_functions`` to be called before
    ``propose_sample`` (``build_proposal``/the algorithm classes wire this to the
    surrogate's ``vjp``/``jacobian``, never the exact model -- see
    ``docs/stages.md``), and requires ``Configuration.use_surrogate_gradients=True``
    in effect (``build_proposal`` asserts this).
    """

    def __init__(self, no_parameters, step_size=0.1, num_steps=10, sd_or_cov=1.0, seed=0,
                 integration_time=None, integration_time_jitter=0.0,
                 max_num_steps=INTEGRATION_TIME_MAX_STEPS, tempered_fraction=0.0, tempered_beta=1.0, likelihood_weight=1.0) -> None:
        """
        Hamiltonian proposal with leapfrog integrator for Hamiltonian dynamics.

        Parameters:
            no_parameters: number of parameters
            log_likelihood_gradient: callable — gradient of log-likelihood
            log_prior_gradient: callable — gradient of log-prior
            sd_or_cov: the MASS matrix ``M``: a scalar or a vector (``M = diag(value^2)``) or a
                full symmetric positive-definite matrix (``M`` itself); momenta ``p ~ N(0, M)``,
                kinetic energy ``0.5 p^T M^-1 p``
            step_size: float — leapfrog step size
            num_steps: int — number of leapfrog steps (``None`` with ``integration_time``)
            seed: random seed for reproducibility
            integration_time: trajectory length ``T`` in time (C1, 2026-10-11), alternative to
                ``num_steps``: ``num_steps = max(1, round(T / step_size))`` (at most
                ``max_num_steps``), recomputed by every ``set_step_size``, so the
                trajectory length stays ``T`` while a dual averaging adapts the step.
            integration_time_jitter: ``j`` in ``[0, 1)`` (C1b, 2026-10-11), only with
                ``integration_time``: every trajectory draws ``u ~ Uniform(1 - j, 1 + j)`` from this
                proposal's own generator (before its momentum) and integrates for
                ``num_steps = max(1, round(T u / step_size))`` steps (same cap). ``j = 0``
                (default) draws nothing: bit-identical to a proposal without the option. Valid:
                the trajectory length is drawn independently of the state, so each fixed-length
                trajectory is a reversible (volume-preserving, momentum-flip) proposal and the
                mixture over lengths is reversible as well. Breaks the near-periodicity of a
                fixed ``T`` that makes HMC antithetic for some functionals (Neal 2011 §5.4.5).
            max_num_steps: cap on the ``num_steps`` derived from ``integration_time`` (also for
                the jittered length): a positive int, default ``INTEGRATION_TIME_MAX_STEPS`` (1000),
                or ``None`` for no cap. Only used with ``integration_time``; an explicit
                ``num_steps`` is never capped. The first trajectory the cap shortens gives a
                ``RuntimeWarning`` (once per proposal).
            tempered_fraction, tempered_beta: tempered trajectory (C3, 2026-10-12, note 30): per
                trajectory of ``L`` steps, ``n_t = min(floor(f L), L // 2)`` and ``sqrt_alpha =
                beta^(-1/(2 n_t))`` (``_tempering``); the momentum is multiplied by ``sqrt_alpha``
                before each of the first ``n_t`` position updates and divided by it after each of
                the last ``n_t``. Volume-preserving and reversible, so the acceptance is unchanged.
                ``f = 0`` (default): no new statement runs, bit-identical to before. ``f > 0`` with
                ``n_t = 0`` (``L < 2``): untempered, counted in ``self.tempered_skipped``.
            likelihood_weight: ``tau`` in ``[0, 1]`` (flattened likelihood, note 32 §1): every
                momentum kick uses ``tau * grad log L`` (``_likelihood_force``); a kick by any
                position-dependent force keeps the map volume-preserving and reversible, so the
                exact-energy acceptance is unchanged. ``1.0`` (default): the gradient array itself
                is used, no multiplication, bit-identical to before.
        """
        fraction, beta = float(tempered_fraction), float(tempered_beta)
        if not 0.0 <= fraction <= 0.5:
            raise ValueError(f"tempered_fraction must be in [0, 0.5], got {tempered_fraction}")
        if not 0.0 < beta <= 1.0:
            raise ValueError(f"tempered_beta must be in (0, 1], got {tempered_beta}")
        weight = float(likelihood_weight)
        if not 0.0 <= weight <= 1.0:
            raise ValueError(f"likelihood_weight must be in [0, 1], got {likelihood_weight}")
        self.tempered_fraction = fraction
        self.tempered_beta = beta
        self.likelihood_weight = weight
        self.tempered_skipped = 0  # trajectories of a tempered proposal too short to temper (n_t = 0)
        super().__init__()
        self.no_parameters = no_parameters
        self.step_size = step_size
        if max_num_steps is not None and (isinstance(max_num_steps, bool) or not isinstance(max_num_steps, (int, np.integer))
                                          or max_num_steps < 1):
            raise ValueError(f"max_num_steps must be a positive integer or None, got {max_num_steps!r}")
        self.max_num_steps = None if max_num_steps is None else int(max_num_steps)
        self._cap_warned = False
        if integration_time is not None:
            if num_steps is not None:
                raise ValueError("give either num_steps or integration_time, not both")
            if not float(integration_time) > 0.0:
                raise ValueError(f"integration_time must be positive, got {integration_time}")
            self.integration_time = float(integration_time)
            self.num_steps = self._steps_for_time(self.integration_time, float(step_size))
        else:
            self.integration_time = None
            self.num_steps = 10 if num_steps is None else num_steps
        jitter = float(integration_time_jitter)
        if not 0.0 <= jitter < 1.0:
            raise ValueError(f"integration_time_jitter must be in [0, 1), got {integration_time_jitter}")
        if jitter > 0.0 and self.integration_time is None:
            raise ValueError("integration_time_jitter > 0 needs integration_time (it jitters the trajectory "
                             "length in time)")
        self.integration_time_jitter = jitter
        self._generator = np.random.RandomState(seed=seed)
        self._multivariate_draw = _MultivariateNormalDraw()
        self.set_covariance(sd_or_cov=sd_or_cov)
        self.p_current_start: npt.NDArray # current momentum, will be set in propose_sample
        self.p_proposed_end: npt.NDArray # proposed momentum, will be set in propose_sample
        self.M: npt.NDArray  # mass matrix, will be set in set_covariance
        self.M_inv: npt.NDArray  # inverse mass matrix, will be set in set_covariance
        self.needs_gradients = True

    def set_covariance(self, sd_or_cov: npt.ArrayLike) -> None:
        # sd_or_cov is scalar/vector/covariance matrix:
        if np.isscalar(sd_or_cov):
            self.sd_or_cov = np.full((self.no_parameters,), sd_or_cov)
        else:
            self.sd_or_cov = np.array(sd_or_cov)
        if self.sd_or_cov.ndim == 1:  # proposal - normal uncorrelated
            self.generate_normal_sample = self._generate_normal_sample_uncorrelated
            variances = self.sd_or_cov**2
            self.M = np.diag(variances)
            self.M_inv = np.diag(1/variances)
            self._mass_is_diagonal = True
            self._mass_sd = self.sd_or_cov.copy()
        else:  # proposal - normal correlated
            self.generate_normal_sample = self._generate_normal_sample_multivariate
            self.M = self.sd_or_cov
            self.M_inv = np.linalg.inv(self.sd_or_cov)
            self._mass_is_diagonal = False
            eigenvalues, eigenvectors = np.linalg.eigh(self.M)
            if np.any(eigenvalues <= 0.0):
                raise ValueError("Hamiltonian mass matrix must be positive definite")
            self._mass_eigenvalues = eigenvalues
            self._mass_eigenvectors = eigenvectors

    def _steps_for_time(self, integration_time: float, step_size: float) -> int:
        """``num_steps_for_integration_time`` with this proposal's cap; warns once when the cap shortens."""
        steps = num_steps_for_integration_time(integration_time, step_size, self.max_num_steps)
        ratio = float(integration_time) / float(step_size)
        uncapped = round(ratio) if np.isfinite(ratio) else steps
        if steps < uncapped and not self._cap_warned:
            self._cap_warned = True
            warnings.warn(f"Hamiltonian: the trajectory of integration_time={integration_time:g} with step size "
                          f"{step_size:g} was shortened from {uncapped} to max_num_steps={steps} leapfrog steps; "
                          "raise the cap with Hamiltonian(max_num_steps=...) or remove it with max_num_steps=None.",
                          RuntimeWarning, stacklevel=2)
        return steps

    def set_step_size(self, step_size: float) -> None:
        """Install a new leapfrog step size; with ``integration_time`` set, ``num_steps`` follows
        as ``max(1, round(T / step_size))`` (C1). Nothing else derived from the step is cached."""
        self.step_size = float(step_size)
        if self.integration_time is not None:
            self.num_steps = self._steps_for_time(self.integration_time, self.step_size)

    def mass_matrix(self) -> npt.NDArray:
        """The mass ``M`` as a full ``(d, d)`` matrix (the resolved mass the carry-over compares)."""
        return as_covariance_matrix(self.sd_or_cov, self.no_parameters)

    def _generate_normal_sample_uncorrelated(self, mean: npt.NDArray) -> npt.NDArray:
        return self._generator.normal(mean, self.sd_or_cov)

    def _generate_normal_sample_multivariate(self, mean: npt.NDArray) -> npt.NDArray:
        return self._multivariate_draw(self._generator, mean, self.sd_or_cov)

    def propose_sample(self, current_sample: npt.NDArray) -> npt.NDArray:
        if self.integration_time_jitter > 0.0:
            # C1b: a jittered trajectory length, drawn (before the momentum) only when j > 0;
            # self.num_steps keeps the nominal T / step_size, the trajectory uses its own count
            u = self._generator.uniform(1.0 - self.integration_time_jitter, 1.0 + self.integration_time_jitter)
            nominal_num_steps = self.num_steps
            self.num_steps = self._steps_for_time(self.integration_time * u, self.step_size)
            self.last_num_steps = self.num_steps
            try:
                self.p_current_start = self.generate_normal_sample(np.zeros((self.no_parameters,)))
                q, p_end = self._leapfrog(current_sample, self.p_current_start)
            finally:
                self.num_steps = nominal_num_steps
            self.p_proposed_end = p_end
            return q
        self.p_current_start = self.generate_normal_sample(np.zeros((self.no_parameters,)))
        q, p_end = self._leapfrog(current_sample, self.p_current_start)
        self.p_proposed_end = p_end
        return q

    def get_log_acceptance_probability(self, log_likelihood_proposed, log_likelihood_current,
                                       log_prior_proposed, log_prior_current) -> tuple[float, float]:
        # Total Hamiltonian H(q, p) = U(q) + 0.5 * p^T M^{-1} p
        #    return U(q) + 0.5 * p @ M_inv @ p
        likelihood_part = log_likelihood_proposed - log_likelihood_current
        prior_part = log_prior_proposed - log_prior_current
        p_part = 0.5 * (self.p_current_start @ self.M_inv @ self.p_current_start - self.p_proposed_end @ self.M_inv @ self.p_proposed_end)
        # p_part included into the prior part output
        return likelihood_part, prior_part + p_part

    @property
    def tempering_on(self) -> bool:
        """True iff this proposal tempers its trajectories (``tempered_fraction > 0``, C3)."""
        return self.tempered_fraction > 0.0

    def _tempering(self, num_steps: int) -> tuple[int, float]:
        """``(n_t, sqrt_alpha)`` of one trajectory of ``num_steps`` steps (C3, note 30 §3):
        ``n_t = min(floor(f L), L // 2)``, ``sqrt_alpha = beta^(-1/(2 n_t))`` (so the reached
        kinetic temperature ``alpha^n_t = 1/beta`` does not depend on ``L``). ``(0, 1.0)`` when
        off or when ``n_t = 0``; the latter, with tempering on, increments ``tempered_skipped``."""
        if self.tempered_fraction == 0.0:
            return 0, 1.0
        num_steps = int(num_steps)
        n_t = min(int(np.floor(self.tempered_fraction * num_steps)), num_steps // 2)
        if n_t == 0:
            self.tempered_skipped += 1
            return 0, 1.0
        return n_t, float(self.tempered_beta ** (-0.5 / n_t))

    @property
    def flattening_on(self) -> bool:
        """True iff the kicks use a flattened likelihood (``likelihood_weight < 1``, note 32)."""
        return self.likelihood_weight < 1.0

    def _likelihood_force(self, q: npt.NDArray) -> npt.NDArray:
        """Likelihood part of the kick at ``q``: ``grad log L(q)`` itself when ``likelihood_weight
        == 1`` (no multiplication, bit-identical), else ``likelihood_weight * grad log L(q)``."""
        if self.likelihood_weight == 1.0:
            return self.log_likelihood_gradient(q)
        return self.likelihood_weight * self.log_likelihood_gradient(q)

    def _leapfrog(self, q0: npt.NDArray, p0_start: npt.NDArray) -> tuple[npt.NDArray, npt.NDArray]:
        """
        Leapfrog integrator for Hamiltonian dynamics.
        
        Parameters:
            q0: ndarray, shape (no_parameters,) — initial position
            p0_start: ndarray, shape (no_parameters,) — initial momentum
        
        Returns:
            q: ndarray — final position
            p_end: ndarray — final momentum (after momentum flip)

        Divergent trajectories (2026-09-20): as soon as ``q`` or ``p`` stops being finite the
        integration is abandoned and the non-finite ``q`` is returned, so the remaining
        surrogate-gradient evaluations are saved and the algorithm rejects the proposal without
        calling the full model (``AlgorithmBase._reject_nonfinite_proposal``). The checks read
        the state but never modify it, so a finite trajectory is bit-identical to the version
        without them.
        """
        n_t, sqrt_alpha = self._tempering(self.num_steps)  # C3: (0, 1.0) = untempered, nothing below runs
        q = q0.copy()
        p = p0_start.copy()
        p = p - 0.5 * self.step_size * (self._likelihood_force(q) + self.log_prior_gradient(q))  # half step for momentum
        if not _is_finite(p):
            return q, -p
        for i in range(self.num_steps):
            if i < n_t:
                p = p * sqrt_alpha  # C3 heating, before the position update
            q = q + self.step_size * self.M_inv @ p  # full step for position
            if i >= self.num_steps - n_t:
                p = p / sqrt_alpha  # C3 cooling, after the position update
            if not _is_finite(q):
                return q, -p
            if i < self.num_steps - 1:
                p = p - self.step_size * (self._likelihood_force(q) + self.log_prior_gradient(q))  # full step for momentum (except at the end)
                if not _is_finite(p):
                    return q, -p
        p = p - 0.5 * self.step_size * (self._likelihood_force(q) + self.log_prior_gradient(q))  # final half step for momentum
        p_end = -p  # negate momentum (for reversibility — does not affect acceptance)
        return q, p_end


class HamiltonianInfinite(Hamiltonian):
    """
    Hamiltonian proposal whose free flow is the exact solution of the harmonic oscillator
    H(q, p) = 0.5 q^T q + 0.5 p^T M^{-1} p (a rotation in phase space, ``M = diag(sd^2)``
    or the full matrix passed as ``sd_or_cov``), so that only the likelihood gradient is
    integrated numerically (the "dimension_robust" splitting integrator).

    ``sd_or_cov`` is permanently the MASS matrix, not the prior covariance (decision 8,
    `library_notes/09_improvement_plan.md` §3 — kept, not reinterpreted: the rotation's
    angle depends only on the product mass*prior_covariance, so it cannot be told apart
    from a prior-covariance parametrisation without also changing the mixing amplitudes,
    which the harmonic-oscillator flow fixes). The rotation preserves
    ``0.5*q@q + 0.5*p@M_inv@p`` EXACTLY for any positive-definite mass ``M`` (verified
    2026-09-18, not only for ``sd_or_cov == 1`` as an earlier version of this docstring
    and its test claimed) -- but it is prior-preserving (i.e. it makes the proposal
    exactly reversible w.r.t. an N(0,I) target with no extra prior-ratio correction) only
    when the INTERNAL prior actually is N(0, I). That holds for every prior class this
    library ships with an internal-space design (`PriorIndependentComponents`); a
    hand-built `Normal` prior with `sd != 1` / `cov != I` would still be a VALID
    Metropolis-Hastings proposal (the map stays volume-preserving and reversible --
    composition of symplectic maps and a momentum flip -- and the real prior ratio still
    enters through `get_log_acceptance_probability`), just an inefficient one for that
    prior. `sd_or_cov=1` (the default) is the canonical dimension-robust choice for the
    N(0,I) internal prior (mass = inverse prior covariance, i.e. mass = I here).
    """

    def _apply_prior_kinetic_flow(self, q: npt.NDArray, p: npt.NDArray) -> tuple[npt.NDArray, npt.NDArray]:
        if self._mass_is_diagonal:
            frequencies = 1.0 / self._mass_sd
            angles = self.step_size * frequencies
            cos_angles = np.cos(angles)
            sin_angles = np.sin(angles)
            q_new = cos_angles * q + (sin_angles / self._mass_sd) * p
            p_new = cos_angles * p - (self._mass_sd * sin_angles) * q
            return q_new, p_new

        sqrt_eigenvalues = np.sqrt(self._mass_eigenvalues)
        angles = self.step_size / sqrt_eigenvalues
        cos_angles = np.cos(angles)
        sin_angles = np.sin(angles)
        q_eigen = self._mass_eigenvectors.T @ q
        p_eigen = self._mass_eigenvectors.T @ p
        q_eigen_new = cos_angles * q_eigen + (sin_angles / sqrt_eigenvalues) * p_eigen
        p_eigen_new = cos_angles * p_eigen - (sqrt_eigenvalues * sin_angles) * q_eigen
        q_new = self._mass_eigenvectors @ q_eigen_new
        p_new = self._mass_eigenvectors @ p_eigen_new
        return q_new, p_new

    def _leapfrog(self, q0: npt.NDArray, p0_start: npt.NDArray) -> tuple[npt.NDArray, npt.NDArray]:
        """
        Gaussian prior preserving integrator for Hamiltonian dynamics.
        
        Parameters:
            q0: ndarray, shape (no_parameters,) — initial position
            p0_start: ndarray, shape (no_parameters,) — initial velocity
        
        Returns:
            q: ndarray — final position
            p_end: ndarray — final velocity (after velocity flip)

        Divergent trajectories are abandoned as in ``Hamiltonian._leapfrog`` (2026-09-20); the
        checks do not touch the state, so a finite trajectory is bit-identical to the version
        without them.
        """
        n_t, sqrt_alpha = self._tempering(self.num_steps)  # C3: (0, 1.0) = untempered, nothing below runs
        q = q0.copy()
        p = p0_start.copy()
        p = p - 0.5 * self.step_size * self._likelihood_force(q)  # half step for momentum
        if not _is_finite(p):
            return q, -p
        for i in range(self.num_steps):
            if i < n_t:
                p = p * sqrt_alpha  # C3 heating, before the flow
            q, p = self._apply_prior_kinetic_flow(q, p)
            if i >= self.num_steps - n_t:
                p = p / sqrt_alpha  # C3 cooling, after the flow
            if not (_is_finite(q) and _is_finite(p)):
                return q, -p
            if i < self.num_steps - 1:
                p = p - self.step_size * self._likelihood_force(q)  # full step for momentum (except at the end)
                if not _is_finite(p):
                    return q, -p
        p = p - 0.5 * self.step_size * self._likelihood_force(q)  # final half step for momentum
        p_end = -p  # negate momentum (for reversibility — does not affect acceptance)
        return q, p_end


#: safety bound on ``|log eps - mu|`` in the dual-averaging recursion. ``H_bar`` is bounded by 1
#: in absolute value, so ``log eps`` can transiently reach ``mu +- 20*sqrt(m)`` before the
#: feedback catches up; clipping keeps ``exp`` from overflowing to ``inf`` (which would poison
#: the leapfrog with NaNs) without touching any converged run -- ``exp(50) ~ 5e21``.
_DUAL_AVERAGING_LOG_STEP_CLIP = 50.0


class _DualAveragingStepSize:
    """
    Dual-averaging adaptation of the leapfrog ``step_size`` (Hoffman & Gelman 2014, *The
    No-U-Turn Sampler*, JMLR 15, Algorithm 5 / §3.2.1), mixed into the Hamiltonian proposals
    (new 2026-09-20, recommendation 4 of `16` §5; prototype `RESULTS_PROTO.md` §5).

    Per update::

        alpha        = min(1, exp(la))
        m           += 1
        H_bar        = (1 - 1/(m+t0)) * H_bar + (delta - alpha)/(m+t0)
        log_eps      = mu - sqrt(m)/gamma * H_bar          # the step size actually used next
        eta          = m**(-kappa)
        log_eps_bar  = eta*log_eps + (1-eta)*log_eps_bar   # the averaged, frozen step size

    with ``mu = log(10*step_size_0)``, ``gamma = 0.05``, ``t0 = 10``, ``kappa = 0.75`` and
    ``delta = target_rate`` defaulting to **0.8** (not Beskos et al.'s 0.65: at 0.65 the
    prototype overshot by ~2x into the ``eps*L ~ 2*pi`` resonance when the mass was
    well-conditioned, `RESULTS_PROTO.md` §5.2).

    The first few updates deliberately push the step size UP (``mu = log(10*step_size_0)``), which
    can send an early leapfrog trajectory off to non-finite positions; that is harmless, because a
    divergent trajectory is abandoned by the integrator, rejected without any model evaluation and
    without being sent to the surrogate collector (``AlgorithmBase._reject_nonfinite_proposal``),
    and scores ``alpha = 0`` here -- exactly the "divergent transition" signal the recursion needs.

    In a DAMH stage one update is done per **sub-chain** step, on the sub-chain's own acceptance
    probability against the surrogate posterior: the leapfrog integrates the SURROGATE gradient
    field, so that is the Hamiltonian whose energy error the step size controls, and the outer
    DAMH acceptance is flat over a 20x step range and therefore uninformative (`16` §5 item 4,
    `15` §2.7). In an MH stage the single outer acceptance probability is used.

    The mass (``sd_or_cov``) is NOT adapted (C1: it is fixed within a stage; ``mass="covariance"``
    resolves it at stage start from the chain's posterior statistics). ``num_steps`` is fixed,
    unless the proposal was built with ``integration_time=T``: then ``set_step_size`` sets
    ``num_steps = max(1, round(T / step_size))`` with every new step, and the adaptation trace
    gains a ``num_steps`` column (appended, only for such a proposal). Nothing else derived from
    the step is cached: ``Hamiltonian._leapfrog`` reads ``self.step_size`` per step and
    ``HamiltonianInfinite._apply_prior_kinetic_flow`` recomputes its rotation angles
    (``step_size / sqrt(mass eigenvalue)``) on every call, so the integrator can never run with
    a stale angle. ``set_step_size`` is the single place that changes it.

    Carried across stages (C1, 2026-10-11): ``carry_over()`` hands on, besides the frozen
    ``step_size = exp(log_eps_bar)``, the recursion state ``dual_averaging = [m, H_bar,
    log_eps_bar, mu]`` (each averaged over the ranks) and the stage's mass matrix
    ``hamiltonian_mass``. A following adaptive Hamiltonian stage with ``step_size=None`` whose
    resolved mass is close to the carried one (C1b, 2026-10-11: relative spectral-norm change
    ``r <= DA_CONTINUE_MASS_TOLERANCE``) CONTINUES the recursion (:meth:`continue_recursion`: no
    restart at ``mu = log(10 eps0)``); after a larger change it starts a fresh recursion
    (:meth:`restart_recursion`) from the carried step size rescaled to the new mass, with the small
    restart offset ``DA_RESTART_FACTOR`` (``proposal_builder``).

    Deferred adaptation (2026-10-23, paper §6.5): ``adapt()`` only gathers the acceptance
    probabilities and ``apply_pending_adaptation`` makes ONE update on their mean, so ``m`` (and
    the gain ``m**(-kappa)``, the ``sqrt(m)`` factor) counts installations.
    """

    adaptation_stats_header = ["m", "mean_acceptance_probability", "log_step_size",
                              "log_step_size_bar"]

    #: deferred adaptation (2026-10-23, paper §6.5): ``True`` = ``adapt()`` only gathers the
    #: acceptance probabilities; ``apply_pending_adaptation`` makes ONE ``_dual_averaging_update``
    #: on their mean (so ``m`` counts installations) and thereby installs the live ``step_size``
    #: (and ``num_steps`` derived from it with ``integration_time``)
    _deferred_adaptation: bool = False

    def __init__(self, *args, target_rate: float = 0.8, gamma: float = 0.05, t0: float = 10.0,
                 kappa: float = 0.75, period: int = 10, **kwargs) -> None:
        super().__init__(*args, **kwargs)  # type: ignore[call-arg]
        step_size_0 = float(self.step_size)  # type: ignore[attr-defined]
        if not step_size_0 > 0.0:
            raise ValueError(f"dual averaging needs a positive initial step_size, got {step_size_0}")
        self.target_rate = float(target_rate)
        self.gamma = float(gamma)
        self.t0 = float(t0)
        self.kappa = float(kappa)
        self.period = int(period)
        self.mu = float(np.log(10.0 * step_size_0))
        self.H_bar = 0.0
        self.log_eps_bar = float(np.log(step_size_0))
        self.m = 0
        self._period_alpha_sum = 0.0
        self._period_alpha_count = 0
        self.adaptation_stats_rows: list[tuple] = []
        self._pooled_recursion: list[float] | None = None
        if getattr(self, "integration_time", None) is not None:
            # appended column, only for an integration-time proposal (existing traces unchanged)
            self.adaptation_stats_header = list(type(self).adaptation_stats_header) + ["num_steps"]

    def continue_recursion(self, state) -> None:
        """Resume the recursion from a carried ``[m, H_bar, log_eps_bar, mu]`` (C1); the live
        step size stays the one the proposal was built with (the carried ``exp(log_eps_bar)``)."""
        m, H_bar, log_eps_bar, mu = (float(value) for value in np.asarray(state, dtype=float).ravel())
        self.m = int(round(m))
        self.H_bar = H_bar
        self.log_eps_bar = log_eps_bar
        self.mu = mu

    def restart_recursion(self, step_size: float, restart_factor: float) -> None:
        """Start a FRESH recursion from ``step_size`` with the restart offset ``mu =
        log(restart_factor * step_size)`` (C1b: after a large mass change the builder passes the
        carried step rescaled to the new mass and ``DA_RESTART_FACTOR = 2`` instead of the
        default 10); ``m = 0``, ``H_bar = 0``, ``log_eps_bar = log(step_size)``."""
        step_size = float(step_size)
        if not (np.isfinite(step_size) and step_size > 0.0):
            raise ValueError(f"restart_recursion needs a positive finite step size, got {step_size}")
        self.m = 0
        self.H_bar = 0.0
        self.mu = float(np.log(float(restart_factor) * step_size))
        self.log_eps_bar = float(np.log(step_size))
        self.set_step_size(step_size)  # type: ignore[attr-defined]

    def adapt(self, proposed_sample: npt.NDArray, log_acceptance_probability: float,
              current_sample: npt.NDArray,
              subchain_log_acceptance_probabilities: list[float] | None = None) -> None:
        if subchain_log_acceptance_probabilities is None:
            log_probabilities = [log_acceptance_probability]
        else:
            log_probabilities = list(subchain_log_acceptance_probabilities)
        if self._deferred_adaptation:
            # deferred (2026-10-23): gather only; one update per installation
            for log_probability in log_probabilities:
                self._gather_deferred_alpha(acceptance_probability(log_probability))
            return
        for log_probability in log_probabilities:
            self._dual_averaging_update(acceptance_probability(log_probability))

    def _dual_averaging_update(self, alpha: float) -> None:
        self.m += 1
        m = self.m
        self.H_bar = (1.0 - 1.0 / (m + self.t0)) * self.H_bar + (self.target_rate - alpha) / (m + self.t0)
        log_eps = self.mu - np.sqrt(m) / self.gamma * self.H_bar
        log_eps = float(np.clip(log_eps, self.mu - _DUAL_AVERAGING_LOG_STEP_CLIP,
                                self.mu + _DUAL_AVERAGING_LOG_STEP_CLIP))
        eta = m ** (-self.kappa)
        self.log_eps_bar = eta * log_eps + (1.0 - eta) * self.log_eps_bar
        self.set_step_size(np.exp(log_eps))

        self._period_alpha_sum += alpha
        self._period_alpha_count += 1
        if m % self.period == 0:
            row = (m, self._period_alpha_sum / max(self._period_alpha_count, 1), log_eps, self.log_eps_bar)
            if getattr(self, "integration_time", None) is not None:
                row = row + (self.num_steps,)  # type: ignore[attr-defined]
            self.adaptation_stats_rows.append(row)
            self._period_alpha_sum = 0.0
            self._period_alpha_count = 0

    # -- cross-rank hand-over -----------------------------------------------------------
    def adapted_state(self) -> npt.NDArray:
        return np.array([float(self.m), float(self.H_bar), float(self.log_eps_bar), float(self.mu)])

    def set_pooled_state(self, states: npt.NDArray) -> None:
        """Average ``log_eps_bar`` over the chains and freeze the live step size at it.

        ``m``/``H_bar``/``mu`` stay this chain's own (the stage is over); their averages over the
        chains, with the averaged ``log_eps_bar``, are what ``carry_over()["dual_averaging"]``
        hands to a following stage that continues the recursion (C1).
        """
        states = np.atleast_2d(np.asarray(states, dtype=float))
        if states.shape[1] != 4:
            raise ValueError(f"expected adapted-state rows of length 4, got {states.shape}")
        self.log_eps_bar = float(states[:, 2].mean())
        self._pooled_recursion = [float(value) for value in states.mean(axis=0)]
        self._pooled_recursion[2] = self.log_eps_bar
        self.set_step_size(np.exp(self.log_eps_bar))
        self._take_deferred_mean_alpha()  # stage over: gathered acceptances dropped (2026-10-23)

    # -- deferred adaptation (2026-10-23, paper §6.5) -----------------------------------
    def set_deferred_adaptation(self, deferred: bool) -> None:
        """See ``Proposal.set_deferred_adaptation``. The live parameters are ``step_size`` and,
        with ``integration_time``, ``num_steps``; the recursion (``m``, ``H_bar``,
        ``log_eps_bar``, ``mu``) advances once per installation, ``m`` counting installations
        (and keying the ``adaptation_stats`` rows, each the mean of ``period`` installations'
        mean acceptance probabilities); ``adapted_state``, ``set_pooled_state``, ``carry_over``
        and ``adapted_summary`` use it unchanged."""
        if deferred and not self._deferred_adaptation:
            self._take_deferred_mean_alpha()  # start with an empty accumulator
        if not deferred and self._deferred_adaptation:
            self.apply_pending_adaptation()
        self._deferred_adaptation = bool(deferred)

    def apply_pending_adaptation(self) -> bool:
        """ONE ``_dual_averaging_update`` on the mean acceptance probability gathered since the
        last installation, which sets the live step (deferred mode only, 2026-10-23, paper §6.5);
        ``False`` without any gathered acceptance, else ``True`` iff the step size or
        ``num_steps`` changed."""
        if not self._deferred_adaptation:
            return False
        mean_alpha = self._take_deferred_mean_alpha()
        if mean_alpha is None:
            return False
        previous = (self.step_size, self.num_steps)  # type: ignore[attr-defined]
        self._dual_averaging_update(mean_alpha)
        return bool((self.step_size, self.num_steps) != previous)  # type: ignore[attr-defined]

    def carry_over(self) -> dict:
        """``step_size`` (key = ``Hamiltonian.step_size``, 2026-09-21), plus (C1) the recursion
        state ``dual_averaging = [m, H_bar, log_eps_bar, mu]`` and the stage's mass matrix
        ``hamiltonian_mass`` (see the class docstring)."""
        recursion = self._pooled_recursion
        if recursion is None:
            recursion = [float(self.m), float(self.H_bar), float(self.log_eps_bar), float(self.mu)]
        return {"step_size": float(np.exp(self.log_eps_bar)),
                "dual_averaging": np.array(recursion, dtype=float),
                "hamiltonian_mass": self.mass_matrix()}  # type: ignore[attr-defined]

    def adapted_summary(self) -> dict:
        """Diagnostic-only snapshot (see ``Proposal.adapted_summary``): the same frozen,
        dual-averaged step size ``carry_over`` hands on, under a shorter, proposal-family
        agnostic key."""
        return {"step_size": float(np.exp(self.log_eps_bar))}


class Hamiltonian_adaptive(_DualAveragingStepSize, Hamiltonian):
    """``Hamiltonian`` with a dual-averaged leapfrog step size; see ``_DualAveragingStepSize``."""


class HamiltonianInfinite_adaptive(_DualAveragingStepSize, HamiltonianInfinite):
    """``HamiltonianInfinite`` with a dual-averaged leapfrog step size (the dimension_robust splitting integrator's
    rotation angles are recomputed from ``step_size`` on every call, so they are never stale)."""


class BlockProposal(Proposal):
    """
    Applies a different sub-``Proposal`` to a different, non-overlapping group of
    parameters on each call (``choose_group`` picks the group; only that group is
    updated per proposal). ``needs_gradients`` is True iff any sub-proposal needs
    gradients, in which case ``set_gradient_functions`` wraps the full gradient
    functions so that each Hamiltonian-family sub-proposal only sees its own group's
    slice of the full gradient.

    Gradient evaluation point (WS7, 2026-09-18): the wrapped gradient functions build the
    full argument by putting the sub-proposal's trial coordinates into the active group and
    the CURRENT SAMPLE's coordinates (tracked in ``self.current_sample``, updated by
    ``propose_sample``) into the inactive groups. Before this change the inactive groups were
    zero-filled, which evaluates the gradient at a point the chain is not at unless the model
    is separable (e.g. linear in each group). This was never a correctness bug -- any gradient
    field yields a valid reversible HMC proposal, and the acceptance ratio uses the exact model
    -- but it degraded the leapfrog trajectory for nonlinear models. For a genuinely separable
    model the two versions agree exactly (the inactive coordinates do not enter the active
    group's gradient components at all), so only nonlinear/coupled models see a different
    sample stream.

    Sub-proposal seeding (G5, 2026-09-17): the sub-proposals in ``list_of_proposals`` are
    re-seeded in ``__init__`` from this block's own ``seed`` via ``subproposal_seed``, so the
    seeds they were constructed with in the ``Stage`` are IGNORED. Because ``build_proposal``
    passes a per-rank, per-stage seed, every MPI chain now runs an independent sub-proposal
    stream (before G5 all chains shared one, finding 1.9) and a sub-proposal object reused
    across stages is re-seeded at the start of each stage instead of continuing the previous
    stage's stream (finding A13).

    Mixture and adaptation (C2, 2026-10-12, note 25 decision D8): the same class implements the
    ``Mixture`` spec -- every group is ``list(range(no_parameters))`` and ``is_mixture=True`` --
    and its sub-proposals ("components") may adapt, in both uses:

    * ``adapt()`` is forwarded to the component of the current ``group_index`` only (the one that
      proposed this iteration; ``choose_group`` is drawn once per outer iteration), with the
      samples sliced to its group (identity for a mixture);
    * ``adapted_state()`` concatenates the components' states in component order (a fixed
      component contributes nothing); ``set_pooled_state`` splits the pooled rows column-wise by
      the lengths recorded at construction and forwards each slice;
    * ``carry_over()``: the merged dicts of the adaptive components for a mixture (full
      dimension, same keys as bare proposals; the builder refuses two adaptive components of one
      type), ``{}`` for a block (group-dimension values must not seed a full-dimension proposal);
    * ``adapted_summary()``: ``{"component<k>.<key>": value}`` over all components;
    * ``adaptation_stats_header`` / ``adaptation_stats_rows`` forward to the FIRST adaptive
      component; its index is ``resolution["adaptive_stats_component"]`` (with a
      ``RuntimeWarning`` when more than one component adapts, since the others are not traced).

    A block or mixture with no adaptive component behaves exactly as before C2 (``adapt`` reaches
    only the components' no-op, no ``resolution`` attribute is set).
    """

    def __init__(self, no_parameters: int, list_of_proposals: list[Proposal], list_of_groups: list[list[int]], seed: int = 0, group_probabilities: list[float] | None = None,
                 is_mixture: bool = False) -> None:
        """ Block proposal that applies different proposal distributions to different groups of parameters.
        Args:
            no_parameters: total number of parameters
            list_of_proposals: list of Proposal instances, one for each group
            list_of_groups: list of lists of parameter indices, one for each group. The groups should cover all parameters without overlap.
            group_probabilities: optional list of probabilities for selecting each group. If None, groups are selected uniformly.
            seed: random seed for reproducibility; it also determines the sub-proposals'
                seeds (see the class docstring and ``subproposal_seed``), overriding whatever
                seed each sub-proposal was constructed with.
            is_mixture: ``True`` for the ``Mixture`` spec (every group covers all parameters):
                ``carry_over()`` then hands on the adaptive components' values (C2).
        """
        super().__init__()
        self.list_of_proposals = list_of_proposals
        self.list_of_groups = list_of_groups
        self.no_parameters = no_parameters
        self._generator = np.random.RandomState(seed=seed)
        self._reseed_subproposals(seed)
        if group_probabilities is None:
            self.group_probabilities = np.full((len(list_of_groups),), 1/len(list_of_groups))
        else:
            self.group_probabilities = np.array(group_probabilities) / np.sum(group_probabilities)
        self.no_groups = len(list_of_groups)
        self.group_index = 0  # will be set in propose_sample
        self.needs_gradients = any(proposal.needs_gradients for proposal in list_of_proposals)
        # Full current state of the chain, kept up to date by propose_sample and used by the
        # wrapped gradient functions to fill in the coordinates of the groups that are NOT
        # being updated (WS7). Zeros until the first propose_sample call, which reproduces the
        # pre-WS7 behaviour for a gradient evaluated before the chain ever moved.
        self.current_sample = np.zeros(no_parameters)
        # C2: adaptive components = those with an adapted_state(); their state lengths are fixed
        # per component, so the concatenated vector has the same length on every rank (Allgather)
        self.is_mixture = bool(is_mixture)
        self._adaptive_components = [k for k, proposal in enumerate(list_of_proposals)
                                     if callable(getattr(proposal, "adapted_state", None))]
        self._state_lengths = [np.asarray(proposal.adapted_state()).size if k in self._adaptive_components else 0
                               for k, proposal in enumerate(list_of_proposals)]
        if self._adaptive_components:
            traced = self._adaptive_components[0]
            if len(self._adaptive_components) > 1:
                warnings.warn(
                    f"{'Mixture' if self.is_mixture else 'Block'} proposal: components "
                    f"{self._adaptive_components} adapt, but only component {traced} "
                    f"({type(list_of_proposals[traced]).__name__}) is written to adaptive_stats "
                    "(manifest proposal_resolution 'adaptive_stats_component')",
                    RuntimeWarning, stacklevel=2)
            self.resolution = {"adaptive_stats_component": traced}
        if self.is_mixture:
            # the components' own build records (e.g. a Hamiltonian's mass source), prefixed
            records = {f"component{k}.{key}": value for k, proposal in enumerate(list_of_proposals)
                       for key, value in getattr(proposal, "resolution", {}).items()}
            if records:
                self.resolution = {**getattr(self, "resolution", {}), **records}

    def _reseed_subproposals(self, seed: int) -> None:
        """Give every sub-proposal its own deterministic stream derived from ``seed`` (G5)."""
        for index, proposal in enumerate(self.list_of_proposals):
            proposal.reseed(subproposal_seed(seed, index))

    def reseed(self, seed: int) -> None:
        """Re-seed this block's group-choice generator AND every sub-proposal (G5)."""
        super().reseed(seed)
        self._reseed_subproposals(seed)

    def choose_group(self) -> None:
        self.group_index = self._generator.choice(self.no_groups, p=self.group_probabilities)
        # TODO: or in a deterministic way (cycling through groups)
        
    def propose_sample(self, current_sample: npt.NDArray) -> npt.NDArray:
        group = self.list_of_groups[self.group_index]
        proposal = self.list_of_proposals[self.group_index]
        # Remember the full current state BEFORE the sub-proposal runs: a Hamiltonian
        # sub-proposal evaluates the wrapped gradient functions inside its leapfrog
        # integrator, and those need the inactive groups' current coordinates (WS7).
        self.current_sample = np.asarray(current_sample, dtype=float).copy()
        # Propose new values for the selected group:
        proposed_sample = current_sample.copy()
        proposed_sample[group] = proposal.propose_sample(current_sample[group])
        return proposed_sample
    
    def get_log_acceptance_probability(self, log_likelihood_proposed: float, log_likelihood_current: float,
                                       log_prior_proposed: float, log_prior_current: float) -> tuple[float, float]:
        # Get acceptance probability from the proposal that was used for the selected group:
        proposal = self.list_of_proposals[self.group_index]
        return proposal.get_log_acceptance_probability(log_likelihood_proposed, log_likelihood_current,
                                                      log_prior_proposed, log_prior_current)

    def _full_gradient_argument(self, x: npt.NDArray, group) -> npt.NDArray:
        """
        Full parameter vector at which a group's gradient contribution is evaluated.

        The active ``group`` gets the sub-proposal's trial coordinates ``x``, every other
        group gets the chain's CURRENT value (``self.current_sample``, WS7) instead of the
        zeros used before. A group's sub-proposal only ever sees ``[group]`` of the result,
        so for a separable model the inactive coordinates cancel out and this is bit-identical
        to the old zero-filled version; for a coupled model it is the gradient at the point
        the chain actually occupies.
        """
        full_argument = self.current_sample.copy()
        full_argument[group] = x
        return full_argument

    def set_gradient_functions(self, log_likelihood_gradient_function: Callable, log_prior_gradient_function: Callable):
        # The sub-proposals are reused unmodified: each one is handed gradient functions that
        # take/return only its own group's coordinates, built from the full ones here.
        for proposal, group in zip(self.list_of_proposals, self.list_of_groups):
            if proposal.needs_gradients:
                def group_log_likelihood_gradient_function(x, group=group):
                    return log_likelihood_gradient_function(self._full_gradient_argument(x, group))[group]
                def group_log_prior_gradient_function(x, group=group):
                    return log_prior_gradient_function(self._full_gradient_argument(x, group))[group]
                proposal.set_gradient_functions(group_log_likelihood_gradient_function, group_log_prior_gradient_function)

    # -- adaptation (C2, 2026-10-12) ------------------------------------------------------
    def adapt(self, proposed_sample: npt.NDArray, log_acceptance_probability: float,
              current_sample: npt.NDArray,
              subchain_log_acceptance_probabilities: list[float] | None = None) -> None:
        """Forward to the component that proposed this iteration (``group_index``), with the
        samples restricted to its group (a mixture's group is everything: passed unchanged).
        A fixed component's ``adapt`` is the base-class no-op."""
        proposal = self.list_of_proposals[self.group_index]
        if not self.is_mixture:
            group = self.list_of_groups[self.group_index]
            proposed_sample = np.asarray(proposed_sample)[group]
            current_sample = np.asarray(current_sample)[group]
        proposal.adapt(proposed_sample=proposed_sample,
                       log_acceptance_probability=log_acceptance_probability,
                       current_sample=current_sample,
                       subchain_log_acceptance_probabilities=subchain_log_acceptance_probabilities)

    def adapted_state(self) -> npt.NDArray:
        """The adaptive components' ``adapted_state()`` concatenated in component order (a fixed
        component contributes nothing); length ``sum(self._state_lengths)`` on every rank."""
        parts = [np.asarray(self.list_of_proposals[k].adapted_state(), dtype=float).ravel()
                 for k in self._adaptive_components]
        return np.concatenate(parts) if parts else np.zeros(0)

    def set_pooled_state(self, states: npt.NDArray) -> None:
        """Split the pooled ``adapted_state()`` rows column-wise by the components' state lengths
        and hand each slice (all rows) to its component's ``set_pooled_state``."""
        states = np.atleast_2d(np.asarray(states, dtype=float))
        if states.shape[1] != sum(self._state_lengths):
            raise ValueError(f"expected adapted-state rows of length {sum(self._state_lengths)}, got {states.shape}")
        start = 0
        for k, length in enumerate(self._state_lengths):
            if k in self._adaptive_components:
                self.list_of_proposals[k].set_pooled_state(states[:, start:start + length])
            start += length

    def carry_over(self) -> dict:
        """Mixture: the adaptive components' ``carry_over()`` merged (full dimension, the keys of
        bare proposals; the builder guarantees that no two of them share a type). Block: ``{}``,
        the sub-proposals' values live in group dimension and must not seed later stages."""
        if not self.is_mixture:
            return {}
        merged: dict = {}
        for k in self._adaptive_components:
            merged.update(self.list_of_proposals[k].carry_over())
        return merged

    def set_deferred_adaptation(self, deferred: bool) -> None:
        """Forward to every component (2026-10-23, paper §6.5)."""
        for proposal in self.list_of_proposals:
            proposal.set_deferred_adaptation(deferred)

    def apply_pending_adaptation(self) -> bool:
        """Forward to every component; ``True`` iff any component's live parameters changed."""
        changed = [proposal.apply_pending_adaptation() for proposal in self.list_of_proposals]
        return any(changed)

    def adapted_summary(self) -> dict:
        """``{"component<k>.<key>": value}`` of every component's ``adapted_summary()``."""
        summary: dict = {}
        for k, proposal in enumerate(self.list_of_proposals):
            for key, value in proposal.adapted_summary().items():
                summary[f"component{k}.{key}"] = value
        return summary

    @property
    def tempering_on(self) -> bool:
        """True iff a component tempers its trajectories (C3)."""
        return any(bool(getattr(proposal, "tempering_on", False)) for proposal in self.list_of_proposals)

    @property
    def flattening_on(self) -> bool:
        """True iff a component flattens its likelihood (``likelihood_weight < 1``, note 32)."""
        return any(bool(getattr(proposal, "flattening_on", False)) for proposal in self.list_of_proposals)

    @property
    def tempered_skipped(self) -> int:
        """Sum of the components' ``tempered_skipped`` counters (C3; 0 if no component has one)."""
        return sum(int(getattr(proposal, "tempered_skipped", 0)) for proposal in self.list_of_proposals)

    @property
    def adaptation_stats_header(self) -> list:
        """Header of the first adaptive component's adaptation trace (``[]`` if none adapts)."""
        if not self._adaptive_components:
            return []
        return list(getattr(self.list_of_proposals[self._adaptive_components[0]], "adaptation_stats_header", []))

    @property
    def adaptation_stats_rows(self) -> list:
        """Rows of the first adaptive component's adaptation trace (``[]`` if none adapts)."""
        if not self._adaptive_components:
            return []
        return getattr(self.list_of_proposals[self._adaptive_components[0]], "adaptation_stats_rows", [])

#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import numpy as np
import numpy.typing as npt
from scipy.linalg import cho_factor, cho_solve

from surrDAMH.distributions.parent import Distribution

#: Symmetry check of a full covariance (2026-11-27, note 46): ``max|C - C^T| <= COVARIANCE_SYMMETRY_RTOL *
#: max|C|``. The Cholesky factor reads the lower triangle only (``np.linalg.solve`` used the whole matrix),
#: so a visibly non-symmetric matrix is refused instead of being silently symmetrised.
COVARIANCE_SYMMETRY_RTOL = 1e-10


def _factorise_covariance(cov: npt.NDArray) -> tuple[npt.NDArray, bool]:
    """
    ``cho_factor(cov, lower=True)`` of a full covariance matrix, with readable errors (2026-11-27, note 46).

    Raises:
        ValueError: ``cov`` is not a finite square matrix, or not symmetric (``COVARIANCE_SYMMETRY_RTOL``).
        numpy.linalg.LinAlgError (a ``ValueError``): ``cov`` is not positive definite.
    """
    cov = np.asarray(cov, dtype=float)
    if cov.ndim != 2 or cov.shape[0] != cov.shape[1]:
        raise ValueError(f"Normal: the covariance must be a square matrix, got shape {cov.shape}")
    if not np.all(np.isfinite(cov)):
        raise ValueError("Normal: the covariance contains non-finite entries")
    asymmetry = float(np.max(np.abs(cov - cov.T), initial=0.0))
    if asymmetry > COVARIANCE_SYMMETRY_RTOL * float(np.max(np.abs(cov), initial=0.0)):
        raise ValueError(f"Normal: the covariance is not symmetric (max |C - C^T| = {asymmetry:.3e}); "
                         "pass a symmetric matrix, e.g. 0.5 * (C + C.T)")
    try:
        return cho_factor(cov, lower=True)
    except np.linalg.LinAlgError as exc:
        raise np.linalg.LinAlgError(f"Normal: the covariance is not positive definite ({exc})") from None


class Normal(Distribution):
    """
    Gaussian distribution N(mean, sd) or N(mean, cov), usable as prior or likelihood.

    - prior: ``Normal(mean=0, sd=1, dim=no_parameters)``. The sampler standardizes it: the
      chain runs in ``z ~ N(0, I)`` and ``transform(z) = mean + L z`` gives the physical
      parameters (``StandardizedNormal``, applied automatically), so every prior is sampled
      in the same standard-normal internal space.
    - likelihood: ``Normal(mean=observed_data, sd=noise_sd)``, i.e. the data are the mean
      and ``sd`` is the noise level (scalar or one value per observation).
    - correlated: ``Normal(mean=m, cov=C)``. ``C`` must be symmetric positive definite; it is
      factorised once (Cholesky) at construction (2026-11-27).
    """

    # 2026-11-27 (note 46): the Cholesky factor of a full covariance lives in this slot, OUTSIDE
    # ``__dict__``: the pickle (``__getstate__``) and the cross-rank configuration fingerprint
    # (``normalize_for_comparison`` reads ``__dict__``) stay those of d2cb8eb; ``__setstate__``
    # recomputes the factor, also for pickles written before.
    __slots__ = ("_cov_factor",)

    def __init__(self, mean: npt.ArrayLike | float = 0.0, cov: npt.NDArray | None = None,
                 sd: float | npt.NDArray = 1.0, dim: int | None = None):
        """
        Args:
            mean: mean vector; a scalar is broadcast to ``dim`` components. For a likelihood
                this is the vector of observed data.
            cov: covariance matrix; if given, ``sd`` is ignored.
            sd: standard deviation, scalar or one value per component (used when ``cov`` is None).
            dim: number of components when ``mean`` is a scalar. A scalar ``mean`` with
                ``dim=None`` (and no ``cov``) is *dimension-free* (``dimension_free=True``):
                ``surrDAMH.Problem`` broadcasts it to the problem's size (``with_dimension``)
                when the solver or ``Problem(no_parameters=/no_observations=)`` supplies
                it. Used on its own, such an object behaves as a 1-D distribution.
        """
        # dimension-free: a scalar mean with neither dim nor cov (2026-10-08); keeps n = 1 so
        # direct use of the object is unchanged, but Problem broadcasts it (with_dimension)
        self.dimension_free = bool(np.isscalar(mean) and dim is None and cov is None)
        self._init_args = {"mean": mean, "sd": sd}
        if np.isscalar(mean):
            if dim is None:
                dim = 1
            self.mean = np.full((dim,), mean)
        else:
            self.mean = np.array(mean)
        self.n = len(self.mean)

        if cov is not None:  # covariance matrix is given
            self.cov = np.array(cov)
            self._cov_factor = _factorise_covariance(self.cov)
            self.logpdf = self.calculate_logpdf_multivariate
            self.grad_logpdf = self.calculate_grad_logpdf_multivariate
            self.rvs = self.calculate_rvs_multivariate
        else:  # no covarinace matrix, use sd instead
            if np.isscalar(sd):
                self.sd = np.full((self.n,), sd)
            else:
                self.sd = np.array(sd)
            # sd is a numpy array of shape (n,)
            self.logpdf = self.calculate_logpdf_uncorrelated
            self.grad_logpdf = self.calculate_grad_logpdf_uncorrelated
            self.rvs = self.calculate_rvs_uncorrelated

    def __getstate__(self) -> dict:
        """Pickle state: ``__dict__`` only, as before 2026-11-27 (the Cholesky factor is not pickled)."""
        return self.__dict__

    def __setstate__(self, state: dict) -> None:
        """Restores ``__dict__`` and recomputes the Cholesky factor of a full covariance (2026-11-27)."""
        self.__dict__.update(state)
        if "cov" in state:
            self._cov_factor = _factorise_covariance(self.cov)

    def with_dimension(self, dim: int) -> "Normal":
        """
        This dimension-free ``Normal`` (scalar ``mean``, ``dim=None``) broadcast to ``dim``
        components: ``Normal(mean, sd=sd, dim=dim)`` with the original ``mean``/``sd``.
        A ``Normal`` that is not dimension-free is returned unchanged.
        """
        if not getattr(self, "dimension_free", False):
            return self
        return Normal(mean=self._init_args["mean"], sd=self._init_args["sd"], dim=int(dim))

    def calculate_logpdf_uncorrelated(self, sample):
        """Calculates logpdf of N(mean,sd) up to an additive constant."""
        v = self.mean - sample
        invCv = v/(self.sd**2)
        return -0.5*np.dot(v, invCv)

    def calculate_grad_logpdf_uncorrelated(self, sample):
        """Gradient of logpdf of N(mean,sd) up to an additive constant."""
        return (self.mean - sample)/(self.sd**2)

    def calculate_logpdf_multivariate(self, sample):
        """Calculates logpdf of N(mean,cov) up to an additive constant."""
        v = self.mean - sample.ravel()
        # Cholesky factor from the constructor (2026-11-27); no finiteness check, so that a non-finite
        # sample (a divergent leapfrog) gives a non-finite value, as np.linalg.solve did, not an exception
        invCv = cho_solve(self._cov_factor, v, check_finite=False)
        return -0.5*np.dot(v, invCv)

    def calculate_grad_logpdf_multivariate(self, sample):
        """Gradient of logpdf of N(mean,cov) up to an additive constant."""
        v = self.mean - sample.ravel()
        return cho_solve(self._cov_factor, v, check_finite=False)

    def get_covariance(self) -> npt.NDArray:
        """Returns covariance matrix or vector of standard deviations."""
        if hasattr(self, 'cov'):
            return self.cov
        else:
            return self.sd

    def calculate_rvs_uncorrelated(self, generator: np.random.Generator | None = None):
        """Returns a random sample from N(mean,sd).

        ``generator`` (G4): draw from this ``np.random.Generator`` instead of the global,
        unseeded NumPy RNG. ``None`` keeps the historical global-RNG behaviour bit-for-bit.
        """
        if generator is not None:
            return generator.standard_normal(self.n) * self.sd + self.mean
        return np.random.randn(self.n) * self.sd + self.mean

    def calculate_rvs_multivariate(self, generator: np.random.Generator | None = None):
        """Returns a random sample from N(mean,cov) (see ``calculate_rvs_uncorrelated``)."""
        if generator is not None:
            return generator.multivariate_normal(self.mean, self.cov)
        return np.random.multivariate_normal(self.mean, self.cov)


class StandardizedNormal(Distribution):
    """
    Internal-space view of a ``Normal`` prior: the chain samples ``z ~ N(0, I)`` and
    ``transform(z) = mean + L z`` (``L L^T = cov``, or ``L = diag(sd)``) gives the physical
    parameters. Built automatically by ``Problem`` (hence ``run_sampling``, ``run_sampling_local`` and ``TestData``)
    for every ``Normal`` prior (2026-09-22, author decision), so all priors share the standard
    normal internal space that ``PriorIndependentComponents`` already used: proposal scales,
    pCN and the dimension-robust Hamiltonian proposal then mean the same thing for every prior.

    ``mean`` and ``get_covariance()`` describe the INTERNAL distribution (zeros, ones); the
    physical Gaussian is ``physical``.
    """

    def __init__(self, normal: Normal) -> None:
        self.physical = normal
        self.n = int(normal.n)
        self.no_parameters = self.n
        self.mean = np.zeros(self.n)
        cov = np.asarray(normal.get_covariance(), dtype=float)
        if cov.ndim == 2:
            self._L: npt.NDArray | None = np.linalg.cholesky(cov)
            self._sd = None
        else:
            self._L = None
            self._sd = cov

    def transform(self, sample: npt.NDArray) -> npt.NDArray:
        z = np.asarray(sample, dtype=float)
        if self._L is not None:
            return self.physical.mean + self._L @ z
        return self.physical.mean + self._sd * z

    def logpdf(self, sample: npt.NDArray) -> float:
        """Standard-normal log-density of the INTERNAL sample, up to an additive constant."""
        z = np.asarray(sample, dtype=float)
        return -0.5 * float(np.dot(z, z))

    def grad_logpdf(self, sample: npt.NDArray) -> npt.NDArray:
        return -np.asarray(sample, dtype=float)

    def get_covariance(self) -> npt.NDArray:
        """Vector of internal standard deviations (ones)."""
        return np.ones(self.n)

    def rvs(self, generator: np.random.Generator | None = None) -> npt.NDArray:
        if generator is not None:
            return generator.standard_normal(self.n)
        return np.random.randn(self.n)


def standardize_prior(prior: Distribution) -> Distribution:
    """
    The internal-space prior the sampler works with: a ``Normal`` becomes a
    ``StandardizedNormal``; every other distribution (already internal-space by design, e.g.
    ``PriorIndependentComponents``, or an already standardized one) is returned unchanged.
    Called by ``Problem.__init__``, ``runner_local.run_local`` (a no-op for a Problem's prior) and ``TestData``.
    """
    if isinstance(prior, Normal):
        return StandardizedNormal(prior)
    return prior

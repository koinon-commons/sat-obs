"""Decorrelation phase noise from coherence and number of looks (phase-04 design 3.6, wave 1a).

Discretization: the "exact" phase variance is a fixed-order Gauss-Legendre rule over the phase (-pi, pi) of the
multilook phase density, itself a fixed-order Gauss-Legendre mixture over a latent power; "crb" is closed form.
AD modes: jvp, vjp, hvp in coherence strictly inside (0, 1). Claimed invariants: none. Known limitations: pixels are
independent (spatial correlation of overlapping multilook windows is neglected); pair-wise shared-epoch decorrelation
is Phase 05 and is excluded (``pairwise_decorrelation``); the Gaussian surrogate degrades for low coherence with few
looks.

Validity: coherence in (0, 1) strictly and looks >= 1. The operator treats the phase error as zero-mean Gaussian with
variance ``phase_variance(coherence, looks)``; as coherence tends to 0 at few looks the multilook phase density tends
to uniform on (-pi, pi] (variance pi^2 / 3, bounded, non-Gaussian, ambiguous modulo a cycle), so the surrogate
degrades there.

Notes
-----
"crb": variance = c (1 - g^2) / (L g^2) with the prefactor c read from ``reference('rodriguez_martin1992')``
(printed as the standard deviation, eq. (25), p. 149; squared). It is also the inverse Fisher information of the
phase of an L-look circular complex Gaussian pair.

"exact" (DERIVED from the Gaussian model, rule 1). With unit powers and true phase 0, v2 = g v1 + sqrt(1 - g^2) n for
circular complex Gaussians v1, n. The L-look cross-product Z = sum_l v1_l conj(v2_l) has, given U = sum_l |v1_l|^2
(Gamma(L, 1)), a circular complex Gaussian law with mean g U and variance (1 - g^2) U. The phase of such a variable
has the Rician-phase density with a = g sqrt(2 U / (1 - g^2)):
``p(phi | a) = exp(-a^2/2) / (2 pi) + a cos(phi) exp(-a^2 sin^2(phi) / 2) Phi(a cos(phi)) / sqrt(2 pi)``
(Phi the standard normal cdf). The multilook density is the mixture over U and the variance is ``E[phi^2]`` (the
mean is 0 by symmetry). The latent integral is taken in s = ln U with a fixed-order rule over the span where the
Gamma weight exceeds ``exp(-LATENT_TAIL)`` of its peak.

Supported regime of "exact": ``quadrature_order >= 8 pi / sqrt(v_crb)`` (``required_quadrature_order``). With
concrete inputs a violation raises ``ValueError``; under jit with traced coherence the check cannot run and the
caller owns the rule. Cost is O(quadrature_order * LATENT_QUADRATURE_ORDER) per element, evaluated with
``lax.map``.
"""

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false
# pyright: reportUnknownLambdaType=false
# why: partially Unknown jax.numpy, jax.lax.map and equinox signatures (docs/decisions/tooling.md)
from __future__ import annotations

import functools
import math
from collections.abc import Callable
from typing import ClassVar, final

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jaxtyping import Array, Float, PRNGKeyArray

from satobs.core import units
from satobs.core.interfaces import ModelMetadata
from satobs.geometry import conventions
from satobs.noise.operator import DENSE_LIMIT, AbstractNoiseOperator
from satobs.testing.provenance import reference

__all__ = [
    "DEFAULT_QUADRATURE_ORDER",
    "LATENT_QUADRATURE_ORDER",
    "PHASE_VARIANCE_MODELS",
    "DecorrelationNoise",
    "exact_phase_variance",
    "phase_variance",
    "required_quadrature_order",
]

PHASE_VARIANCE_MODELS: tuple[str, ...] = ("crb", "exact")
DEFAULT_QUADRATURE_ORDER: int = 256
"""Default Gauss-Legendre order over the phase; sufficient where ``required_quadrature_order`` is at most this."""
LATENT_QUADRATURE_ORDER: int = 128
"""Gauss-Legendre order of the latent-power mixture (converged to about 1e-14 relative at L = 1 to 64)."""
LATENT_TAIL: float = 46.0
"""The latent Gamma weight is cut where it falls to exp(-LATENT_TAIL) of its peak (relative 1e-20)."""
ORDER_RULE: float = 8.0 * math.pi
"""Design rule: quadrature_order >= ORDER_RULE / sqrt(v_crb) resolves the phase density."""

_BISECTIONS = 200  # halvings of a bracket of width at most 1e3: far below double round-off
_REFS = ("Rodriguez E. and Martin J.M. 1992, IEE Proc. F 139(2) 147-159", "doi:10.1088/0266-5611/14/4/001")
_NA = "n/a: noise operator, built from a stack's coherence"
_METADATA = ModelMetadata(
    key="noise.decorrelation",
    name="Decorrelation phase noise from coherence and looks (diagonal)",
    references=_REFS,
    ad_modes=("jvp", "vjp", "hvp"),
    non_smooth=("coherence=1: phase variance 0, logdet=-inf", "coherence=0: phase variance diverges"),
    invariants=(),
    validity={"coherence": (0.0, 1.0)},
    conventions=conventions.standard_conventions(reference_point=_NA, reference_date=_NA),
)


def _concrete(x: object) -> np.ndarray | None:
    """Return ``x`` as a NumPy array, or None when it is a tracer (value unknown at trace time)."""
    try:
        return np.asarray(x, dtype=float)
    except (jax.errors.TracerArrayConversionError, jax.errors.ConcretizationTypeError):
        return None


def _check_coherence(coherence: Float[Array, "*b"]) -> None:
    """Raise ValueError unless every concrete coherence lies strictly inside (0, 1); traced values are not checked."""
    g = _concrete(coherence)
    if g is None:
        return
    if not bool(np.all((g > 0.0) & (g < 1.0))):
        raise ValueError(f"coherence must lie strictly inside (0, 1); got min {g.min():.6g}, max {g.max():.6g}")


def _check_looks(looks: int) -> None:
    if type(looks) is not int or looks < 1:
        raise ValueError(f"looks must be an integer >= 1, got {looks!r}")


def _crb(coherence: Float[Array, "*b"], looks: int) -> Float[Array, "*b"]:
    c = float(reference("rodriguez_martin1992").value)
    return c * (1.0 - coherence**2) / (looks * coherence**2)


def required_quadrature_order(coherence: Float[Array, "*b"], looks: int) -> int:
    """Return the smallest integer order with ``order >= 8 pi / sqrt(v_crb)`` for the worst (highest) coherence."""
    _check_looks(looks)
    _check_coherence(coherence)
    g = _concrete(coherence)
    if g is None:
        raise ValueError("required_quadrature_order needs concrete coherence; under jit the caller owns the rule")
    v_min = float(np.min(np.asarray(_crb(jnp.asarray(g), looks))))
    return math.ceil(ORDER_RULE / math.sqrt(v_min))


@functools.cache
def _phase_rule(order: int) -> tuple[np.ndarray, np.ndarray]:
    x, w = np.polynomial.legendre.leggauss(order)
    return math.pi * x, math.pi * w


def _bisect(f: Callable[[float], float], lo: float, hi: float, *, lower_tail: bool) -> float:
    """Return the point in [lo, hi] where ``f`` crosses ``-LATENT_TAIL`` (``lo`` is the tail end if ``lower_tail``)."""
    a, b = lo, hi
    for _ in range(_BISECTIONS):
        m = 0.5 * (a + b)
        if (f(m) < -LATENT_TAIL) == lower_tail:
            a = m
        else:
            b = m
    return 0.5 * (a + b)


@functools.cache
def _latent_rule(looks: int) -> tuple[np.ndarray, np.ndarray]:
    """Return (U nodes, weights) of the Gamma(looks, 1) mixture in s = ln U (Gauss-Legendre on the dominant span)."""
    peak = looks * math.log(looks) - looks

    def log_rel(s: float) -> float:
        return looks * s - math.exp(s) - peak

    s_lo = _bisect(log_rel, -200.0, math.log(looks), lower_tail=True)
    s_hi = _bisect(log_rel, math.log(looks), math.log(looks + 200.0 + 50.0 * math.sqrt(looks)), lower_tail=False)
    x, w = np.polynomial.legendre.leggauss(LATENT_QUADRATURE_ORDER)
    s = 0.5 * (s_hi - s_lo) * x + 0.5 * (s_hi + s_lo)
    u = np.exp(s)
    log_density = looks * s - u - math.lgamma(looks)  # density of s = ln U
    return u, 0.5 * (s_hi - s_lo) * w * np.exp(log_density)


def _exact_scalar(g: Float[Array, ""], looks: int, order: int) -> Float[Array, ""]:
    phi_np, wphi_np = _phase_rule(order)
    u_np, wu_np = _latent_rule(looks)
    phi, wphi = jnp.asarray(phi_np), jnp.asarray(wphi_np)
    a = (g * jnp.sqrt(2.0 * jnp.asarray(u_np) / (1.0 - g**2)))[:, None]  # (latent, 1)
    ac = a * jnp.cos(phi)[None, :]
    log_term = jax.scipy.special.log_ndtr(ac) - 0.5 * a**2 * jnp.sin(phi)[None, :] ** 2
    density = jnp.exp(-0.5 * a**2) / (2.0 * math.pi) + ac / math.sqrt(2.0 * math.pi) * jnp.exp(log_term)
    return jnp.asarray(wu_np) @ (density @ (wphi * phi**2))


def exact_phase_variance(coherence: Float[Array, "*b"], looks: int, quadrature_order: int) -> Float[Array, "*b"]:
    """Return the "exact" phase variance at a given order WITHOUT the design-rule check (for convergence studies).

    ``phase_variance(..., model="exact")`` calls this after enforcing ``quadrature_order >= 8 pi / sqrt(v_crb)``; here
    any positive order is accepted, so orders below the rule (where the rule's headroom is visible as truncation
    error) can be examined.
    """
    _check_looks(looks)
    _check_coherence(coherence)
    if quadrature_order < 1:
        raise ValueError(f"quadrature_order must be a positive integer, got {quadrature_order!r}")
    g = jnp.asarray(coherence)
    out = jax.lax.map(lambda x: _exact_scalar(x, looks, quadrature_order), g.reshape(-1))
    return out.reshape(g.shape)


def phase_variance(
    coherence: Float[Array, "*b"], looks: int, *, model: str, quadrature_order: int = DEFAULT_QUADRATURE_ORDER
) -> Float[Array, "*b"]:
    """Return the multilook interferometric phase variance (rad^2) at ``coherence`` and ``looks``.

    Parameters
    ----------
    coherence
        Coherence strictly inside (0, 1).
    looks
        Number of looks (static int, at least 1).
    model
        ``"crb"`` (Cramer-Rao bound, prefactor from the registry) or ``"exact"`` (quadrature of the Gaussian model).
    quadrature_order
        Static Gauss-Legendre order over (-pi, pi) for ``"exact"``; the default is 256.

    Raises
    ------
    ValueError
        For an unknown model, ``looks < 1``, concrete coherence outside (0, 1), or (``"exact"``, concrete inputs)
        ``quadrature_order`` below the design rule ``8 pi / sqrt(v_crb)``; the message names the required order.
    """
    if model not in PHASE_VARIANCE_MODELS:
        raise ValueError(f"model={model!r}; expected one of {PHASE_VARIANCE_MODELS}")
    _check_looks(looks)
    _check_coherence(coherence)
    g = jnp.asarray(coherence)
    if model == "crb":
        return _crb(g, looks)
    if _concrete(coherence) is not None:
        need = required_quadrature_order(g, looks)
        if quadrature_order < need:
            raise ValueError(
                f"quadrature_order={quadrature_order} is below the {need} required by 8 pi / sqrt(v_crb) for "
                f"coherence up to {float(np.max(np.asarray(g))):.6g} and {looks} looks; pass quadrature_order >= {need}"
            )
    return exact_phase_variance(g, looks, quadrature_order)


@final
class DecorrelationNoise(AbstractNoiseOperator):
    """Diagonal covariance of decorrelation phase noise in LOS metres squared over (epoch, pixel), row-major.

    The variance of entry (e, p) is ``phase_variance(coherence[e, p], looks, model=model)`` times the squared D5 scale
    ``(phase_to_los(1))^2``. Pixels are independent (spatial correlation of overlapping multilook windows is neglected).
    The Gaussian surrogate degrades for low coherence with few looks; coherence must lie strictly inside (0, 1).
    """

    metadata: ClassVar[ModelMetadata] = _METADATA  # pyright: ignore[reportIncompatibleVariableOverride]  # CP2 fallback

    coherence: Float[Array, "epoch pixel"]
    looks: int = eqx.field(static=True)
    wavelength: float = eqx.field(static=True)
    model: str = eqx.field(static=True)
    phase_convention: str = eqx.field(static=True)
    los_sign: str = eqx.field(static=True)
    quadrature_order: int = eqx.field(static=True, default=DEFAULT_QUADRATURE_ORDER)

    def __check_init__(self) -> None:
        """Validate static configuration and the concrete coherence."""
        if self.model not in PHASE_VARIANCE_MODELS:
            raise ValueError(f"model={self.model!r}; expected one of {PHASE_VARIANCE_MODELS}")
        _check_looks(self.looks)
        if not self.wavelength > 0.0:
            raise ValueError(f"wavelength must be positive, got {self.wavelength!r}")
        conventions.phase_sign(self.phase_convention, self.los_sign)  # raises ValueError naming phase_convention
        if jnp.ndim(self.coherence) != 2:
            raise ValueError(f"coherence shape {jnp.shape(self.coherence)}; expected (epoch, pixel)")
        _check_coherence(self.coherence)

    def _variance(self) -> Float[Array, " n"]:
        pv = phase_variance(self.coherence, self.looks, model=self.model, quadrature_order=self.quadrature_order)
        scale = units.phase_to_los(
            jnp.asarray(1.0), self.wavelength, phase_convention=self.phase_convention, los_sign=self.los_sign
        )
        return pv.reshape(-1) * scale**2

    @property
    def size(self) -> int:
        """Operator dimension n = epoch * pixel."""
        return int(np.prod(jnp.shape(self.coherence)))

    @property
    def included_error_terms(self) -> tuple[str, ...]:
        """The single named term ``("decorrelation",)``."""
        return ("decorrelation",)

    @property
    def is_exact_logdet(self) -> bool:
        """The log-determinant is a closed-form sum of logs."""
        return True

    def matvec(self, x: Float[Array, " n"]) -> Float[Array, " n"]:
        """Apply the diagonal covariance."""
        return self._variance() * x

    def solve(self, x: Float[Array, " n"]) -> Float[Array, " n"]:
        """Apply the inverse covariance."""
        return x / self._variance()

    def logdet(self) -> Float[Array, ""]:
        """Return the sum of log variances."""
        return jnp.sum(jnp.log(self._variance()))

    def sample(self, key: PRNGKeyArray) -> Float[Array, " n"]:
        """Draw independent zero-mean normals with the entry variances."""
        var = self._variance()
        return jnp.sqrt(var) * jax.random.normal(key, var.shape, dtype=var.dtype)

    def dense(self) -> Float[Array, "n n"]:
        """Return the diagonal matrix (n <= DENSE_LIMIT)."""
        if self.size > DENSE_LIMIT:
            raise ValueError(f"dense() needs n={self.size} <= DENSE_LIMIT={DENSE_LIMIT}")
        return jnp.diag(self._variance())

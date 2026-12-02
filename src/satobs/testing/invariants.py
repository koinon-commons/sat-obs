"""Invariant catalog (KICKOFF Appendix C7). Checkers take a ``Subject`` (a registry entry with drawn inputs).

Phase 0 registered the names. Phase 01 implements five checkers (provenance_propagation, los_unit_norm,
los_sign_roundtrip, projection_linearity, reference_invariance); each returns absolute magnitudes and asserts through
``satobs.testing.tolerances`` helpers, which log them. The other names stay pending placeholders.
"""

# pyright: reportUnknownMemberType=false
# why: partially Unknown jax.numpy and equinox signatures (docs/decisions/tooling.md)
from collections.abc import Callable
from typing import Any

import equinox as eqx
import jax.numpy as jnp
import numpy as np

from satobs.core.interfaces import StackSpec
from satobs.geometry import conventions
from satobs.geometry.enu import project_to_los
from satobs.obs.mask import masked_values
from satobs.obs.provenance import describe, propagate
from satobs.obs.reference import ReferenceEpoch, ReferencePoint
from satobs.obs.stack import ConvertSign, transform_covariance_dense
from satobs.testing.strategies import with_values
from satobs.testing.tolerances import assert_array_roundoff, assert_roundoff

__all__ = [
    "CATALOG",
    "NAMES",
    "check_los_sign_roundtrip",
    "check_los_unit_norm",
    "check_projection_linearity",
    "check_provenance_propagation",
    "check_reference_invariance",
]

NAMES: tuple[str, ...] = (
    "provenance_propagation",
    "los_unit_norm",
    "los_sign_roundtrip",
    "projection_linearity",
    "reference_invariance",
    "covariance_spd",
    "operator_consistency",
    "covariance_transform",
    "closure_zero",
    "network_consistency",
    "forward_symmetry",
    "forward_superposition",
    "posterior_contraction",
    "seed_reproducibility",
    "result_has_uncertainty",
)


def _pending(name: str) -> Callable[[Any], dict[str, float]]:
    def check(entry: Any) -> dict[str, float]:
        raise NotImplementedError(f"invariant checker {name!r} is implemented in the phase that registers its models")

    check.__name__ = f"check_{name}"
    return check


def _dtype(x: Any) -> str:
    return str(jnp.asarray(x).dtype)


def _label(subject: Any, name: str) -> str:
    return f"{name}[{subject.metadata.key}]"


def _unsupported(subject: Any, name: str) -> ValueError:
    return ValueError(f"invariant {name!r} has no checker for registry key {subject.metadata.key!r}")


def _maxabs(x: Any) -> float:
    return float(jnp.max(jnp.abs(x))) if jnp.size(x) else 0.0


_GEOMETRY_KEYS = ("geometry.constant", "geometry.per_pixel")


def check_los_unit_norm(subject: Any) -> dict[str, float]:
    """Max abs(norm(g) - 1) over the pixels at round-off (n_ops=8); geometry entries (design section 5)."""
    if subject.metadata.key not in _GEOMETRY_KEYS:
        raise _unsupported(subject, "los_unit_norm")
    g = subject.instance_or_fn.los(subject.inputs["pixels"])
    defect = _maxabs(jnp.linalg.norm(g, axis=-1) - 1.0)
    assert_roundoff(defect, scale=1.0, n_ops=8, dtype=_dtype(g), label=_label(subject, "los_unit_norm"))
    return {"max_norm_defect": defect}


def _roundtrip_geometry(subject: Any) -> dict[str, float]:
    """Pure up and pure east projections equal the D2 values sigma cos(theta) and -sigma s sin(theta) cos(alpha)."""
    inst, inp = subject.instance_or_fn, subject.inputs
    pixels = inp["pixels"]
    n = pixels.shape[0]
    g = inst.los(pixels)
    theta = jnp.broadcast_to(inst.incidence, (n,))
    alpha = jnp.broadcast_to(inst.heading, (n,))
    s = conventions.look_side_sign(inp["look_side"])
    up = jnp.broadcast_to(jnp.asarray([0.0, 0.0, 1.0], dtype=g.dtype), g.shape)
    east = jnp.broadcast_to(jnp.asarray([1.0, 0.0, 0.0], dtype=g.dtype), g.shape)
    out: dict[str, float] = {}
    for sign in conventions.LOS_SIGNS:
        sigma = conventions.los_sign_factor(sign)
        for name, d, want in (
            ("up", up, sigma * jnp.cos(theta)),
            ("east", east, -sigma * s * jnp.sin(theta) * jnp.cos(alpha)),
        ):
            got = project_to_los(d, g, sign)
            label = f"los_sign_roundtrip[{subject.metadata.key}] {name} {sign}"
            assert_array_roundoff(got, want, n_ops=8, dtype=_dtype(g), label=label)
            out[f"{name}_{sign}"] = _maxabs(got - want)
    return out


def check_los_sign_roundtrip(subject: Any) -> dict[str, float]:
    """Double sign conversion has defect exactly 0 (n_ops=0); geometry entries match the D2 up and east values."""
    key, inp = subject.metadata.key, subject.inputs
    label = _label(subject, "los_sign_roundtrip")
    if key in ("geometry.constant", "geometry.per_pixel"):
        return _roundtrip_geometry(subject)
    if key == "geometry.sign_conversion":
        v, a, b = inp["values"], inp["from_sign"], inp["to_sign"]
        back = subject.instance_or_fn(subject.instance_or_fn(v, a, b), b, a)
        defect = _maxabs(back - v)
        assert_roundoff(defect, scale=_maxabs(v), n_ops=0, dtype=_dtype(v), label=label)
        return {"roundtrip_defect": defect}
    if key == "obs.convert_sign":
        stack = inp["operands"][0]
        back = ConvertSign(stack.spec.los_sign)(subject.instance_or_fn(stack))
        want = masked_values(stack)
        defect = _maxabs(back.values - want)
        assert_roundoff(defect, scale=_maxabs(want), n_ops=0, dtype=_dtype(want), label=label)
        return {"roundtrip_defect": defect}
    raise _unsupported(subject, "los_sign_roundtrip")


def _enu_spec(field: Any, los_sign: str) -> StackSpec:
    return StackSpec(
        pixels=field.pixels,
        epochs=field.epochs,
        mask=field.mask,
        los_sign=los_sign,
        reference_pixel=field.reference_pixel,
        reference_epoch=field.reference_epoch,
    )


def check_projection_linearity(subject: Any) -> dict[str, float]:
    """P(a u + b v) - a P(u) - b P(v) at round-off (n_ops=12); LosProjection also checks apply == matrix @ vec."""
    key, inp = subject.metadata.key, subject.inputs
    if key not in (*_GEOMETRY_KEYS, "obs.los_projection"):
        raise _unsupported(subject, "projection_linearity")
    a, b, u, v = inp["a"], inp["b"], inp["u"], inp["v"]
    label = _label(subject, "projection_linearity")
    out: dict[str, float] = {}
    if key in ("geometry.constant", "geometry.per_pixel"):
        g = subject.instance_or_fn.los(inp["pixels"])
        sign = inp["los_sign"]

        def proj(d: Any) -> Any:
            return project_to_los(d, g, sign)

    elif key == "obs.los_projection":
        field, inst = inp["operands"][0], subject.instance_or_fn

        def proj(d: Any) -> Any:
            return inst(with_values(field, d)).values

        mat = inst.matrix(_enu_spec(field, inst.los_sign))
        vec = jnp.where(field.mask[..., None], u, 0.0).reshape(-1)
        got = (mat @ vec).reshape(field.mask.shape)
        assert_array_roundoff(got, proj(u), n_ops=12, dtype=_dtype(got), label=f"{label} apply==matrix")
        out["apply_matrix_defect"] = _maxabs(got - proj(u))
    else:
        raise _unsupported(subject, "projection_linearity")
    lhs, rhs = proj(a * u + b * v), a * proj(u) + b * proj(v)
    scale = abs(a) * _maxabs(u) + abs(b) * _maxabs(v)
    defect = _maxabs(lhs - rhs)
    assert_roundoff(defect, scale=max(scale, 1.0), n_ops=12, dtype=_dtype(lhs), label=label)
    out["linearity_defect"] = defect
    return out


def check_reference_invariance(subject: Any) -> dict[str, float]:
    """Differences along the referenced axis do not depend on the reference; the reference row is exactly 0.

    Differences are compared (n_ops=4) where both outputs are valid; the referenced value and the diagonal of
    M C M^T at the reference are exactly 0 (n_ops=0), design section 5.
    """
    key, inp, inst = subject.metadata.key, subject.inputs, subject.instance_or_fn
    if key not in ("obs.reference_point", "obs.reference_epoch"):
        raise _unsupported(subject, "reference_invariance")
    stack, cov, alt = inp["operands"][0], inp["cov"], inp["alt"]
    label = _label(subject, "reference_invariance")
    if key == "obs.reference_point":
        axis, ref, other = 1, inst.pixel, ReferencePoint(pixel=alt)
    elif key == "obs.reference_epoch":
        axis, ref, other = 0, inst.epoch, ReferenceEpoch(epoch=alt)
    else:
        raise _unsupported(subject, "reference_invariance")
    y1, y2 = inst(stack), other(stack)
    v1, v2 = (np.moveaxis(np.asarray(y.values), axis, -1) for y in (y1, y2))
    m = np.moveaxis(np.asarray(y1.spec.mask & y2.spec.mask), axis, -1)
    d1 = v1[..., :, None] - v1[..., None, :]
    d2 = v2[..., :, None] - v2[..., None, :]
    valid = m[..., :, None] & m[..., None, :]
    defect = float(np.max(np.abs(np.where(valid, d1 - d2, 0.0))))
    scale = 2.0 * _maxabs(masked_values(stack))
    dtype = _dtype(y1.values)
    assert_roundoff(defect, scale=scale, n_ops=4, dtype=dtype, label=f"{label} differences")
    zero_value = float(np.max(np.abs(np.take(np.asarray(y1.values), ref, axis=axis))))
    assert_roundoff(zero_value, scale=scale, n_ops=0, dtype=dtype, label=f"{label} reference value")
    ne, npix = stack.values.shape
    cc = np.asarray(transform_covariance_dense(inst, stack.spec, cov))
    rows = [e * npix + ref for e in range(ne)] if axis == 1 else [ref * npix + p for p in range(npix)]
    zero_var = float(np.max(np.abs(np.diag(cc)[rows])))
    assert_roundoff(zero_var, scale=_maxabs(cov), n_ops=0, dtype=_dtype(cov), label=f"{label} reference variance")
    return {"difference_defect": defect, "reference_value": zero_value, "reference_variance": zero_var}


def _prov_fields(p: Any) -> tuple[Any, ...]:
    return (p.tags, p.products, p.versions, p.dates, p.source)


def check_provenance_propagation(subject: Any) -> dict[str, float]:
    """Output provenance equals ``propagate(*inputs)`` eagerly and under ``eqx.filter_jit``; a mix reads MIXED[...]."""
    inst, ops = subject.instance_or_fn, subject.inputs["operands"]
    want = propagate(*(o.provenance for o in ops))
    label = _label(subject, "provenance_propagation")
    for mode, fn in (("eager", inst), ("jit", eqx.filter_jit(inst))):
        got = fn(*ops).provenance
        if _prov_fields(got) != _prov_fields(want):
            raise AssertionError(f"{label} {mode}: output {describe(got)} != propagate {describe(want)}")
        if got.is_mixed != want.is_mixed or (want.is_mixed and not describe(got).startswith("MIXED[")):
            raise AssertionError(f"{label} {mode}: mixed inputs not reported as MIXED")
    return {"n_inputs": float(len(ops)), "mixed": float(want.is_mixed), "n_tags": float(len(want.tags))}


_IMPLEMENTED: dict[str, Callable[[Any], dict[str, float]]] = {
    "provenance_propagation": check_provenance_propagation,
    "los_unit_norm": check_los_unit_norm,
    "los_sign_roundtrip": check_los_sign_roundtrip,
    "projection_linearity": check_projection_linearity,
    "reference_invariance": check_reference_invariance,
}

CATALOG: dict[str, Callable[[Any], dict[str, float]]] = {n: _IMPLEMENTED.get(n, _pending(n)) for n in NAMES}

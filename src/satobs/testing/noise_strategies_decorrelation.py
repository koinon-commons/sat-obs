"""AD subject table fragment of ``noise.decorrelation`` (phase-04 design 5.1; assembled by the conductor)."""

__all__ = ["SUBJECTS_AD"]

_MODES = ("jvp", "vjp", "hvp")
SUBJECTS_AD: dict[str, dict[str, tuple[str, ...]]] = {"noise.decorrelation": {"matvec": _MODES, "dense": _MODES}}

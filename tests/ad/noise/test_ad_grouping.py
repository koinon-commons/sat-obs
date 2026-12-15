"""AD tests of ``obs.group_mean`` (design phase-04 section 5.4, criterion P04-C09; no reference key, nothing skipped).

The differentiated function is ``matvec``: values -> group means for the fixed mask and fixed partition (data, never
differentiated). Case ids follow the coverage guard: ``test_ad_group_mean[matvec-<mode>]``,
``test_ad_adjoint_identity[obs.group_mean-matvec]`` and ``test_ad_hessian_symmetry[obs.group_mean-matvec]``. The map is
linear, so the Hessian of ``w . f`` is zero and symmetry holds exactly (checked through the shared helper).
"""

import jax.numpy as jnp
import numpy as np
import pytest
from sibling import load_sibling

from satobs.noise._entries_grouping import ENTRIES
from satobs.testing.noise_strategies_grouping import SUBJECTS, SUBJECTS_AD, build_subject

pytestmark = pytest.mark.ad

common = load_sibling("tests/ad/noise/_ad_common.py")
KEY = "obs.group_mean"
DTYPE = "float64"
CASES = [(f, m) for f, modes in SUBJECTS_AD[KEY].items() for m in modes]
# Explicit subjects (ny, nx, n_epoch, n_groups, reference pixel, seed). An eager JAX call compiles once per shape
# (seconds each on a loaded machine), so the AD cases use three fixed configurations, not 200 drawn shapes. Masks and
# values come from the seed.
CONFIGS = ((2, 3, 2, 3, 4, 0), (3, 2, 3, 2, -1, 1), (1, 4, 1, 4, 0, 2))


def _subject(config):
    ny, nx, ne, k, ref, seed = config
    rng = np.random.default_rng(seed)
    mask = rng.random((ne, ny * nx)) > 0.4
    mask[0, 0] = True
    _, _, ad = build_subject(
        ny=ny, nx=nx, spacing=1.0, mask=mask, values=rng.normal(size=(ne, ny * nx)), reference_pixel=ref, n_groups=k
    )
    return ad


def _theta(subject):
    fn, args = subject
    return fn, tuple(jnp.asarray(a) for a in args)


def test_table_matches_metadata():
    """The union of SUBJECTS_AD modes equals the entry's declared ad_modes, and there is a builder for the key."""
    (entry,) = ENTRIES
    assert entry.metadata.key == KEY
    assert common.union_modes(SUBJECTS_AD, KEY) == set(entry.metadata.ad_modes)
    assert KEY in SUBJECTS


@pytest.mark.parametrize(("function", "mode"), CASES, ids=[f"{f}-{m}" for f, m in CASES])
def test_ad_group_mean(function, mode):
    """check_grads (order k, eps = FD_STEP[k]) of values -> group means in the declared mode, masks and groups fixed."""
    assert function == "matvec"
    for config in CONFIGS:
        fn, theta = _theta(_subject(config))
        if mode == "hvp":
            w = common.random_tree(common.base_key(), fn(*theta), unit=False)

            def scalar(*a, fn=fn, w=w):
                return jnp.sum(w * fn(*a))

            common.run_check_grads(scalar, theta, mode)
        else:
            common.run_check_grads(fn, theta, mode)


@pytest.mark.parametrize("pair", [(KEY, "matvec")], ids=[f"{KEY}-matvec"])
def test_ad_adjoint_identity(pair):
    """<jvp(v), w> = <v, vjp(w)> at round-off for >= 2 draws of (v, w)."""
    fn, theta = _theta(_subject(CONFIGS[0]))
    n_ops = int(jnp.size(theta[0]))
    common.adjoint_identity_draws(fn, theta, n_ops=n_ops, dtype=DTYPE, label=f"{pair[0]} {pair[1]} adjoint")


@pytest.mark.parametrize("pair", [(KEY, "matvec")], ids=[f"{KEY}-matvec"])
def test_ad_hessian_symmetry(pair):
    """<H v, w> = <v, H w> for the scalar form w0 . f, at round-off for >= 2 draws."""
    fn, theta = _theta(_subject(CONFIGS[0]))
    w0 = common.random_tree(common.base_key(), fn(*theta), unit=False)

    def scalar(*a):
        return jnp.sum(w0 * fn(*a))

    n_ops = int(jnp.size(theta[0]))
    common.hessian_symmetry_draws(scalar, theta, n_ops=n_ops, dtype=DTYPE, label=f"{pair[0]} {pair[1]} hessian")

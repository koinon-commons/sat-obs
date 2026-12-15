# Observation data model

Implemented in `satobs.core.interfaces` (data classes), `satobs.obs` (transforms), `satobs.registry` and
`satobs.testing` (synthetic scenes and invariant helpers).

## Data classes

`StackSpec` holds pixel coordinates $(n_p, 2)$, epochs $(n_e,)$, a boolean `mask` $(n_e, n_p)$ that is True for
valid, the `los_sign`, a `reference_pixel` index and a `reference_epoch` index (-1 means none). `DisplacementStack`
adds `values` $(n_e, n_p)$ in metres, optional `coherence` in $[0, 1]$ and a `Provenance`. `EnuStack` carries
$(n_e, n_p, 3)$ ENU displacements before projection.

Every operation reads $\mathrm{where}(m, x, 0)$, so masked outputs are exactly 0 and NaN under the mask reaches
neither outputs nor gradients.

## Provenance

`Provenance` has tags `MEASURED`, `MEASURED_REPROCESSED` or `SYNTHETIC`, product names, versions, dates and a source
string (`analytic:<name>`, `generated:<hash>` or a product identifier). Transforms return the input provenance
object unchanged (`obs.provenance.propagate`); `ConcatEpochs` combines in input order with `Provenance.combine`, and a
mix stays visible as `MIXED[MEASURED, SYNTHETIC]`. `check_not_relabelled` raises if the tag set changes. Synthetic
data is never reported as measured. All scenes in `satobs.testing.scenes` are tagged SYNTHETIC.

## Linear transforms and covariance

Every transform is linear in the values for a fixed mask and exposes a dense matrix $M$ on
$\mathrm{vec}(x)$ in row-major (epoch, pixel) order. An error covariance $C$ then transforms exactly as

```{math}
:label: eq-cov
C_\mathrm{out} = M\, C\, M^\top ,
```

which is how referencing, masking and downsampling must treat correlated noise (Lohman and Simons 2005). Dense
matrices are limited to $n \le 4096$ (`MAX_DENSE`); `transform_covariance_dense` evaluates {eq}`eq-cov`.

### LOS projection

`LosProjection` applies the projection of the geometry page per (epoch, pixel). Its matrix is
$M = \mathrm{diag}(\mathrm{vec}\,\text{mask})\,(I \otimes G)$ with $G_{pc} = \sigma g_{pc}$.

### Referencing

`ReferencePoint(r)` computes $y_{e,p} = x_{e,p} - x_{e,r}$ and `ReferenceEpoch(k)` computes
$y_{e,p} = x_{e,p} - x_{k,p}$. Per epoch the point operator is $I - \mathbf 1 e_r^\top$, followed by the mask
$\mathrm{diag}(\mathrm{vec}\,\text{out\_mask})$ with out_mask = in_mask and reference valid. The reference rows are exactly
zero, so the referenced value and the covariance diagonal there are exactly 0, and differences between pixels are
unchanged (invariant `reference_invariance`). A masked reference masks the whole epoch (point) or pixel history
(epoch).

### Multilooking and downsampling

With $B_q$ the set of pixels of block $q$ and $m_p$ the mask,

```{math}
:label: eq-blockmean
y_q = \sum_{p \in B_q} w_{qp}\, x_p, \qquad w_{qp} = \frac{m_p}{\sum_{p' \in B_q} m_{p'}} ,
```

so with no masked pixel $M = B / (\ell_y \ell_x)$ for $\ell_y \times \ell_x$ looks. A fully masked block is
masked with value exactly 0; the denominator is guarded with `jnp.where` so values and gradients stay finite.
`multilook` is the unmasked mean over the trailing two axes (real or complex input) and `multilook_matrix`
returns its dense operator. `Subsample` selects distinct static pixel indices; `ApplyMask` intersects masks.
Multilooking follows Bamler and Hartl (1998); the covariance rule {eq}`eq-cov` follows Lohman and Simons (2005).

### Sign conversion and concatenation

`ConvertSign` multiplies by $\sigma_a\sigma_b$. `ConcatEpochs` joins stacks on identical pixels along the epoch axis
and requires matching `los_sign` and `reference_pixel`, and strictly increasing epochs.

## Registry

`satobs.registry.ALL` is an explicit tuple of `ModelEntry` records (`geometry`, `stack_transform` or `function`),
each with `ModelMetadata`: key, references, AD modes, non-smooth points, claimed invariants, validity ranges and the
nine-key conventions dictionary (frame, LOS vector, LOS sign, look side, incidence, heading, angle units,
reference point, reference date). `registry.keys()` lists keys and `registry.select(ad_mode=..., invariant=...)`
filters. The invariant checks in `satobs.testing.invariants` are generated from this metadata.

The separate reference registry (`satobs.testing.provenance.reference`) returns a value only for VERIFIED entries
with a locator and quote, and raises `UnverifiedReference` otherwise.

## Assumptions and validity

- Masks are static booleans and never differentiated.
- `BlockMean` factors must divide the grid exactly; there is no quadtree downsampling yet.
- Pixels are on one grid and one CRS; no resampling between grids.

## AD modes

`LosProjection`, `ConvertSign`, `ConcatEpochs`, `ReferencePoint`, `ReferenceEpoch`, `ApplyMask`, `BlockMean`,
`Subsample` and `multilook` are linear in `values` for a fixed mask and declare `jvp`, `vjp` and `hvp` with no
non-smooth points. Provenance is static metadata and has no AD mode.

## Limitations

- `BlockMean` re-maps the reference pixel to the block that contains it; its value is not zero in general, so
  re-apply `ReferencePoint` after downsampling. `Subsample` maps it to its position in `indices` or -1 if dropped.
- Coherence is set to None by `BlockMean` and `Subsample`.
- Concrete-value checks (epoch order, pixel equality, coherence range) are skipped for traced arrays.
- No noise model is implemented, so no stack carries an uncertainty or a calibration level above `none`.

## References

- Lohman, R. B. and Simons, M. (2005), Geochem. Geophys. Geosyst. 6, doi:10.1029/2004GC000841. Data covariance and
  downsampling.
- Bamler, R. and Hartl, P. (1998), Inverse Problems 14, doi:10.1088/0266-5611/14/4/001. Multilooking.
- Hanssen, R. F. (2001), *Radar Interferometry*, Kluwer, doi:10.1007/0-306-47633-9.

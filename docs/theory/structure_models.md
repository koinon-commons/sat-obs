# Structure-scale models

Implemented in `satobs.forward.settlement`, `satobs.forward.thermal`, `satobs.forward.rigid_body` and
`satobs.forward.footprint`. These describe movement of a structure or its foundation rather than of the ground at
large. The worked chapter is {doc}`../book/forward_models/03_structures`. All three are deterministic closed forms
with AD modes `jvp`, `vjp`, `hvp` with respect to `params`.

## Terzaghi consolidation

`ConsolidatingFootprint`, `params = (s_inf, c_v, H_dr)`: final settlement of the compressible layer (m), coefficient
of consolidation (m$^2$/day) and drainage path length (m). The excess pore pressure solves
$\partial_t p_w = c_v\,\partial_z^2 p_w$ with $p_w(0, t) = 0$ at the drained surface, $\partial_z p_w(H_{dr}, t) = 0$ and
$p_w(z, 0) = p_0$. Separation of variables gives

```{math}
:label: eq-terzaghi
U(T_v) = 1 - \sum_{m=0}^{N-1} \frac{2}{M_m^2}\, e^{-M_m^2 T_v}, \qquad M_m = \frac{\pi(2m+1)}{2}, \qquad
T_v = \frac{c_v\,(t - t_0)}{H_{dr}^2},
```

and the vertical displacement is $u_u = -s_\infty\,U(T_v)$ for points inside the footprint, 0 elsewhere (the horizontal
components are exactly zero). Source: Terzaghi, *Theoretical Soil Mechanics* (1943), Art. 99 to 102 (registry key
`terzaghi_consolidation`). The derivation is in `tests/verification/forward/derivations/settlement.py`.

**Validity.** The series is truncated at $N$ terms (`N_TERMS = 8`). For $T_v > 0$ the tail is bounded by
$\tfrac{2}{M_N^2}\,e^{-M_N^2 T_v}/(1 - e^{-(M_{N+1}^2 - M_N^2) T_v})$, and `T_V_MIN` (about 0.0305) is the root of that
bound at the declared double-precision scale $10^{-12}$. The validity domain is $T_v \ge$ `T_V_MIN`; a short-time
form for smaller $T_v$ is not implemented. $t = t_0$ is the load onset, a one-sided kink.

## Thermal expansion of a deck

`ThermalDeck`, `params = (alpha, e_fix, n_fix)`. A deck whose axis has azimuth $\psi$ expands freely about a fixed
bearing:

```{math}
:label: eq-thermal
\mathbf u = \alpha\,\bigl(T(t) - T_\mathrm{ref}\bigr)\,\ell\;(\sin\psi,\ \cos\psi,\ 0), \qquad
\ell = (e - e_\mathrm{fix})\sin\psi + (n - n_\mathrm{fix})\cos\psi .
```

$T(t)$ is a piecewise-linear table (the knots are kinks in time, never in `params`). The coefficient $\alpha$ is an
explicit parameter with no default; the registry holds typical steel and concrete values (key
`thermal_expansion_steel_concrete`). The model is unrestrained and uniform in temperature; actual decks have bearings
that restrain and gradients through the section. References: EN 1991-1-5 and EN 1993-1-1 clause 3.2.6, as recorded in
the model metadata.

## Rigid body

`RigidFootprint`, `params = (t_e, t_n, t_u, om_e, om_n, om_u)`: translation and small rotation about a centre
$\mathbf c$,

```{math}
:label: eq-rigid
\mathbf u = \mathbf 1_\mathrm{footprint}(e, n)\;\bigl[\mathbf t + \boldsymbol\omega \times (\mathbf r - \mathbf c)\bigr],
```

zero outside the footprint, times a history factor. The rotation is linearized, so $\lVert\boldsymbol\omega\rVert_\infty$
above the small-rotation limit raises `ValueError`. The footprint indicator is not differentiable with respect to its
vertices.

## Footprint

`Footprint` is a fixed-capacity, simple, counter-clockwise polygon in east-north metres with a prefix mask of used
vertices. `from_polygon` validates eagerly (clockwise orientation, self-crossing, repeated or folded edges raise), and
`contains` is an even-odd crossing test with half-open boundary (lower and left edges in). It is plain data.

## Limitations

Each model is a single mechanism. None carries a noise term, a soil or structural model beyond its closed form, or a
finite-element response; they are meant as forward models whose parameters an estimator would fit.

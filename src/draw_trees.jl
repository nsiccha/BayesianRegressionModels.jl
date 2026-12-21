"""
    brm_output_tree(descriptor, constrained_draws, constrained_names; logical, role=nothing)

Label a logical output without copying its draws. Requires `using TreeArrays`.
Rows are draws; a vector of per-chain matrices adds an outer `:chain` axis.
`logical` may also be a discovered `BRMOutput`, for example a coefficient
carrier from `brm_outputs`. Coefficients use their descriptor labels;
observation outputs use their element positions. Scalar outputs have only
the `:draw` axis. Labels follow the supplied constrained-name order for these
single-axis outputs.

A categorical block's coefficients (component `:contrasts` or `:cell_means`)
use `:coefficient` labelled with the fitted levels they stand for: each
treatment contrast's non-reference level, or each cell mean's level. These are
the `nonreference_levels` of [`brm_population_effect_coordinates`](@ref) for
the block's `term`, with the same values and element types.

A formula term's vector and matrix parameters use axes that say what each
element is, labelled with the fitted values the model recorded for the term:

| carrier | axes | labels |
| --- | --- | --- |
| `mo(c)` / `mo1(c)` increments (`:simplex`) | `:step` | the fitted level each increment moves into: levels 2..K of `c` |
| `hsgp(x...)` weights (`:basis_weights`) and spectral densities | `:basis` | basis positions; for several axes the flat position, for a periodic basis a cosine and a sine per harmonic |
| `hsgp(x...)` length scales, one per input axis (`iso = false`, or the per-axis copy of an isotropic one) | `:input` | the axis columns, as `Symbol`s |
| spatial × periodic `hsgp(x..., t; periodic = t)` length scales (`rho`); their spatial copy (`rho_space`); spatial and periodic spectral weights | `:kernel`; `:input`; `:basis` | `[:space, :period]`; the spatial axis columns; positions |
| grouped `hsgp(x...; by = g)` standardized weights, their levels × basis block and the scaled weights (`beta_scaled`; with a hyper-predictor also the spectral densities, one row per level) | `:level × :basis` | the fitted levels of `g` × basis positions |
| `hsgp(x...; by = g, cor = multigroup(...))` standardized weights and their block, over the inducing grid every level shares | `:point × :basis` | grid point positions × basis positions |
| `multigroup` level weights interpolated from the grid (`beta_level`) and scaled weights | `:level × :basis` | the fitted levels of `g` × basis positions |
| grouped `hsgp` hyper-predictor level effects, per-level predictors and values (`log(sd(hsgp(x))) ~ 1 + (1 \\| g)`: `z_sigma`, `r_sigma`, `eta_sigma`, `sigma_vec`; likewise for `length_scale`) | `:level` | the fitted levels of `g` |
| `s(x)` / `t2(x, z)` fixed and penalized coefficients (`b_fixed`, `b_pen_raw`, `b_rr_raw`, …) | `:basis` | positions within the block |
| `s(x)` / `t2(x, z)` penalty scales (`sd_pen`) | `:penalty` | `s`: positions; `t2`: `[:rr, :rn, :nr]`, the blocks `sd(lp, t2(x, z), block)` addresses |
| `dar(t)` innovations (`:innovations`) | `:step` | the time each innovation moves the path into: `t[2:end]` |
| `rw(t)` innovations (`:innovations`) | `:step` | the sorted distinct times each innovation moves into: all but the first |
| `rw(t; sum_to_zero = true)` values (`:structured`, order 1) | `:step` | the sorted distinct times |
| `rw(t; order = 2, sum_to_zero = true)` basis (`:structured`) | `:basis` | positions: the mean, the slope, then second-difference coordinates |
| `cdar(t; by = g)` innovations (`:innovations`) | `:level × :step` | the fitted levels of `g` × the sorted distinct times |
| `car(area; ...)` per-area field (`:effects`) and BYM2 noise (`:unstructured`) | `:level` | the areas of the fitted graph, sorted |
| `car` ICAR field (`:structured`) | `:level` | the areas with neighbours, in the field's connected-component order |
| scaled ICAR island effects (`:unstructured`) | `:level` | the island areas, sorted |
| a term's per-row value (`s_x`, `hsgp_t`, `rw_mu_day`, a `mo` design column, …) | `:observation` | the rows of its linear predictor |

Single-axis term carriers follow the supplied constrained-name order, as
coefficients do. Matrix carriers use fitted coordinate order, as random-effect
carriers do. The innovations a replay adds for appended steps (`rw`, `cdar`)
are labelled when the replay's record holds those steps (an unfrozen
replay), and are empty in a fit. The levels a `cdar` resample replay redraws
are not recorded, so that carrier is labelled only while it is empty.

Random-effect carriers use the fitted `:level` labels and `(predictor,
coefficient)` addresses on `:margin`. Standardized draws and effects have
`:draw × :level × :margin` (omit `:margin` for a one-margin block), scales
have `:margin`, and Cholesky factors have `:margin × :margin2`. Stratified
scales and factors also carry `:stratum`. These carriers use fitted coordinate
order, independently of the supplied name order, with views into the input.

Per-row block contributions use `:observation`. Model-scope assignments also
inherit `:observation` through elementary pointwise arithmetic and functions
of row outputs and scalars, including chains of assignments. Vector length
alone does not establish row alignment.

Ragged predictions use flat `:observation` positions `1:N`, where `N` is
the total number of elements. Their aggregate log likelihood uses `1:G`
on its own `:observation` axis, one contribution per group, not per element.
The output's `segments` retains the inclusive group ends of the predictive
element axis; it does not partition the aggregate likelihood's `G` columns.

The returned backing aliases the input: treat both as read-only. Unknown
output-axis semantics are reported by name, never replaced by guessed labels.
"""
function brm_output_tree end

"""
    brm_ranef_tree(descriptor, constrained_draws, constrained_names; id=nothing, group=nothing)
    brm_ranef_tree(rk::RKBRMI, unconstrained_draws, names; id=nothing, group=nothing)
    brm_ranef_tree(entries::AbstractVector{<:NamedTuple})

Random-effect draws as a TreeArrays tree of block records. Each record has
`sd`, `cor`, `effects`, and, for level-correlated blocks, `level_cor`.
The axes are `:draw`, `:margin` and `:level`; correlation matrices distinguish
their second coordinate with `:margin2` / `:level2`. Margin coordinates are
`(predictor, coefficient)` records, and levels are the fitted group labels.
An outer `:block` axis identifies each binding and stratum. Per-chain input
adds `:chain`. Requires `using TreeArrays`.

RK reconstructs the values from named draws as in [`brm_ranef_draws`](@ref).
On Stan, stored effects and scales alias constrained draws. Derived correlations and
scales are computed once by the same extraction as `brm_ranef_draws`; adding
labels does not copy them. Treat the returned backing as read-only.
The last form labels existing `brm_ranef_draws` entries without recomputing.
"""
function brm_ranef_tree end

"""
    brm_predictive_tree(descriptor, unconstrained_draws; problem, seed)
    brm_predictive_tree(descriptor, predicted::NamedTuple)

A TreeArrays record of posterior-predictive responses, with a leading `:draw`
axis and descriptor-owned response coordinates. The second form labels the
arrays already returned by `brm_predictive_draws`, without copying or drawing
again. Per-chain matrix input retains chains separately. Requires TreeArrays.
Ragged responses use flat `:observation` positions `1:N`; group boundaries
remain available as `segments` on the descriptor's predictive output.
"""
function brm_predictive_tree end

"""
    brm_conditional_tree(model::Union{BRMDescriptor,RKBRMI}, unconstrained_draws, grid; kwargs...)
    brm_conditional_tree(result::NamedTuple)

Label `brm_conditional_draws` on `:draw × :grid`, retaining its result metadata
and replacing only `result.draws` with a TreeData over the same matrix. Grid
coordinates are records of the actual grid values (`focal` columns when
specified). Per-chain inputs add `:chain`. Requires `using TreeArrays`.
"""
function brm_conditional_tree end

"""
    rk_draw_tree(rk::RKBRMI, U, names)
    rk_draw_tree(values::NamedTuple)

The named values returned by `rk_draw_values` as a TreeArrays record of
per-name `:draw` trees. Like `rk_draw_values`, **columns** of `U` are draws.
Scalar values are stored directly; vector- and matrix-valued draws stay separate,
with their actual indices on `:element` or `:row` × `:column`, rather than being
stacked. A `@plate` output has
`:cell` below `:draw`, then `:element` for a vector cell or `:row` × `:column`
for a matrix cell. A vector of per-chain matrices adds `:chain`. Requires
`using TreeArrays`.
The second form labels an existing `rk_draw_values` result without querying
the model again or copying its values. It sees only shapes, so a nested value,
a plate output's cells included, raises an error there.
"""
function rk_draw_tree end

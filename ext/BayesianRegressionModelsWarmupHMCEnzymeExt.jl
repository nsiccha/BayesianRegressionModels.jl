module BayesianRegressionModelsWarmupHMCEnzymeExt

using BayesianRegressionModels
using Enzyme
using LogDensityProblems
using WarmupHMC

const AC_EXT = Base.get_extension(
    BayesianRegressionModels, :BayesianRegressionModelsWarmupHMCExt,
)

# BRM constructs indexed maps with chains=(). These pullbacks reverse only
# the pairs. A Markov chain adds its own transform and log Jacobian, so leave
# such maps to WarmupHMC (via _WalkProblem for joint plans).
const PairOnlyProblem{Pairs} = WarmupHMC.ReparametrizedProblem{
    WarmupHMC.IndexedReparametrization{Pairs,Tuple{}},
}
const FloatCentering = WarmupHMC.PartiallyCentered{Float64}
const OrdinaryPairs{N} = Vector{Pair{Int,WarmupHMC.Reparametrization{
    FloatCentering,FloatCentering,
    Tuple{AC_EXT.BRMAdaptiveCenteringArgument{:location,N},
          AC_EXT.BRMAdaptiveCenteringArgument{:log_scale,N}},
}}}

# This pullback differentiates the map as a function of the source `x`: term 2's
# location reads term 1's innovation `(u - c * m) / C11^c` from its source. It
# keeps the operation order of Enzyme's graph of WarmupHMC's per-pair map as it
# was while accessors read sampler values. From WarmupHMC 0.3.0 the generic path
# differentiates through the model point instead (term 1's compiled value, then
# its own map), the same derivative summed in another order: the two agree to
# rounding, a few entries one ulp apart, as the block-level pass below does.
# Enzyme 0.13.200 changed tanh's derivative from `seed / cosh(x)^2` to
# `(1 - tanh(x)^2) * seed`; the two are algebraically equal but not bit-equal.
const ENZYME_TANH_PULLBACK_FROM_PRIMAL = pkgversion(Enzyme) >= v"0.13.200"

# Whether a location of the plan reads another cell: a containing grouping's
# cell or cells (snag brm-zone-8-adapt-1b407672) or an `rw` walk's cells (snag
# adaptive-centrin-647119ba). The hand-written K <= 2 pass below does not cover
# those; it does cover a location's weighted read-only coordinates.
_small_plan_reads_cells(state) =
    !isempty(state.pair_containers) || !isempty(state.pair_walks) ||
    !isempty(state.pair_sums)

# The weighted read-only coordinates of pair `p`'s location: the factor levels,
# numeric population columns and sum-to-zero walk levels its level's rows pin
# (`AC_EXT._contained_location` for a pair that reads no other cell), summed in
# the accessor's order.
@inline function _small_plan_terms(x, state, p)
    acc = zero(eltype(x))
    for f in state.pair_factor_start[p]:state.pair_factor_start[p + 1] - 1
        acc += AC_EXT._factor_term(x, state, f)
    end
    acc
end

# Its pullback: `seed` is the adjoint of the location. An entry `w * x[j]` sends
# `w * seed` to `j`; a scaled entry `(w * exp(x[k])) * x[j]` also sends
# `(w * exp(x[k]) * x[j]) * seed` to its log-scale coordinate `k`.
@inline function _small_plan_terms_pullback!(gradient, x, state, p, seed)
    for f in state.pair_factor_start[p]:state.pair_factor_start[p + 1] - 1
        j = state.pair_factors[f]
        k = state.pair_factor_scales[f]
        w = state.pair_factor_weights[f]
        if k == 0
            gradient[j] += w * seed
        else
            scaled = w * exp(x[k])
            gradient[j] += scaled * seed
            gradient[k] += (scaled * x[j]) * seed
        end
    end
    nothing
end

# Differentiating the generic indexed loop still leaves one Enzyme rule call per
# accessor.  For BRM's scalar and intercept/slope blocks, run that same reverse
# pass directly. The innovation capacity N is 1 exactly when K <= 2.
# Wider ordinary blocks take the blockwise method below.
function LogDensityProblems.logdensity_and_gradient(
    problem::PairOnlyProblem{OrdinaryPairs{1}},
    x::AbstractVector,
)
    state = first(problem.reparametrizer.pairs).second.args[1].state
    # A location that reads another cell (a containing grouping's, a walk's) is
    # outside this hand-written pass. One that reads only weighted coordinates
    # stays in it: most models with a covariate have such locations, and the
    # generic path cost 0.59 ms per gradient against 0.21 ms here on 2,000
    # intercept cells at controls 0.5 (snag adaptive-centrin-647119ba).
    extended = state.extended
    extended && _small_plan_reads_cells(state) &&
        return invoke(LogDensityProblems.logdensity_and_gradient,
            Tuple{WarmupHMC.ReparametrizedProblem,AbstractVector}, problem, x)
    ljac, y = problem.reparametrizer(x)
    ld, model_gradient =
        LogDensityProblems.logdensity_and_gradient(problem.problem, y)
    gradient = zeros(eltype(model_gradient), length(model_gradient))
    T = eltype(x)
    # Pair construction is block-major, then group-major, then term-major.
    # Reverse that exact order, cache only values that the frozen forward graph
    # repeats identically, and retain its literal pullback operation order.
    for bi in Iterators.reverse(eachindex(state.blocks))
        block = state.blocks[bi]
        K = block.ranef.n_terms
        tau1 = exp(x[block.log_scales[1]])
        C11 = tau1 * one(T)
        # `log(C)` where `C` is a normal number, its log-space sum where `tau`
        # under- or overflows (`AC_EXT._log_cell_scale`); the pullback takes the
        # matching branch, `d log(tau) / d x = 1` and
        # `d log(stick) / d raw = -tanh(raw)`.
        log_C11 = AC_EXT._log_cell_scale(C11, x, block, 1, zero(T))
        exact1 = AC_EXT._normal_scale(C11)
        if K == 2
            raw_index = only(block.cholesky_free)
            scale2_index = block.log_scales[2]
            raw = x[raw_index]
            stick = one(T)
            corr = tanh(raw)
            L21 = stick * corr
            variance = one(T) - corr * corr
            root = sqrt(variance)
            stick *= root
            tau2 = exp(x[scale2_index])
            C21 = tau2 * L21
            C22 = tau2 * stick
            log_C22 = AC_EXT._log_cell_scale(C22, x, block, 2, zero(T))
            exact2 = AC_EXT._normal_scale(C22)
            tanh_pullback_factor = ENZYME_TANH_PULLBACK_FROM_PRIMAL ?
                one(T) - corr * corr : cosh(raw) * cosh(raw)
        end

        for group in block.ranef.n_groups:-1:1, term in K:-1:1
            pair_number = state.pair_lookup[bi][term, group]
            index, value = problem.reparametrizer.pairs[pair_number]
            source = value.source.c
            target = value.target.c
            model_seed = model_gradient[index]

            # A pair centred on a population coefficient adds it to its
            # location, and term 1's coefficient to term 2's innovation
            # (`AC_EXT._with_location`); a pair centred on 0 keeps the exact
            # arithmetic below.
            own_location = state.pair_location[pair_number]
            if term == 1
                location = zero(T)
                own_location == 0 || (location = location + x[own_location])
                extended && (location = location + _small_plan_terms(x, state, pair_number))
                log_scale = log_C11
            else
                first_pair = state.pair_lookup[bi][1, group]
                first_location = state.pair_location[first_pair]
                c = problem.reparametrizer.pairs[first_pair].second.source.c
                u = x[block.effects[1, group]]
                m = zero(T)
                first_location == 0 || (m = m + x[first_location])
                extended && (m = m + _small_plan_terms(x, state, first_pair))
                numerator = u - c * m
                denominator = C11^c
                innovation = numerator / denominator
                location = zero(T)
                location += C21 * innovation
                own_location == 0 || (location = location + x[own_location])
                extended && (location = location + _small_plan_terms(x, state, pair_number))
                log_scale = log_C22
            end

            delta = target - source
            local_ljac = log_scale * delta
            shifted = x[index] - source * location
            transport_scale = exp(local_ljac)

            dlocation = zero(T)
            dshifted = model_seed * transport_scale
            dtransport = model_seed * shifted
            dlocal_ljac = one(T)
            dlocal_ljac += dtransport * transport_scale
            dlog_scale = dlocal_ljac * delta
            dlocation += (-dshifted) * source
            dlocation += model_seed * target

            own_location == 0 || (gradient[own_location] += dlocation)
            extended && _small_plan_terms_pullback!(gradient, x, state, pair_number, dlocation)
            if term == 1
                if exact1
                    dC11 = dlog_scale / C11
                    dtau1 = dC11 * one(T)
                    gradient[block.log_scales[1]] += dtau1 * tau1
                else
                    gradient[block.log_scales[1]] += dlog_scale
                end
            else
                if exact2
                    dC22 = dlog_scale / C22
                    dtau2 = dC22 * stick
                    dstick = dC22 * tau2
                    droot = dstick * one(T)
                    dvariance = droot / (root * 2)
                    dproduct = -dvariance
                    dcorr = dproduct * corr
                    dcorr += dproduct * corr
                    draw = ENZYME_TANH_PULLBACK_FROM_PRIMAL ?
                        tanh_pullback_factor * dcorr : dcorr / tanh_pullback_factor
                    gradient[raw_index] += draw
                    gradient[scale2_index] += dtau2 * tau2
                else
                    gradient[raw_index] -= dlog_scale * corr
                    gradient[scale2_index] += dlog_scale
                end

                effect_index = block.effects[1, group]
                dproduct = dlocation
                dC21 = dproduct * innovation
                dinnovation = dproduct * C21
                dnumerator = dinnovation / denominator
                dtau2 = dC21 * L21
                dL21 = dC21 * tau2
                dcorr = dL21 * one(T)
                draw = ENZYME_TANH_PULLBACK_FROM_PRIMAL ?
                    tanh_pullback_factor * dcorr : dcorr / tanh_pullback_factor
                # `d innovation / d log(tau1) = -c * innovation`; Enzyme's
                # spelling where `C11` is a normal number, that form where
                # `tau1` underflowed and `C11^(c - 1)` is not finite.
                dscale1 = exact1 ? ((((dlocation * C21) * (numerator * -c)) *
                    C11^(c - one(c))) * tau1) /
                    (denominator * denominator) :
                    (dlocation * C21) * (-c * innovation)
                gradient[raw_index] += draw
                gradient[block.log_scales[1]] += dscale1
                gradient[scale2_index] += dtau2 * tau2
                gradient[effect_index] += dnumerator
                first_location == 0 ||
                    (gradient[first_location] += (-dnumerator) * c)
                extended && _small_plan_terms_pullback!(gradient, x, state, first_pair,
                                                        (-dnumerator) * c)
            end
            gradient[index] += dshifted
        end
    end
    for index in eachindex(gradient)
        index in state.effect_indices ||
            (gradient[index] += model_gradient[index])
    end
    ljac + ld, gradient
end

# ---- Wider plans: one reverse pass over the map, block by block -------------
#
# Above K<=2, WarmupHMC differentiates the plan pair by pair: each pair's two
# accessor calls go through Enzyme's generic reverse pass, which allocates its
# tape per call. On ArbeitsplatzAtlas atlas-16 (26,402 pairs, widest block 6)
# that was 23 MiB per gradient on the ordinary plan and 68 MiB when known-value
# blocks put it on the joint plan; with four chains on threads, Julia's GC then
# took 34-50 % of the wall time (snag warmuphmc-adapti-e35d58ad). The same
# map, written block by block with each row walked inline as `_block_location`
# walks it, reverses in one pass: 0.7 MiB there.
#
# It covers an ordinary plan wider than K<=2, and a joint plan whose cells are
# all random-effect pairs (no HSGP, HSGP level, total, S2Z or car cells) of
# Gaussian blocks.
# Every other plan keeps WarmupHMC's generic path. The log density is
# WarmupHMC's own transform; the gradient equals the generic one to rounding,
# not bitwise (the reverse pass sums the same terms in another order).
const JointPairs{N} = Vector{Pair{Int,WarmupHMC.Reparametrization{
    FloatCentering,FloatCentering,
    Tuple{AC_EXT.BRMJointAdaptiveCenteringArgument{:location,N},
          AC_EXT.BRMJointAdaptiveCenteringArgument{:log_scale,N}},
}}}

function LogDensityProblems.logdensity_and_gradient(
    problem::PairOnlyProblem{OrdinaryPairs{N}},
    x::AbstractVector,
) where {N}
    state = first(problem.reparametrizer.pairs).second.args[1].state
    _refresh_sources!(state.sources, state, problem.reparametrizer)
    _blockwise_logdensity_and_gradient(problem, state, x)
end

function LogDensityProblems.logdensity_and_gradient(
    problem::PairOnlyProblem{JointPairs{N}},
    x::AbstractVector,
) where {N}
    state = first(problem.reparametrizer.pairs).second.args[1].state
    if state.n_hsgp + state.n_level + state.n_scalar + state.n_car +
            length(state.cdar.sources) == 0 &&
            !any(AC_EXT._block_mixed, state.ranef.blocks)
        # Every pair is a random-effect pair here.
        _refresh_sources!(state.ranef.sources, state, problem.reparametrizer)
        return _blockwise_logdensity_and_gradient(problem, state.ranef, x)
    end
    invoke(LogDensityProblems.logdensity_and_gradient,
        Tuple{AC_EXT._WalkProblem,AbstractVector}, problem, x)
end

# The blockwise objective reads each pair's control from the state's flat
# `sources` (a read of the pairs inside the differentiated loop would be the
# Julia 1.10 GC hazard `_block_location` describes). The map itself takes the
# controls from the pairs, and nothing guarantees a `synchronize!` after every
# change of the pairs (a rejected centering update restores the old ones), so
# the state is brought in line with the pairs first: `sources[i]` is the
# control `_sync_sources!(state, ir)` wrote for pair `i`. Reads only, unless they
# differ.
function _refresh_sources!(sources, state, ir)
    for (i, (_, value)) in enumerate(ir.pairs)
        sources[i] == value.source.c || return AC_EXT._sync_sources!(state, ir)
    end
    ir
end

function _blockwise_logdensity_and_gradient(problem, state, x)
    ljac, y = problem.reparametrizer(x)
    ld, model_gradient =
        LogDensityProblems.logdensity_and_gradient(problem.problem, y)
    position = convert(Vector{Float64}, x)
    gradient = zeros(Float64, length(position))
    _blockwise_gradient!(gradient, position, state, model_gradient)
    for index in eachindex(gradient)
        index in state.effect_indices ||
            (gradient[index] += model_gradient[index])
    end
    ljac + ld, gradient
end

# `sum(seed[i] * y[i]) + log|J|` over the plan's pairs, `y` the map of each pair
# in WarmupHMC's per-pair spelling (`warmuphmc-use` §5c) as a function of the
# SOURCE `x`: an earlier margin's innovation is recovered from its source,
# `(u - c * loc) / s^c`, the number `_block_location` reads off its model value.
# Only flat arrays and an `NTuple{N}` of innovations are read inside the loops,
# the Julia 1.10 rule `_block_location` states.
function _blockwise_objective(x, state, seed, blocks=eachindex(state.blocks),
                              reader=AC_EXT._ConstantCentering())
    acc = zero(eltype(x))
    for bi in blocks
        acc += _blockwise_objective(x, state, bi, seed, reader)
    end
    acc
end

# The objective's gradient into `gradient`, at `seed` (the model gradient).
# Population blocks (one cell each, first in block order) take their own loop,
# `_population_objective`: through the per-block loops below each of them cost
# about 10 µs of reverse-pass overhead, on the reporter-shaped model of snag
# adaptive-centrin-fe1c24fa (22 population slopes) most of the gradient. A
# location that reads a population cell (`location_cells`) reads its model
# value, a function of the cell's source and scale, which rebuilt inside every
# read made that model's pass about 13 times slower (`AC_EXT._PopulationValues`).
# It is then built once and the pass is split by the chain rule: the readers
# (every other block) are differentiated with the values as a `Duplicated`
# input, and each value's adjoint joins the seed of its own population cell,
# differentiated last. Each split is the single pass's gradient to rounding.
function _blockwise_gradient!(gradient, position, state, seed)
    npop = AC_EXT._population_block_count(state)
    if npop == 0
        Enzyme.autodiff(Enzyme.Reverse, _blockwise_objective, Enzyme.Active,
            Enzyme.Duplicated(position, gradient), Enzyme.Const(state),
            Enzyme.Const(seed))
    elseif isempty(state.location_cells)
        Enzyme.autodiff(Enzyme.Reverse, _blockwise_split, Enzyme.Active,
            Enzyme.Duplicated(position, gradient), Enzyme.Const(state),
            Enzyme.Const(seed), Enzyme.Const(npop))
    else
        values = AC_EXT._population_values!(zeros(length(state.location_cells)),
            position, position, state, AC_EXT._ConstantCentering())
        adjoint = zeros(length(values))
        Enzyme.autodiff(Enzyme.Reverse, _blockwise_readers, Enzyme.Active,
            Enzyme.Duplicated(position, gradient), Enzyme.Const(state),
            Enzyme.Const(seed), Enzyme.Duplicated(values, adjoint), Enzyme.Const(npop))
        population_seed = copy(seed)
        for j in eachindex(state.location_cells)
            state.location_cells[j] == 0 || (population_seed[j] += adjoint[j])
        end
        Enzyme.autodiff(Enzyme.Reverse, _population_objective, Enzyme.Active,
            Enzyme.Duplicated(position, gradient), Enzyme.Const(state),
            Enzyme.Const(population_seed), Enzyme.Const(npop))
    end
    gradient
end

# Every block, the `npop` population blocks in their own loop.
_blockwise_split(x, state, seed, npop) =
    _population_objective(x, state, seed, npop) +
    _blockwise_objective(x, state, seed, npop + 1:length(state.blocks))

# Every block after the `npop` population blocks, reading the population cells'
# model values from `values`.
_blockwise_readers(x, state, seed, values, npop) =
    _blockwise_objective(x, state, seed, npop + 1:length(state.blocks),
        AC_EXT._PopulationValues(values, AC_EXT._ConstantCentering()))

# The first `npop` blocks, population blocks of one cell each: the per-block
# objective below at `K = 1` and one level, operation for operation (its stick
# is one and its conditional mean zero), in one loop.
function _population_objective(x, state, seed, npop)
    T = eltype(x)
    acc = zero(T)
    for bi in 1:npop
        block = state.blocks[bi]
        t = block.target_c
        p = state.pair_lookup[bi][1, 1]
        s = AC_EXT._block_tau(x, block, 1) * one(T)
        c = state.sources[p]
        index = block.effects[1, 1]
        u = x[index]
        loc = AC_EXT._source_location(zero(T), x, x, state, p)
        log_scale = AC_EXT._log_cell_scale(s, x, block, 1, zero(T))
        acc += seed[index] * (t * loc + (u - c * loc) * exp(log_scale * (t - c)))
        acc += log_scale * (t - c)
    end
    acc
end

function _blockwise_objective(x, state::AC_EXT._BRMRanefCenteringState{N}, bi::Integer,
                              seed, reader=AC_EXT._ConstantCentering()) where {N}
    T = eltype(x)
    block = state.blocks[bi]
    K = block.ranef.n_terms
    t = block.target_c
    lookup = state.pair_lookup[bi]
    acc = zero(T)
    for g in 1:block.ranef.n_groups
        innovations = ntuple(_ -> zero(T), Val(N))
        for j in 1:K
            tau = AC_EXT._block_tau(x, block, j)
            stick = one(T)
            offset = (j - 1) * (j - 2) ÷ 2
            m = zero(T)
            for l in 1:j-1
                z = AC_EXT._block_cpc(x, block, offset + l)
                m += (tau * (stick * z)) * innovations[l]
                stick *= sqrt(one(T) - z * z)
            end
            s = tau * stick
            c = state.sources[lookup[j, g]]
            index = block.effects[j, g]
            u = x[index]
            # The pair's source-frame location (`AC_EXT._source_location`).
            loc = AC_EXT._source_location(m, x, x, state, lookup[j, g], reader)
            j < K && (innovations = Base.setindex(innovations, (u - c * loc) / s^c, j))
            log_scale = AC_EXT._log_cell_scale(s, x, block, j, zero(T))
            acc += seed[index] * (t * loc + (u - c * loc) * exp(log_scale * (t - c)))
            acc += log_scale * (t - c)
        end
    end
    acc
end

end

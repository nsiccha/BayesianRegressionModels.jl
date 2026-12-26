# Concurrent reverse-mode gradients through the adaptive-centering
# reparametrizers, the learned-order wrapper included. On Julia 1.10, Enzyme's
# reverse pass corrupts Julia's GC once another thread collects while a
# differentiated accessor allocates a heap work vector, reads a struct holding
# vectors inside its row loop, reaches two
# `_block_location` instantiations (see `_block_location` in
# BayesianRegressionModelsWarmupHMCExt), or passes a car cell to an outlined
# call (see `BRM._CARAdaptiveCell`). Completion and multi-chain workers do
# exactly that; `threaded_gradient_stress.jl` runs the stress in a child Julia.
#
#     julia --project=test test/adaptive_centering_threads.jl
#
# Synthetic toy blocks only; no compiled Stan model is involved.
include(joinpath(@__DIR__, "fitting_packages.jl"))
using BayesianRegressionModels, WarmupHMC, Enzyme, LogDensityProblems, Random, LinearAlgebra
using DifferentiationInterface: AutoEnzyme
include("threaded_gradient_stress.jl")

const BRM = BayesianRegressionModels
const AC_EXT = Base.get_extension(BRM, :BayesianRegressionModelsWarmupHMCExt)
const _GRADIENTS_PER_WORKER = 40_000

struct _StdNormal
    d::Int
end
LogDensityProblems.dimension(p::_StdNormal) = p.d
LogDensityProblems.capabilities(::Type{_StdNormal}) = LogDensityProblems.LogDensityOrder{1}()
LogDensityProblems.logdensity(::_StdNormal, y) = -sum(abs2, y) / 2
LogDensityProblems.logdensity_and_gradient(::_StdNormal, y) =
    (-sum(abs2, y) / 2, -collect(y))

# Correlated block `K x G` at `offset`: log-scales, then Cholesky factors, then
# effects; returns the block and the next free coordinate.
function _synthetic_block(name, K, G, offset)
    nchol = K * (K - 1) ÷ 2
    ranef = BRM.RanefBlock(name, :correlated, :g, nothing, nothing, collect(1:G),
                           K, G, Symbol(:z_, name), true, false)
    block = BRM.AdaptiveCenteringBlock(ranef, 0.0,
        reshape(collect(offset + K + nchol .+ (1:K*G)), K, G),
        collect(offset + K .+ (1:nchol)), collect(offset .+ (1:K)))
    block, offset + K + nchol + K * G
end

function _ordinary_blocks(offset=0)
    wide, offset = _synthetic_block(:r_wide, 7, 10, offset)
    narrow, offset = _synthetic_block(:r_narrow, 3, 10, offset)
    [wide, narrow], offset
end

function _with_controls(state, ir, d)
    controls = rand(Xoshiro(1), length(ir.pairs))
    ir.pairs .= map(ir.pairs, controls) do (idx, value), c
        idx => WarmupHMC.Reparametrization(
            value.target, WarmupHMC.PartiallyCentered(c), value.args...)
    end
    AC_EXT._sync_sources!(state, ir)
    WarmupHMC.ReparametrizedProblem(ir, _StdNormal(d), AutoEnzyme()), d
end

# The learned-order wrapper's controls also fix every group's triangular order;
# random controls permute most groups.
function _with_controls(_, ir::AC_EXT.BRMOrderedCenteringReparametrization, d)
    controls = rand(Xoshiro(1), length(WarmupHMC.reparam_controls(ir)))
    WarmupHMC.restore_reparam_controls!(ir, controls)
    WarmupHMC.ReparametrizedProblem(ir, _StdNormal(d), AutoEnzyme()), d
end

function _ordinary_problem()
    blocks, d = _ordinary_blocks()
    _with_controls(AC_EXT._adaptive_centering_reparametrizer(blocks)..., d)
end

# Ordinary + R2D2 + squared-exponential HSGP cells in one joint wrapper. Every
# R2D2 term's log-scale carries a linear, a unit-interval and a simplex atom.
# `scalar=true` appends twelve total/S2Z cells sharing three log-scales;
# `learned=true` builds the `ranef_order=:learned` wrapper over the same cells;
# `student_t=true` makes the R2D2 block a Student-t block, each level's factor
# scaled by `sqrt(w[g])` read from its weight coordinate `log w[g]`.
function _joint_problem(; scalar=false, learned=false, student_t=false)
    blocks, o = _ordinary_blocks()
    K, G = 3, 10
    reference, r2, simplex = o + 1, o + 2, collect(o + 3:o + 5)
    cholesky = collect(o + 6:o + 5 + K * (K - 1) ÷ 2)
    effects = reshape(collect(last(cholesky) .+ (1:K*G)), K, G)
    scales = [BRM._AdaptiveLogScale(0.0, [(1.0, reference)], [(0.5, 0.5, r2)],
                  [BRM._AdaptiveSimplexLog(0.5, simplex, k)]) for k in 1:K]
    ranef = BRM.RanefBlock(:r_r2d2, :correlated, :g, nothing, nothing, collect(1:G),
                           K, G, :z_r2d2, true, false)
    o = last(effects)
    mixing = student_t ? collect(o .+ (1:G)) : Int[]
    o += length(mixing)
    r2d2 = BRM.R2D2AdaptiveCenteringBlock(ranef, 0.0, effects, cholesky, scales; mixing)
    M = 12
    hsgp = BRM._HSGPAdaptiveCenteringBlock(:hsgp, :gp_x, zeros(M), collect(o .+ (1:M)),
        [o + M + 1], [0.0], [Inf], o + M + 2, 0.0, Inf,
        reshape([(pi * j / 8)^2 for j in 1:M], M, 1), Float64[])
    d = o + M + 2
    n = scalar ? 12 : 0
    cells = (; indices=collect(d .+ (1:n)), scales=d + n .+ mod1.(1:n, 3),
               locations=collect(range(-1, 1; length=12))[1:n], targets=zeros(n))
    build = learned ? AC_EXT._adaptive_ordered_centering_reparametrizer :
        AC_EXT._adaptive_joint_centering_reparametrizer
    _with_controls(build(blocks, [hsgp], [r2d2], cells)..., d + (scalar ? n + 3 : 0))
end

# A joint plan of derived-scale random-effect cells alone takes the WarmupHMC/Enzyme
# extension's block-level reverse pass (`_blockwise_objective`) rather than the
# generic per-pair path the HSGP-carrying joint cases above take.
function _blockwise_derived_problem()
    K, G = 7, 10
    reference, r2, simplex = 1, 2, collect(3:K + 1)
    cholesky = collect(K + 2:K + 1 + K * (K - 1) ÷ 2)
    effects = reshape(collect(last(cholesky) .+ (1:K*G)), K, G)
    scales = [BRM._AdaptiveLogScale(0.0, [(1.0, reference)], [(0.5, 0.5, r2)],
                  [BRM._AdaptiveSimplexLog(0.5, simplex, k)]) for k in 1:K]
    ranef = BRM.RanefBlock(:r_r2d2, :correlated, :g, nothing, nothing, collect(1:G),
                           K, G, :z_r2d2, true, false)
    r2d2 = BRM.R2D2AdaptiveCenteringBlock(ranef, 0.0, effects, cholesky, scales)
    _with_controls(AC_EXT._adaptive_joint_centering_reparametrizer(
        BRM.AdaptiveCenteringBlock[], BRM._HSGPAdaptiveCenteringBlock[], [r2d2])...,
        last(effects))
end

function _s2z_problem()
    J, K = 8, 6
    contrasts = reshape(collect(1:(J - 1) * K), J - 1, K)
    scales = collect((J - 1) * K .+ (1:K))
    rng = Xoshiro(2)
    s2z = AC_EXT.BRMS2ZMapReparametrization([AC_EXT.BRMS2ZMapBlock(contrasts, scales)],
        [rand(rng, J, K)], [rand(rng, J, K)], 1)
    WarmupHMC.ReparametrizedProblem(s2z, _StdNormal(last(scales)), AutoEnzyme()), last(scales)
end

# HSGP-only wrapper: a two-axis squared-exponential block and a periodic block.
function _hsgp_problem()
    M = 10
    se = BRM._HSGPAdaptiveCenteringBlock(:mu, :gp_x, zeros(M), collect(1:M),
        [M + 1, M + 2], [0.0, 0.0], [Inf, Inf], M + 3, 0.0, Inf,
        hcat([(pi * j / 8)^2 for j in 1:M], [(pi * j / 6)^2 for j in 1:M]), Float64[])
    o = M + 3
    periodic = BRM._HSGPAdaptiveCenteringBlock(:sigma, :gp_t, fill(0.5, 2M),
        collect(o .+ (1:2M)), [o + 2M + 1], [0.0], [Inf], o + 2M + 2, 0.0, Inf,
        zeros(0, 0), vcat(1.0:M, 1.0:M))
    _with_controls(AC_EXT._adaptive_hsgp_centering_reparametrizer([se, periodic])...,
        o + 2M + 2)
end

# cdar walk cells: 4 groups x 6 steps, bounded persistence.
function _cdar_problem()
    P, W = 4, 6
    block = BRM._CDARAdaptiveCenteringBlock(:mu, :cdar_t, P, W, collect(1:P*W),
        P * W + 1, 0.0, Inf, P * W + 2, 0.0, 1.0, [1.0, 1.5, 0.7, 1.2])
    _with_controls(AC_EXT._adaptive_cdar_centering_reparametrizer([block])..., P * W + 2)
end

# Areal car cells: a BYM2 field over 7 areas (two components and an island;
# its `theta` cells read the intercept and their area's `phi` coordinate), an
# ICAR field, and a scaled ICAR field over 4 areas with an island (its `phi`
# cells scaled by `1 / sqrt(s_c)`, its island's `theta` cell reading the intercept).
# `offset` shifts every coordinate past another family's.
function _car_blocks(offset=0)
    struct_idx = [1, 2, 3, 0, 4, 5, 6]
    bym2 = BRM._CARAdaptiveCenteringBlock(:mu, :car_mu_area, true, false,
        offset .+ collect(1:6), offset .+ collect(7:13), struct_idx, [1, 2, 3, 5, 6, 7],
        Int[], log.([1.4, 1.4, 1.4, 4.0, 4.0, 4.0]), offset + 14, 0.0, Inf, offset + 15,
        0.0, 1.0, offset + 22, collect(Any, 1:7))
    icar = BRM._CARAdaptiveCenteringBlock(:sigma, :car_sigma_area, false, false,
        offset .+ collect(16:20), Int[], [1, 2, 3, 4, 5], [1, 2, 3, 4, 5], Int[], zeros(5),
        offset + 21, 0.0, Inf, 0, 0.0, 1.0, 0, collect(Any, 1:5))
    scaled = BRM._CARAdaptiveCenteringBlock(:nu, :car_nu_area, false, true,
        offset .+ collect(23:25), [offset + 26], [1, 0, 2, 3], [1, 3, 4], [2],
        log.([2.5, 2.5, 2.5]), offset + 27, 0.0, Inf, 0, 0.0, 1.0, offset + 22,
        collect(Any, 1:4))
    [bym2, icar, scaled], offset + 27
end

function _car_problem()
    blocks, d = _car_blocks()
    _with_controls(AC_EXT._adaptive_car_centering_reparametrizer(blocks)..., d)
end

# Car cells after ordinary, R2D2, HSGP and scalar cells in the joint wrapper.
function _joint_car_problem(; learned=false)
    blocks, o = _ordinary_blocks()
    M = 12
    hsgp = BRM._HSGPAdaptiveCenteringBlock(:hsgp, :gp_x, zeros(M), collect(o .+ (1:M)),
        [o + M + 1], [0.0], [Inf], o + M + 2, 0.0, Inf,
        reshape([(pi * j / 8)^2 for j in 1:M], M, 1), Float64[])
    d = o + M + 2
    n = 12
    cells = (; indices=collect(d .+ (1:n)), scales=d + n .+ mod1.(1:n, 3),
               locations=collect(range(-1, 1; length=n)), targets=zeros(n))
    car, d = _car_blocks(d + n + 3)
    build = learned ? AC_EXT._adaptive_ordered_centering_reparametrizer :
        AC_EXT._adaptive_joint_centering_reparametrizer
    _with_controls(build(blocks, [hsgp], BRM.R2D2AdaptiveCenteringBlock[], cells, car)...,
                   d)
end

# cdar walk cells after ordinary, HSGP and car cells in the joint wrapper (the
# dispatcher refuses walks beside total/S2Z cells, so there are none here).
function _joint_cdar_problem(; learned=false)
    blocks, o = _ordinary_blocks()
    M = 12
    hsgp = BRM._HSGPAdaptiveCenteringBlock(:hsgp, :gp_x, zeros(M), collect(o .+ (1:M)),
        [o + M + 1], [0.0], [Inf], o + M + 2, 0.0, Inf,
        reshape([(pi * j / 8)^2 for j in 1:M], M, 1), Float64[])
    car, d = _car_blocks(o + M + 2)
    P, W = 4, 6
    walk = BRM._CDARAdaptiveCenteringBlock(:mu, :cdar_t, P, W, collect(d .+ (1:P*W)),
        d + P * W + 1, 0.0, Inf, d + P * W + 2, 0.0, 1.0, [1.0, 1.5, 0.7, 1.2])
    build = learned ? AC_EXT._adaptive_ordered_centering_reparametrizer :
        AC_EXT._adaptive_joint_centering_reparametrizer
    _with_controls(build(blocks, [hsgp], BRM.R2D2AdaptiveCenteringBlock[],
                         AC_EXT._NO_SCALAR_CELLS, car; cdar_blocks=[walk])...,
                   d + P * W + 2)
end

# Grouped HSGP level cells (`BRM._HSGPLevelAdaptiveCenteringBlock`) after
# ordinary and HSGP cells in the joint wrapper: a sampled level correlation
# over four levels with per-level amplitudes (`intercept + sd * z[g]`), and a
# known correlation over three levels with per-level, floored length scales.
function _level_blocks(offset)
    o = offset
    G, B = 4, 6
    effects = reshape(collect(o .+ (1:G*B)), G, B)
    o += G * B
    free = collect(o .+ (1:G * (G - 1) ÷ 2))
    o = last(free)
    sigma = BRM._HSGPLevelScale(true, Int[], Float64[], Float64[], o + 1, o + 2, 0.0,
                                Inf, collect(o + 3:o + 2 + G))
    o += 2 + G
    rho = BRM._HSGPLevelScale(false, [o + 1], [0.1], [Inf], 0, 0, 0.0, Inf, Int[])
    o += 1
    sampled = BRM._HSGPLevelAdaptiveCenteringBlock(:mu, :gp_xy, :g, collect(Any, 1:G),
        effects, :parameter, free, Float64[], sigma, rho, 0.0,
        hcat([(pi * j / 8)^2 for j in 1:B], [(pi * j / 5)^2 for j in 1:B]))
    G, B = 3, 5
    effects = reshape(collect(o .+ (1:G*B)), G, B)
    o += G * B
    L = cholesky([1.0 0.5 0.2; 0.5 1.0 0.3; 0.2 0.3 1.0]).L
    sigma = BRM._HSGPLevelScale(false, [o + 1], [0.0], [Inf], 0, 0, 0.0, Inf, Int[])
    o += 1
    rho = BRM._HSGPLevelScale(true, Int[], Float64[], Float64[], o + 1, o + 2, 0.0,
                              Inf, collect(o + 3:o + 2 + G))
    o += 2 + G
    known = BRM._HSGPLevelAdaptiveCenteringBlock(:mu, :gp_t, :h, collect(Any, 1:G),
        effects, :data, Int[], BRM._adaptive_cholesky_cpc(Matrix(L)), sigma, rho, 0.3,
        reshape([(pi * j / 6)^2 for j in 1:B], B, 1))
    [sampled, known], o
end

function _joint_level_problem(; learned=false)
    blocks, o = _ordinary_blocks()
    M = 12
    hsgp = BRM._HSGPAdaptiveCenteringBlock(:hsgp, :gp_x, zeros(M), collect(o .+ (1:M)),
        [o + M + 1], [0.0], [Inf], o + M + 2, 0.0, Inf,
        reshape([(pi * j / 8)^2 for j in 1:M], M, 1), Float64[])
    level, d = _level_blocks(o + M + 2)
    build = learned ? AC_EXT._adaptive_ordered_centering_reparametrizer :
        AC_EXT._adaptive_joint_centering_reparametrizer
    _with_controls(build(blocks, [hsgp]; level_blocks=level)..., d)
end

# Located cells (snag adaptive-centrin-647119ba): the units of a correlated
# `2 x 9` block read a matched coefficient, weighted factor coordinates (one of
# them scaled by a log-scale coordinate, as a sum-to-zero walk's level), a
# containing band cell and the cells of an `rw` walk, which come first. Its
# accessors read the state's flat weight, scale and walk vectors inside the
# differentiated row loop. `joint=true` puts the same cells in the joint
# wrapper beside an HSGP, `learned=true` in the learned-order wrapper.
function _located_problem(; joint=false, learned=false)
    population = 5                       # coordinates 1:5, read by locations only
    sigma, path = population + 1, collect(population + 1 .+ (1:4))
    walk = BRM._adaptive_walk_block(:rw_t, :t, collect(1:5), path, sigma)
    band, o = _synthetic_block(:r_band, 1, 3, last(path))
    unit, o = _synthetic_block(:r_unit, 2, 9, o)
    K, G = 2, 9
    factors = [k == 1 ? [3, 4] : [3] for k in 1:K, g in 1:G]
    weights = [k == 1 ? [1.0, 0.3 + 0.1g] : [-0.2] for k in 1:K, g in 1:G]
    scales = [k == 1 ? [0, 5] : [0] for k in 1:K, g in 1:G]
    containers = [k == 1 ? Tuple{Any,Int,Int}[(band, 1, mod1(g, 3))] :
                  Tuple{Any,Int,Int}[] for k in 1:K, g in 1:G]
    walks = [k == 1 ? Tuple{Any,Int,Float64}[(walk, t, 1.0) for t in 1:mod(g, 5)] :
             Tuple{Any,Int,Float64}[(walk, 1, 0.5)] for k in 1:K, g in 1:G]
    # Weighted sums of other bands' cells, as inside the head level of a split
    # containing grouping.
    sums = [k == 1 && g > 6 ? Tuple{Any,Int,Float64}[(band, mod1(g + 1, 3), 0.4)] :
            Tuple{Any,Int,Float64}[] for k in 1:K, g in 1:G]
    locations = IdDict{Any,BRM._AdaptiveRanefLocations}(unit =>
        BRM._AdaptiveRanefLocations([1, 2], factors, containers, weights, scales, walks,
                                    sums))
    blocks = [walk, band, unit]
    joint || learned || return _with_controls(
        AC_EXT._adaptive_centering_reparametrizer(blocks, locations)..., o)
    M = 12
    hsgp = BRM._HSGPAdaptiveCenteringBlock(:hsgp, :gp_x, zeros(M), collect(o .+ (1:M)),
        [o + M + 1], [0.0], [Inf], o + M + 2, 0.0, Inf,
        reshape([(pi * j / 8)^2 for j in 1:M], M, 1), Float64[])
    build = learned ? AC_EXT._adaptive_ordered_centering_reparametrizer :
        AC_EXT._adaptive_joint_centering_reparametrizer
    _with_controls(build(blocks, [hsgp]; locations)..., o + M + 2)
end

# Both ordinary blocks with the mean of their effects as a coordinate of its own:
# the fixed map around the same cells. The last coordinates are the coefficients.
function _block_means_problem()
    blocks, d = _ordinary_blocks()
    means = [begin
        G = size(block.effects, 2)
        BRM._AdaptiveBlockMeans(block, collect(1:G), block.effects,
            [BRM._AdaptiveMeanShift(k, d + k, collect(1.0:G) ./ sum(1:G)) for k in 1:2])
    end for block in blocks]
    problem, d = _with_controls(AC_EXT._adaptive_centering_reparametrizer(blocks)..., d + 2)
    AC_EXT._with_block_means(problem, means), d
end

# Scalar total / S2Z cells: twelve cells sharing three log-scale coordinates.
function _scalar_problem()
    n = 12
    _with_controls(AC_EXT._scalar_centering_reparametrizer(collect(1:n),
        n .+ mod1.(1:n, 3), collect(range(-1, 1; length=n)), zeros(n))..., n + 3)
end

const _CASES = ("ordinary" => _ordinary_problem, "joint" => _joint_problem,
                "blockwise_derived" => _blockwise_derived_problem,
                "joint_scalar" => () -> _joint_problem(; scalar=true),
                "learned_order" => () -> _joint_problem(; scalar=true, learned=true),
                "joint_student_t" => () -> _joint_problem(; scalar=true, student_t=true),
                "learned_order_student_t" =>
                    () -> _joint_problem(; scalar=true, learned=true, student_t=true),
                "s2z" => _s2z_problem, "hsgp" => _hsgp_problem,
                "cdar" => _cdar_problem, "scalar" => _scalar_problem,
                "car" => _car_problem, "joint_car" => _joint_car_problem,
                "learned_order_car" => () -> _joint_car_problem(; learned=true),
                "joint_cdar" => _joint_cdar_problem,
                "learned_order_cdar" => () -> _joint_cdar_problem(; learned=true),
                "joint_hsgp_levels" => _joint_level_problem,
                "learned_order_hsgp_levels" => () -> _joint_level_problem(; learned=true),
                "located" => _located_problem,
                "joint_located" => () -> _located_problem(; joint=true),
                "learned_order_located" => () -> _located_problem(; learned=true),
                "block_means" => _block_means_problem)

run_threaded_gradient_gate(@__FILE__, _CASES, _GRADIENTS_PER_WORKER)

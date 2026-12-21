# Exercise the actual optimizer source with a tiny analytic target. The three
# empty model types stand in only for unrelated public-method signatures, so
# this arithmetic test needs no model lowering or external dependency setup.
module SVIArithmetic
include(joinpath(@__DIR__, "fitting_packages.jl"))
using Random, LinearAlgebra, Statistics
include(joinpath(@__DIR__, "svi_arithmetic_imports.jl"))
struct BRMI end
struct RKBRMI end
struct BRMNLMEModel end
include(joinpath(@__DIR__, "..", "src", "nlme_selection.jl"))
include(joinpath(@__DIR__, "..", "src", "nlme_svi.jl"))
# The iteration reads the sd bound (a stopgap); a target without `sd_prior` has none.
include(joinpath(@__DIR__, "..", "src", "nlme_svi_sd_bound.jl"))
include(joinpath(@__DIR__, "..", "src", "nlme_svi_fields.jl"))
include(joinpath(@__DIR__, "..", "src", "nlme_svi_field_centering.jl"))
include(joinpath(@__DIR__, "..", "src", "nlme_svi_unit_streaming.jl"))

struct QuadraticUnits
    globals::Vector{Int}
    units::Vector{Vector{Int}}
    plan::NamedTuple
    plans::Vector{NamedTuple}
    work::Vector{Nothing}
    calls::Vector{Int}
    precision::Vector{Float64}
    center::Vector{Float64}
end

QuadraticUnits(globals, units, plan, calls, precision, center) =
    QuadraticUnits(globals, units, plan, [plan], [nothing], calls, precision, center)
include("svi_arithmetic_support.jl")

_brm_svi_global_term(::QuadraticUnits, g) = (-sum(abs2, g) / 2, -g)
function _brm_svi_unit_term!(gg, gz, t::QuadraticUnits, i, g, z, plan, work)
    t.calls[i] += 1
    gg .= -t.precision[i] .* (g .- t.center[i])
    fill!(gz, 0.0)
    -t.precision[i] * sum(abs2, g .- t.center[i]) / 2
end
_brm_throw_if_interrupted(::Nothing) = nothing
_brm_update_progress!(::Nothing, message) = nothing

# Unit normals centered at 1, away from the zero-mean start, whose last gradient
# entry can be made non-finite.
struct PoisonableUnits
    globals::Vector{Int}
    units::Vector{Vector{Int}}
    plan::NamedTuple
    plans::Vector{NamedTuple}
    work::Vector{Nothing}
    m::NamedTuple
    poisoned::Bool
end

_brm_svi_global_term(::PoisonableUnits, g) = (-sum(abs2, g) / 2, -g)
function _brm_svi_unit_term!(gg, gz, t::PoisonableUnits, i, g, z, plan, work)
    fill!(gg, 0.0)
    gz .= 1 .- z
    t.poisoned && (gz[end] = NaN)
    -sum(abs2, z .- 1) / 2
end

# Unit normals whose term is NaN once the unit's second coordinate leaves
# (`lower`, `threshold`), and a global term that is NaN above 2: a failure carried
# by one coordinate, which a swap probe can name. `sd_prior` and `prior_mean` are the
# global prior's Gaussian projection, as a model target keeps them.
struct ThresholdUnits
    globals::Vector{Int}
    units::Vector{Vector{Int}}
    plan::NamedTuple
    plans::Vector{NamedTuple}
    work::Vector{Nothing}
    m::NamedTuple
    threshold::Float64
    lower::Float64
    sd_prior::Vector{Float64}
    prior_mean::Vector{Float64}
end

_brm_svi_global_term(::ThresholdUnits, g) = g[1] > 2 ? (NaN, [NaN]) : (-sum(abs2, g) / 2, -g)
function _brm_svi_unit_term!(gg, gz, t::ThresholdUnits, i, g, z, plan, work)
    fill!(gg, 0.0)
    gz .= 1 .- z
    (z[2] > t.threshold || z[2] < t.lower) && return NaN
    -sum(abs2, z .- 1) / 2
end
end

using Test, Random, LinearAlgebra
const S = SVIArithmetic

# BRMSVINonfiniteError's own test (test/nlme_svi.jl) reaches dense factors under
# uniform batches. This covers the other local family and sampler: a structured
# factor's optimizer and a work-weighted batch must also stay untouched.
@testset "a non-finite unit stops every local family and sampler before any update" begin
    names = ["g", "a1", "a2", "a3", "b1", "b2", "b3"]
    target(poisoned) = S.PoisonableUnits([1], [[2, 3, 4], [5, 6, 7]],
        (; footprints=[[1, 2, 3, 4], [1, 5, 6, 7]]),
        [(; footprints=[[1, 2, 3, 4], [1, 5, 6, 7]])], [nothing],
        (; view=(; coordinates=names), unit=fill(-1.0, 7)), poisoned)
    for dense_limit in (64, 0), method in (:uniform, :work)
        start() = S._brm_svi_params(target(false), [0.7], S.MeanFieldGlobal();
            global_scale=0.2, unit_scale=1.0, unit_dense_limit=dense_limit, unit_rank=1)
        controls = S._brm_svi_controls(2; batch_size=2, max_iterations=10,
            lr_global=0.01, unit_step=0.1, polish_lr=0.05, window=100, patience=10,
            min_windows=40, polish_windows=20, unit_sampling=method)
        t, q = target(true), start()
        before = deepcopy(q)
        run = S._brm_svi_run(Xoshiro(5), q, controls, t)
        run.iteration = 7
        e = try
            S._brm_svi_advance!(run, t, controls)
            nothing
        catch err
            err
        end
        @test e isa S.BRMSVINonfiniteError
        @test e.iteration == 8
        for p in e.terms
            @test p.term === :unit && p.draw_finite
            @test :unit_gradient_plus in p.quantities
            @test :unit_gradient_minus in p.quantities
            @test p.coordinates == [names[t.units[p.unit][end]]]
            # The evaluated pair, packed: the globals' draw, the unit's own draws
            # around its mean, the rest at the model's point.
            own = t.units[p.unit]
            @test (p.points.plus[own] .+ p.points.minus[own]) ./ 2 ≈ before.M[p.unit]
            @test p.points.plus[1] == p.points.minus[1] != before.μ[1]
            rest = setdiff(1:7, 1, own)
            @test p.points.plus[rest] == p.points.minus[rest] == fill(-1.0, length(rest))
            @test p.largest.coordinate in names[vcat(1, own)]
            @test abs(p.largest.value) == maximum(abs, vcat(p.points.plus[vcat(1, own)],
                p.points.minus[vcat(1, own)]))
        end
        @test !isempty(e.terms)
        @test run.adam.t == 0 && q.μ == before.μ && q.ρ == before.ρ && q.Β == before.Β
        @test q.M == before.M
        @test all(Matrix(q.Λ[i]) == Matrix(before.Λ[i]) for i in 1:2)
        @test all(o === nothing || o.t == 0 for o in q.unit_opt)
        @test isempty(run.trace) && run.iteration == 7

        # A dense unit on an orthogonal design reports the pair that failed, the first.
        if dense_limit > 0
            orthogonal = merge(controls, (; unit_curvature=:orthogonal))
            t, q = target(true), start()
            run = S._brm_svi_run(Xoshiro(5), q, orthogonal, t)
            e = try S._brm_svi_advance!(run, t, orthogonal); nothing catch err err end
            @test e isa S.BRMSVINonfiniteError
            for p in e.terms
                own = t.units[p.unit]
                @test (p.points.plus[own] .+ p.points.minus[own]) ./ 2 ≈ q.M[p.unit]
                @test norm(p.points.plus[own] .- q.M[p.unit]) ≈ sqrt(length(own))
            end
        end

        # The global term has one point, its draw.
        t, q = target(false), start()
        e = try S._brm_svi_check_finite(t, [2.5], NaN, [NaN], [nothing]); nothing catch err err end
        @test e isa S.BRMSVINonfiniteError
        p = only(e.terms)
        @test p.term === :global && keys(p.points) == (:draw,)
        @test p.points.draw == vcat(2.5, fill(-1.0, 6))
        @test p.largest == (; coordinate="g", value=2.5)
        @test occursin("largest coordinate: g = 2.5", sprint(showerror, e))

        # Positive control: the same run without the poison updates everything,
        # so the checks above can tell a guarded iteration from an inert one.
        t, q = target(false), start()
        run = S._brm_svi_run(Xoshiro(5), q, controls, t)
        @test S._brm_svi_advance!(run, t, controls) === :iteration
        @test run.iteration == 1 && length(run.trace) == 1 && run.adam.t == 1
        @test q.μ != before.μ
        @test any(q.M[i] != before.M[i] for i in 1:2)
        @test dense_limit > 0 || any(o !== nothing && o.t == 1 for o in q.unit_opt)
    end
end

# What a non-finite error says about where the failure is (snag
# brm-svi-fit-stop-517ddc65): a data-free ridge had taken an intercept ten prior
# sds out, while the error's `largest` named a well-placed level of 80. `furthest`
# measures the globals from their priors, and `probe` names the coordinate whose
# value alone repairs or breaks the evaluation.
@testset "a non-finite error names the globals far from their priors and the coordinate that fails" begin
    names = ["g", "a1", "a2", "a3", "b1", "b2", "b3"]
    plan = (; footprints=[[1, 2, 3, 4], [1, 5, 6, 7]])
    target(threshold, lower=-Inf) = S.ThresholdUnits([1], [[2, 3, 4], [5, 6, 7]], plan, [plan],
        [nothing], (; view=(; coordinates=names), unit=fill(-1.0, 7)), threshold, lower,
        [0.5], [0.0])
    for dense_limit in (64, 0), curvature in (:pair, :orthogonal)
        dense_limit == 0 && curvature === :orthogonal && continue
        q = S._brm_svi_params(target(Inf), [0.7], S.MeanFieldGlobal();
            global_scale=0.2, unit_scale=1.0, unit_dense_limit=dense_limit, unit_rank=1)
        # The units' second coordinates fail above their factor's mean: exactly one
        # draw of every pair (the mean is the same for both units).
        @test q.M[1][2] == q.M[2][2]
        t = target(q.M[1][2])
        controls = S._brm_svi_controls(2; batch_size=2, max_iterations=10,
            lr_global=0.01, unit_step=0.1, polish_lr=0.05, window=100, patience=10,
            min_windows=40, polish_windows=20, unit_curvature=curvature)
        run = S._brm_svi_run(Xoshiro(5), q, controls, t)
        e = try S._brm_svi_advance!(run, t, controls); nothing catch err err end
        @test e isa S.BRMSVINonfiniteError
        for p in e.terms
            own = t.units[p.unit]
            plus_fails = p.points.plus[own[2]] > t.threshold
            @test plus_fails != (p.points.minus[own[2]] > t.threshold)
            @test p.probe.reference === (plus_fails ? :minus : :plus)
            @test p.probe.repairs == p.probe.breaks == [names[own[2]]]
            failing = plus_fails ? p.points.plus : p.points.minus
            @test only(p.furthest) == (; coordinate="g", value=failing[1],
                prior_sds=abs(failing[1]) / 0.5)
        end
        message = sprint(showerror, e)
        @test occursin("furthest from their priors: g = ", message)
        @test occursin(r"one-coordinate swaps against the finite (plus|minus) draw: resetting (a2|b2) repairs it, (a2|b2) alone breaks the reference", message)
    end

    # Both draws failing: the probe swaps against the pair's mean, which is finite.
    q = S._brm_svi_params(target(Inf), [0.7], S.MeanFieldGlobal();
        global_scale=0.2, unit_scale=1.0, unit_dense_limit=64, unit_rank=1)
    t = target(q.M[1][2] + 0.5, q.M[1][2] - 0.5)
    m = S._brm_svi_term_point(t, [0.7], t.units[1], q.M[1])
    finite = x -> S._brm_svi_unit_finite(t, 1, x, t.plan, nothing, [1])
    @test finite(m)
    up, down = copy(q.M[1]), copy(q.M[1])
    up[2] += 1.0; down[2] -= 1.0; up[1] += 0.3; down[1] -= 0.3
    p = S._brm_svi_nonfinite_unit(t, 1, [0.7], (up, down), (NaN, NaN),
        (zeros(1), zeros(1)), (zeros(3), zeros(3)), [1]; finite)
    @test p.probe.reference === :mean
    @test p.probe.repairs == p.probe.breaks == ["a2"]
    # A failing reference gives no probe.
    @test S._brm_svi_swap_probe(t, finite, :mean, p.points.plus, p.points.plus, t.units[1]) === nothing
    # An evaluation that throws counts as not finite.
    @test !S._brm_svi_probe_finite(x -> throw(DomainError(x)), m)

    # The global term: its draw against the global factor's mean.
    e = try S._brm_svi_check_finite(t, [2.5], NaN, [NaN], [nothing]; center=[0.7]); nothing catch err err end
    p = only(e.terms)
    @test p.furthest == [(; coordinate="g", value=2.5, prior_sds=5.0)]
    @test p.probe == (; reference=:mean, repairs=["g"], breaks=["g"])
    @test occursin("g = 2.5 (5.0 prior sds)", sprint(showerror, e))
    # Without a center (or without a projection) the fields are empty, as before.
    e = try S._brm_svi_check_finite(target(Inf), [2.5], NaN, [NaN], [nothing]); nothing catch err err end
    @test only(e.terms).probe === nothing
    t0 = S.PoisonableUnits([1], [[2, 3, 4], [5, 6, 7]], plan, [plan], [nothing],
        (; view=(; coordinates=names), unit=fill(-1.0, 7)), true)
    e = try S._brm_svi_check_finite(t0, [2.5], NaN, [NaN], [nothing]); nothing catch err err end
    @test isempty(only(e.terms).furthest)
end

@testset "production SVI weighted iteration" begin
    t = S.QuadraticUnits([1], [[2], [3], [4]],
        (; footprints=[[1, i + 1] for i in 1:3]), zeros(Int, 3),
        [0.3, 4, 9], [-2.0, 0.5, 3])
    p = S._brm_svi_unit_sampler(:work, [1.0, 50, 4]).probabilities
    g = 0.7 + 0.2randn(Xoshiro(14))
    values = @. -t.precision * (g - t.center)^2 / 2
    gradients = @. -t.precision * (g - t.center)
    expected_value, expected_gradient = 0.0, 0.0
    for draws in Iterators.product(1:3, 1:3, 1:3)
        batch = S._brm_svi_weighted_batch(draws, p)
        q = S._brm_svi_params(t, [0.7], S.MeanFieldGlobal();
            global_scale=0.2, unit_scale=1.0)
        opt = S._BRMSVIAdam(2, 0.0)
        fill!(t.calls, 0)
        value = S._brm_svi_iteration!(Xoshiro(14), t, q, opt, batch.indices,
            0.0, 0.0; weights=batch.weights)
        @test value ≈ -g^2 / 2 + dot(batch.weights, values[batch.indices])
        @test opt.m[1] / (1 - opt.β1) ≈ -g +
            dot(batch.weights, gradients[batch.indices])
        @test t.calls == [i in batch.indices ? 2 : 0 for i in 1:3]
        probability = prod(p[i] for i in draws)
        expected_value += probability * value
        expected_gradient += probability * opt.m[1] / (1 - opt.β1)
    end
    @test expected_value ≈ -g^2 / 2 + sum(values)
    @test expected_gradient ≈ -g + sum(gradients)

    for method in (:uniform, :work), iterations in (0, 7)
        q = S._brm_svi_params(t, [0.7], S.MeanFieldGlobal();
            global_scale=0.2, unit_scale=1.0)
        fill!(t.calls, 0)
        fit = S.arithmetic_fit(Xoshiro(9), t, q; batch_size=3,
            max_iterations=iterations, lr_global=0.001, unit_step=0.1,
            polish_lr=0.01, window=100, patience=10, min_windows=40,
            polish_windows=20, unit_sampling=method)
        @test sum(fit.sampling.draws) == 3iterations
        @test fit.unit_gradient_calls == sum(t.calls) == 2sum(fit.sampling.visits)
        @test all(fit.sampling.visits .<= fit.sampling.draws)
        @test fit.sampling.method == method
        @test all(isfinite, fit.elbo)
        @test fit.iterations == iterations
    end

    # Zero learning rates make the two phases' optimizer state deterministic;
    # this exercises both final flushing paths under the legacy ELBO-only policy.
    for limit in (7, 20)
        q = S._brm_svi_params(t, [0.7], S.MeanFieldGlobal();
            global_scale=0.2, unit_scale=1.0)
        original = deepcopy(q)
        fit = S.arithmetic_fit(Xoshiro(9), t, q; batch_size=2,
            max_iterations=limit, lr_global=0.0, unit_step=0.0,
            polish_lr=0.0, window=2, patience=1, min_windows=2,
            polish_windows=2, unit_sampling=:work, stationarity=false)
        @test fit.q.μ == original.μ
        @test all(isapprox.(fit.q.M, original.M))
        @test all(isapprox.(fit.q.Λ, original.Λ))
        @test all(isapprox.(fit.q.U, original.U))
        @test all(isfinite, fit.elbo)
        @test fit.converged == (limit == 20)
    end
end

@testset "block execution preserves window, checkpoint and snapshot boundaries" begin
    t = S.QuadraticUnits([1], [[2], [3], [4]],
        (; footprints=[[1, i + 1] for i in 1:3]), zeros(Int, 3),
        [0.3, 4, 9], [-2.0, 0.5, 3])
    c = S._brm_svi_controls(3; batch_size=2, window=5, patience=1,
        min_windows=2, polish_windows=3, settle_windows=2, max_iterations=400,
        stationarity=false, lr_global=0.001, unit_step=0.1, polish_lr=0.01,
        unit_sampling=:work)
    function advance(run, step!, stop)
        saves, observations = Int[], Tuple{Int,Symbol}[]
        S._brm_svi_fit!(run, t, c; stop_after=stop, checkpoint_every=7,
            save=r -> push!(saves, r.iteration), observe_every=3,
            observe=status -> push!(observations, (run.iteration, status)),
            device_step! = step!)
        (; saves, observations)
    end
    for (family, dense_limit) in ((S.MeanFieldGlobal(), 64), (S.LowRankGlobal(1), 0))
        q = S._brm_svi_params(t, [0.7], family; global_scale=0.2,
            unit_scale=1.0, unit_dense_limit=dense_limit, unit_rank=1)
        native = S._brm_svi_run(Xoshiro(9), q, c, t)
        blocked = deepcopy(native)
        blocks = Tuple{Int,Symbol}[]
        function step!(n, phase)
            push!(blocks, (n, phase))
            for _ in 1:n
                S._brm_svi_numerical_step!(blocked, t, c, phase)
            end
        end
        for stop in (13, typemax(Int))
            @test advance(native, nothing, stop) == advance(blocked, step!, stop)
            @test native.iteration == blocked.iteration
            @test native.trace == blocked.trace && native.windows == blocked.windows
            @test native.rng == blocked.rng
            @test native.sampling == blocked.sampling
            @test native.q.μ == blocked.q.μ && native.q.M == blocked.q.M
            @test native.polish_start == blocked.polish_start
            @test native.converged == blocked.converged
            blocked = deepcopy(blocked)  # a detached checkpoint at the mid-window stop
        end
        @test Set(last.(blocks)) == Set((:exploring, :settling, :polishing))
        @test any(b -> first(b) > 1, blocks)
    end
    # Ordinary windows in exploration read only the trace. Full factors stay
    # on the device until this call returns its optimizer checkpoint.
    q = S._brm_svi_params(t, [0.7], S.MeanFieldGlobal(); global_scale=0.2, unit_scale=1.0)
    exploring = merge(c, (; min_windows=100))
    run = S._brm_svi_run(Xoshiro(12), q, exploring, t)
    pulls = Tuple{Int,Symbol}[]
    function explore_step!(n, phase)
        for _ in 1:n
            S._brm_svi_numerical_step!(run, t, exploring, phase)
        end
    end
    S._brm_svi_fit!(run, t, exploring; stop_after=37, device_step! = explore_step!,
        synchronize! = what -> push!(pulls, (run.iteration, what)))
    @test pulls == [(37, :state)]
end

@testset "lazy local averages equal averages of every iterate" begin
    rng = Xoshiro(82)
    q = (; M=[randn(rng, d) for d in 1:5],
        Λ=[Matrix{Float64}(I, d, d) for d in 1:5],
        U=[Matrix{Float64}(I, d, d) for d in 1:5])
    # A dense unit's slot of the running average holds its covariance.
    lazy, eager = S._brm_svi_average_start(q), deepcopy(q)
    @test all(isapprox.(lazy.Λ, q.Λ))  # the inverse of an identity precision
    through = zeros(Int, 5)
    # Unit 5 is never visited; other units have different gaps between visits.
    for k in 1:31
        batch = k % 3 == 0 ? [1, 3] : [2, 4]
        S._brm_svi_average_units!(lazy, q, through, batch, k - 1)
        for i in batch
            q.M[i] .+= 0.1randn(rng, i)
            A = randn(rng, i, i)
            q.Λ[i] .+= 0.1 .* (A * A' + I)
        end
        S._brm_svi_average!(eager.M, q.M, k)
        S._brm_svi_average!(eager.Λ, [inv(Symmetric(Λ)) for Λ in q.Λ], k)
    end
    S._brm_svi_average_units!(lazy, q, through, 1:5, 31)
    @test all(isapprox.(lazy.M, eager.M))
    @test all(isapprox.(lazy.Λ, eager.Λ))
    @test through == fill(31, 5)
    @test lazy.M[5] == q.M[5]
    before = deepcopy(lazy)
    S._brm_svi_average_units!(lazy, q, through, 1:5, 31)
    @test lazy == before
    # The result's precision is the inverse of the averaged covariance, with
    # its Cholesky factor.
    S._brm_svi_factor!(lazy)
    for i in 1:5
        @test lazy.Λ[i] ≈ inv(Symmetric(eager.Λ[i]))
        @test LowerTriangular(lazy.U[i]) * LowerTriangular(lazy.U[i])' ≈ lazy.Λ[i]
    end
end

@testset "host random inputs replay native batches and leave staged checkpoints intact" begin
    t = S.QuadraticUnits([1], [[2], [3,4], [5,6,7]],
        (; footprints=[[1,2], [1,3,4], [1,5,6,7]]), zeros(Int,3),
        [0.3,4.0,9.0], [-2.0,0.5,3.0])
    for sampling in (:uniform, :work), curvature in (:pair, :orthogonal)
        c = S._brm_svi_controls(3; batch_size=2, window=5, patience=1, min_windows=2,
            polish_windows=3, max_iterations=50, stationarity=false, lr_global=0.001,
            unit_step=0.1, polish_lr=0.01, unit_sampling=sampling, unit_curvature=curvature)
        q = S._brm_svi_params(t,[0.7],S.LowRankGlobal(1); global_scale=0.2, unit_scale=1.0,
            unit_dense_limit=2, unit_rank=1)
        run = S._brm_svi_run(Xoshiro(9), q, c, t)
        staged = copy(run.rng)
        rows = S._brm_svi_iteration_draws(t,run,c,:exploring,7; rng=staged)
        split = copy(run.rng)
        @test vcat(S._brm_svi_iteration_draws(t,run,c,:exploring,2; rng=split),
            S._brm_svi_iteration_draws(t,run,c,:exploring,5; rng=split)) == rows
        @test split == staged && run.rng == Xoshiro(9)
        counts = zeros(Int,3)
        visits = zeros(Int,3)
        for row in rows
            oracle = copy(run.rng)
            batch = S._brm_svi_batch(oracle,run.sampler,c.batch_size)
            @test row.batch == batch && row.field === nothing
            @test row.epsilon == randn(oracle,length(q.μ))
            @test row.eta == randn(oracle,size(q.Β,2))
            for (i,z) in zip(batch.indices,row.units)
                d = length(q.M[i])
                expected = if d > 2
                    randn(oracle,d + 1)
                elseif curvature === :orthogonal
                    randn(oracle,d,d)
                else
                    randn(oracle,d)
                end
                @test z == expected
            end
            counts[batch.indices] .+= batch.multiplicities
            visits[batch.indices] .+= 1
            before = run.unit_gradient_calls
            S._brm_svi_numerical_step!(run,t,c,:exploring)
            @test run.rng == oracle && run.unit_gradient_calls - before == row.unit_gradient_calls
        end
        @test run.rng == staged && run.sampling.visits == visits && run.sampling.draws == counts
        run.polish_start = 6
        pol = S._brm_svi_iteration_controls(run,c,:polishing,11)
        @test pol.whiten && pol.β ≈ c.unit_step/sqrt(2) && pol.lr ≈ c.polish_lr/sqrt(2)
        @test S._brm_svi_iteration_controls(run,c,:settling,11).lr == c.polish_lr
        if curvature === :orthogonal
            probes = merge(c,(;unit_reoptimize=2))
            row = only(S._brm_svi_iteration_draws(t,run,probes,:settling,1; rng=copy(staged)))
            oracle = copy(staged)
            batch = S._brm_svi_batch(oracle,run.sampler,c.batch_size)
            randn(oracle,length(q.μ)); randn(oracle,size(q.Β,2))
            for i in batch.indices
                d = length(q.M[i])
                d > 2 ? randn(oracle,d+1) : randn(oracle,d,d)
            end
            for (i,z) in zip(batch.indices,row.reoptimization)
                d = length(q.M[i])
                @test isequal(z,d > 2 ? nothing : [randn(oracle,d,d) for _ in 1:2])
            end
        end
    end
end

@testset "field readers consume the native stream before local designs" begin
    q = (; M=[[1.0], [2.0]], U=[fill(2.0,1,1), fill(4.0,1,1)])
    fields = (; fields=(), blanket=[Int32[2], Int32[2,1], Int32[]], others=zeros(3))
    t = (; fields, units=[[1],[2]])
    g = [3.0]
    oracle, rng = Xoshiro(32), Xoshiro(32)
    draws = S._brm_svi_field_draws(rng,t,q,[1])
    @test draws.readers == [1,2] && draws.noise == [randn(oracle,1) for _ in 1:2]
    @test rng == oracle && fields.others == zeros(3)
    S._brm_svi_apply_field_draws!(t,q,g,[1],draws,nothing,nothing)
    @test fields.others == [1+only(draws.noise[1])/2, 2+only(draws.noise[2])/4, 0]

    # The external neighbors are sampled first. All selected owners read
    # the same carried unit and the current unit, each drawn only once.
    neighbors = [(; owners=[0,2,3], sampler=S._brm_svi_alias_sampler([0.2,0.3,0.5]))]
    # Force two raw draws of the same external owner, using an ordinary
    # positive alias table. There is one visit with both draws' weight.
    sampler = only(neighbors).sampler
    seed = first(k for k in 1:100 if S._brm_svi_batch(Xoshiro(k), sampler, 2).indices == [2])
    duplicate = S._brm_svi_neighbor_terms(Xoshiro(seed), only(neighbors), 1)
    @test duplicate == [(; o=1, weight=1.0), (; o=2, weight=1 / sampler.probabilities[2])]
    saved = (; M=[0.5], family=:diagonal_lowrank, ρ=[log(0.5)], Β=fill(0.25,1,1),
        coupling=(; rows=[1], columns=[1], center=[1.0], W=fill(2.0,1,1)))
    sweep = (; neighbors, readers=fill([1,0,-1],4), authored=true,
        absent=(; sources=[(; saved, entries=[(3,1)])]),
        visits=[@NamedTuple{o::Int,weight::Float64}[]], neighbor_calls=[5],
        others=zeros(3), fields=(), draw=Ref(()))
    target = merge(t,(;field_sweep=sweep))
    repeated = S._brm_svi_field_draws(Xoshiro(seed),target,q,[1])
    @test repeated.visits == [duplicate] && repeated.owners == [0,1,2]
    oracle, rng = Xoshiro(73), Xoshiro(73)
    visits = S._brm_svi_neighbor_terms(oracle,only(neighbors),1)
    previous = saved.M + exp.(saved.ρ) .* randn(oracle,1) + saved.Β * randn(oracle,1)
    unit = randn(oracle,1)
    packet = S._brm_svi_field_draws(rng,target,q,[1])
    @test rng == oracle && packet.visits == [visits]
    @test packet.owners == sort(unique([0; getproperty.(visits,:o)]))
    @test packet.readers == [-1,1] && packet.noise == [previous,unit]
    @test isempty(only(sweep.visits)) && sweep.neighbor_calls == [5] && sweep.others == zeros(3)
    for global_value in (3.0, -1.0)
        S._brm_svi_apply_field_draws!(target,q,[global_value],[1],packet,[0.0],Float64[])
        @test sweep.others == [1+only(unit)/2, 0, only(previous)+2*(global_value-1)]
        @test sweep.visits == [visits] && sweep.neighbor_calls == [0]
        @test packet.noise == [previous,unit]
    end
end

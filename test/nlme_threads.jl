# test/nlme_threads.jl — one-unit NLME calls from several tasks at once
# (src/nlme_view.jl, "Concurrent one-unit calls"): each call takes its own
# evaluator from the model's pool, so NLMEEstimation's
# `WarmupHMCNUTS(threads = true)` runs subjects in parallel.
#
# - overlapping calls on flat, plate and nested models equal serial calls bit
#   for bit, and the pool prepared more than one evaluator;
# - overlapping calls with integrated families (the sparse Laplace hooks) equal
#   serial calls bit for bit: each takes its own Laplace problem from the set's
#   pool, which serial calls leave at one;
# - the pool prepares at most one evaluator per Julia thread, also when tasks
#   holding one yield;
# - `check_protocol(...; threads = true)` passes on a nested model;
# - a `threads = true` SAEM fit, of a plate model and of a nested model with a
#   family integrated, is the same bit for bit in processes with 1, 4 and N
#   Julia threads (N from `BRM_NLME_THREADS_N`, default 8);
# - a `threads = true` fit agrees statistically with the lockstep fit
#   (`threads = false`) across seeds. Bit identity between the two is not
#   expected: BRM's batched and one-unit routes can differ in the last bits,
#   and NLMEEstimation 0.2.8 makes the routes equal only when they agree bit
#   for bit (the reproducibility contract).
#
# NLMEEstimation is not in test/Project.toml: run this file in the
# NLMEEstimation scratch environment described in test/README.md, with real
# threads (it refuses to run without them):
#
#     julia --project=<scratch-env> --threads=4 test/nlme_threads.jl [testset-filter...]

include(joinpath(@__DIR__, "fitting_packages.jl"))
include(joinpath(@__DIR__, "nlme_fixtures.jl"))
using NLMEEstimation, LinearAlgebra, Random, Statistics
const NE = NLMEEstimation

# 24 subjects of the plate PK model, simulated from known population values.
const THREADS_PK_TRUTH = (; log_CL=log(2.0), weight=0.5, log_V=log(10.0),
    omega_sd=(0.25, 0.2), sigma=0.4)

function threads_pk_data(; n=24, rng=Xoshiro(20261105))
    T = THREADS_PK_TRUTH
    times = [0.5, 1.0, 2.0, 4.0, 6.0, 8.0]
    weight = round.(0.3 .* randn(rng, n); digits=3)
    dose = rand(rng, [80.0, 100.0, 120.0], n)
    t = [sort!(times[randperm(rng, length(times))[1:rand(rng, 3:6)]]) for _ in 1:n]
    dv = map(1:n) do i
        CL = exp(T.log_CL + T.weight * weight[i] + T.omega_sd[1] * randn(rng))
        V = exp(T.log_V + T.omega_sd[2] * randn(rng))
        pred = dose[i] / V .* exp.(-(CL / V) .* t[i])
        round.(pred .+ T.sigma .* randn(rng, length(t[i])); digits=4)
    end
    (; subject=["s$i" for i in 1:n], dose, weight, t, dv)
end

threads_pk_model() = brm_nlme_model(RKBRMI(nlme_plate_pk(threads_pk_data()));
    ad_backend=NLME_AD)

const THREADS_SAEM = SAEMOptions(iterations=60, burnin=30, mcmc_burnin=5)

function threads_fit(m, seed; threads)
    s = brm_nlme_start(m)
    saem(m, s.theta, s.sigma, s.omega; rng=Xoshiro(seed),
        kernel=WarmupHMCNUTS(; threads), options=THREADS_SAEM)
end

# The nested units integrated by the sparse Laplace, the subjects sampled.
function threads_integrated_fit(m, seed)
    s = brm_nlme_start(m)
    saem(m, s.theta, s.sigma, s.omega; integrated=[2], η0=s.eta, rng=Xoshiro(seed),
        kernel=WarmupHMCNUTS(; threads=true),
        options=SAEMOptions(iterations=20, burnin=10, mcmc_burnin=2))
end

fit_bits(fit) = reinterpret(UInt64, vcat(fit.theta, fit.sigma, fit.omega,
    fit.eta isa AbstractMatrix ? vec(fit.eta) : reduce(vcat, fit.eta)))

# A child process of the testset "the same in processes with 1, 4 and N
# threads": seeded fits, each reported as the hash of its exact bits.
if get(ENV, "BRM_NLME_THREADS_FIT", "") == "1"
    for (name, fit) in pairs((
            plate=() -> threads_fit(threads_pk_model(), 2027; threads=true),
            integrated=() -> threads_integrated_fit(
                nested_nlme(nested_poisson, nested_panel(6; counts=true)), 2027)))
        r = fit()
        println("NLME_THREADS_FIT model=", name, " threads=", Threads.nthreads(), " hash=",
            string(hash(fit_bits(r)); base=16), " theta=", r.theta,
            " sigma=", r.sigma, " omega=", r.omega)
    end
    exit(0)
end

Threads.nthreads() >= 4 || error(
    "test/nlme_threads.jl needs real threads: run it with --threads=4")

julia_threads() = Threads.nthreads(:default) + Threads.nthreads(:interactive)

subject_eta(H::AbstractMatrix, i) = H[:, i]
subject_eta(H::AbstractVector, i) = H[i]

# The shuffled calls can finish serially on a busy machine. Synchronize
# two calls at the first read of η, when each already holds its evaluator.
struct OverlapEta{V} <: AbstractVector{Float64}
    values::V
    arrivals::Threads.Atomic{Int}
end
Base.size(v::OverlapEta) = size(v.values)
function Base.getindex(v::OverlapEta, i::Int)
    if i == 1
        Threads.atomic_add!(v.arrivals, 1)
        timedwait(() -> v.arrivals[] >= 2, 120) === :ok ||
            error("two subject calls could not acquire evaluators together")
    end
    v.values[i]
end

# Every one-unit route at every point and subject, once serially and many
# times from tasks on every thread, in shuffled order. Returns the number of
# evaluators the model's pool prepared.
function overlapping_calls_match(m, points)
    n = NE.nsubjects(m)
    calls(p, i) = let (θ, σ, H) = points[p], η = subject_eta(H, i)
        (NE.conditional_loglikelihood(m, i, θ, σ, η),
         NE.conditional_loglikelihood_and_gradient(m, i, θ, σ, η),
         NE.conditional_loglikelihood_and_population_gradient(m, i, θ, σ, η))
    end
    serial = Dict((p, i) => calls(p, i) for p in eachindex(points) for i in 1:n)
    arrivals = Threads.Atomic{Int}(0)
    pair = map(1:2) do p
        θ, σ, H = points[p]
        η = OverlapEta(subject_eta(H, 1), arrivals)
        Threads.@spawn NE.conditional_loglikelihood(m, 1, θ, σ, η)
    end
    @test isequal(fetch.(pair), [first(serial[(p, 1)]) for p in 1:2])
    jobs = shuffle!(Xoshiro(7), repeat(collect(keys(serial)), 30))
    results = Vector{Any}(undef, length(jobs))
    Threads.@threads :dynamic for k in eachindex(jobs)
        results[k] = calls(jobs[k]...)
    end
    @test all(isequal(results[k], serial[jobs[k]]) for k in eachindex(jobs))
    m.cell_gradient.evaluators.count[]
end

@stestset "overlapping one-unit calls equal serial calls bit for bit" begin
    rng = Xoshiro(11)
    models = (
        flat=brm_nlme_model(RKBRMI(nlme_pk(NLME_DATA)); ad_backend=NLME_AD),
        plate=threads_pk_model(),
        nested=brm_nlme_model(RKBRMI(nested_model(NESTED_DATA)); ad_backend=NLME_AD,
            subject_group=:subject, nested_groups=(unit=:obs_subject,)))
    for (name, m) in pairs(models)
        @test m.cell_gradient !== nothing
        s = brm_nlme_start(m)
        perturbed(H) = H isa AbstractMatrix ? H .+ 0.3 .* randn(rng, size(H)) :
            [h .+ 0.3 .* randn(rng, length(h)) for h in H]
        points = [(s.theta, s.sigma, s.eta),
            (s.theta .+ 0.1 .* randn(rng, length(s.theta)), s.sigma, perturbed(s.eta))]
        count = overlapping_calls_match(m, points)
        # More than one evaluator, or the calls never overlapped and this
        # testset checked nothing about concurrency.
        @test 1 < count <= julia_threads()
        @info "evaluators prepared" name count
    end
end

const NLMEEXT = Base.get_extension(BRM, :BayesianRegressionModelsNLMEEstimationExt)

# A call that overlaps the only problem's holder: the pool copies that problem
# once the holder returns it. Returns the call's result.
function overlapping_laplace_call(call, m, integrated)
    held, release = Base.Event(), Base.Event()
    holder = Threads.@spawn NLMEEXT._with_laplace(m, integrated) do _
        notify(held)
        wait(release)
    end
    wait(held)
    overlapping = Threads.@spawn call()
    pool = m.laplace[integrated]
    grew = timedwait(() -> pool.count[] == 2, 120)
    notify(release)
    wait(holder)
    @test grew === :ok
    fetch(overlapping)
end

@stestset "overlapping calls with integrated families equal serial calls bit for bit" begin
    rng = Xoshiro(17)
    for (name, m) in pairs((normal=nested_nlme(nested_model, NESTED_DATA),
            poisson=nested_nlme(nested_poisson, nested_panel(4; counts=true))))
        s = brm_nlme_start(m)
        points = map(1:2) do _
            (s.theta .+ 0.1 .* randn(rng, length(s.theta)),
                s.sigma .+ 0.1 .* randn(rng, length(s.sigma)),
                s.omega .+ 0.1 .* randn(rng, length(s.omega)),
                [h .+ 0.3 .* randn(rng, length(h)) for h in s.eta])
        end
        for integrated in ([1], [2], [1, 2])
            gradients(p, i, η) = NE.laplace_conditionals_and_gradients(m, integrated, [i],
                points[p][1:3]..., [η])
            calls(p, i) = let η = points[p][4][i]
                (gradients(p, i, η),
                 NE.laplace_conditional_moments(m, integrated, [i], points[p][1:3]..., [η]),
                 NE.laplace_conditionals_and_population_gradient(m, integrated, [i],
                     points[p][1:3]..., [η]))
            end
            serial = Dict((p, i) => calls(p, i)
                for p in eachindex(points) for i in 1:NE.nsubjects(m))
            @test all(r -> all(isfinite, first(first(r))), values(serial))
            pool = m.laplace[integrated]
            @test pool.count[] == 1  # serial calls share one problem
            @test isequal(overlapping_laplace_call(() -> calls(2, 1), m, integrated),
                serial[(2, 1)])
            # Two calls at different points meet while each holds its problem.
            arrivals = Threads.Atomic{Int}(0)
            pair = [Threads.@spawn(gradients(p, 1, OverlapEta(points[p][4][1], arrivals)))
                for p in 1:2]
            @test isequal(fetch.(pair), [first(serial[(p, 1)]) for p in 1:2])
            jobs = shuffle!(rng, repeat(collect(keys(serial)), 20))
            results = Vector{Any}(undef, length(jobs))
            Threads.@threads :dynamic for k in eachindex(jobs)
                results[k] = calls(jobs[k]...)
            end
            @test all(isequal(results[k], serial[jobs[k]]) for k in eachindex(jobs))
            @test 1 < pool.count[] <= julia_threads()
            @test length(pool.idle) == pool.count[]
            @info "Laplace problems prepared" name integrated count=pool.count[]
        end
    end
end

@stestset "overlapping batches with an infeasible subject equal serial batches bit for bit" begin
    # The search runs again without that subject, on the problem the call holds.
    rng = Xoshiro(19)
    m = nested_nlme(nested_poisson, nested_panel(4; counts=true))
    n, integrated = NE.nsubjects(m), [2]
    s = brm_nlme_start(m)
    points = map(1:2) do p
        θ = s.theta .+ 0.1 .* randn(rng, length(s.theta))
        σ = s.sigma .+ 0.1 .* randn(rng, length(s.sigma))
        H = [h .+ 0.3 .* randn(rng, length(h)) for h in s.eta]
        _, G = NE.laplace_conditionals_and_gradients(m, integrated, 1:n, θ, σ, s.omega, H)
        H[p][findfirst(!iszero, G[p])] = 800.0  # subject p's rate overflows
        (θ, σ, s.omega, H)
    end
    calls(p) = (NE.laplace_conditionals_and_gradients(m, integrated, 1:n, points[p]...),
        NE.laplace_conditional_moments(m, integrated, 1:n, points[p]...),
        NE.laplace_conditionals_and_population_gradient(m, integrated, 1:n, points[p]...))
    serial = [calls(p) for p in 1:2]
    @test all(p -> all(r -> findall(!isfinite, first(r)) == [p], serial[p]), 1:2)
    pool = m.laplace[integrated]
    @test pool.count[] == 1  # the repeated search takes no second problem
    @test isequal(overlapping_laplace_call(() -> calls(2), m, integrated), serial[2])
    jobs = shuffle!(rng, repeat(1:2, 40))
    results = Vector{Any}(undef, length(jobs))
    Threads.@threads :dynamic for k in eachindex(jobs)
        results[k] = calls(jobs[k])
    end
    @test all(isequal(results[k], serial[jobs[k]]) for k in eachindex(jobs))
    @test length(pool.idle) == pool.count[]
end

# A task that yields while it holds an evaluator lets its thread start another
# task, so holders can outnumber threads. Further tasks wait for an evaluator
# rather than prepare one, and every task finishes. `maxthreadid` is not the
# bound: it also counts the GC threads, so these tasks took the pool to 5
# evaluators at 4 threads before the pool was held to one per thread.
@stestset "the pool prepares at most one evaluator per Julia thread" begin
    m = threads_pk_model()
    pool = m.cell_gradient.evaluators
    limit = julia_threads()
    @test Threads.maxthreadid() > limit  # or this cannot tell the two bounds apart
    held, most = Threads.Atomic{Int}(0), Threads.Atomic{Int}(0)
    @sync for _ in 1:8limit
        Threads.@spawn BRM._brm_nlme_with_evaluator(m) do _
            Threads.atomic_max!(most, Threads.atomic_add!(held, 1) + 1)
            sleep(0.05)
            Threads.atomic_sub!(held, 1)
        end
    end
    @test 1 < most[] <= limit
    @test 1 < pool.count[] <= limit
    @test length(pool.idle) == pool.count[]  # every holder gave its evaluator back
    # A pool that kept waiters waiting would have hung above; the pool still serves.
    s = brm_nlme_start(m)
    @test isfinite(first(NE.conditional_loglikelihood_and_gradient(m, 1, s.theta, s.sigma, s.eta[:, 1])))
end

@stestset "check_protocol with threads = true passes on a nested model" begin
    m = brm_nlme_model(RKBRMI(nested_model(NESTED_DATA)); ad_backend=NLME_AD,
        subject_group=:subject, nested_groups=(unit=:obs_subject,))
    s = brm_nlme_start(m)
    @test check_protocol(m, s.theta, s.sigma, s.omega; threads=true)
    # An NLMEEstimation that checks the integrated hook's concurrent calls runs
    # them here too; an earlier one checks only the model's own density again.
    for integrated in ([1], [2])
        @test check_protocol(m, s.theta, s.sigma, s.omega; integrated, threads=true)
    end
end

@stestset "a threads = true fit is the same in processes with 1, 4 and N threads" begin
    N = parse(Int, get(ENV, "BRM_NLME_THREADS_N", "8"))
    # The children do not depend on each other, so they run side by side.
    fits = asyncmap((1, 4, N)) do k
        cmd = `$(Base.julia_cmd()) --startup-file=no --threads=$k
            --project=$(Base.active_project()) $(@__FILE__)`
        # The child reports its fits and exits before it runs any testsets.
        out = read(addenv(cmd, "BRM_NLME_THREADS_FIT" => "1",
            "BRM_TEST_FILTER" => nothing), String)
        k => filter(startswith("NLME_THREADS_FIT"), split(out, '\n'))
    end
    reports = map(fits) do (k, lines)
        foreach(println, lines)
        @test all(contains("threads=$k "), lines)
        [match(r"model=(\w+) .*hash=(\w+)", line).captures for line in lines]
    end
    @test first.(first(reports)) == ["plate", "integrated"]
    @test allequal(reports)
end

@stestset "a threads = true fit agrees with the lockstep fit across seeds" begin
    m = threads_pk_model()
    names = m.view.coordinates[vcat(m.theta, m.sigma)]
    estimates(threads) = map(1:6) do seed
        fit = threads_fit(m, 100 + seed; threads)
        vcat(fit.theta, fit.sigma, fit.omega)
    end
    lockstep, threaded = estimates(false), estimates(true)
    L, T = reduce(hcat, lockstep), reduce(hcat, threaded)
    for c in axes(L, 1)
        spread = std(L[c, :])
        # The threaded fits' mean differs from the lockstep fits' by less than
        # twice the lockstep fits' run-to-run spread; a slack of 1e-3 covers a
        # coordinate whose fits all agree to the last digits.
        @test abs(mean(T[c, :]) - mean(L[c, :])) <= 2spread + 1e-3
    end
    # Both recover the simulated population values.
    truth = Dict(Symbol("pop_log_CL.beta_pop.1") => THREADS_PK_TRUTH.log_CL,
        Symbol("pop_log_CL.beta_pop.2") => THREADS_PK_TRUTH.weight,
        :log_V_Intercept => THREADS_PK_TRUTH.log_V)
    for (c, name) in enumerate(names)
        haskey(truth, name) || continue
        @test abs(mean(L[c, :]) - truth[name]) < 0.15
        @test abs(mean(T[c, :]) - truth[name]) < 0.15
    end
    @info "lockstep vs threaded population estimates" names mean_lockstep=vec(mean(L; dims=2)) mean_threaded=vec(mean(T; dims=2)) sd_lockstep=vec(std(L; dims=2))
end

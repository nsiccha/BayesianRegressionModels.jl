# test/adaptive_cdar_level_policy.jl — the public `cdar_coordinates` policy of
# `adaptive_centering_problem` (decision 08pzxwi on snag
# cdar-shared-walk-ba8bb383): `:level`, the default, composes the fixed cdar
# level frame with WarmupHMC's own pair and Markov-chain adaptation;
# `:innovations` keeps the per-innovation cells (test/adaptive_cdar_centering.jl).
# Both backends, through the public wrapper only: density, gradient and
# coordinates of the original model, the controls report, the refused
# combinations, rejected scales and a short warm-up.
#
# Run: julia --project=test test/adaptive_cdar_level_policy.jl [testset substring ...]
#
# A change of the shared frame code needs the family of files, in one process so that
# only the first pays for the compilers' first use (7 to 9 minutes):
#     julia --project=test test/run.jl adaptive_cdar_coordinates \
#         adaptive_cdar_fixed_frame adaptive_cdar_fixed_protocol \
#         adaptive_cdar_composition_gradient adaptive_cdar_level_metadata \
#         adaptive_cdar_frame_metadata adaptive_cdar_composition adaptive_cdar_level_policy
using Test, BayesianRegressionModels, WarmupHMC, LinearAlgebra, Random
using StanBlocks, ReactiveKernels, ReactiveKernelsPPL
include(joinpath(@__DIR__, "testset_filter.jl"))
import DifferentiationInterface as DI
import Enzyme
import LogDensityProblems as LDP

const BRM = BayesianRegressionModels
const EXT = Base.get_extension(BRM, :BayesianRegressionModelsWarmupHMCExt)
const AD = DI.AutoEnzyme()
const DATA = (;
    t=[1, 1, 2, 2, 3, 3], world=ones(Int, 6), g=["a", "b", "a", "b", "a", "b"],
    h=["c", "c", "d", "e", "d", "e"],
    x=[-1.0, 2.0, 1.0, 4.0, 6.0, 0.5], C=[1.0 0.4; 0.4 2.0],
    y=[0.1, 0.2, -0.3, 0.4, 0.1, 0.0])
# The reported shape: one shared path, an intercept and a group effect on the
# same predictor. Then correlated group coefficients beside a correlated walk.
const SHARED = @brm(DATA, begin
    mu ~ 1 + (1 | g) + cdar(t; by=world)
    y .~ Normal.(mu, 1)
end)
const CORRELATED = @brm(DATA, begin
    mu ~ 1 + x + (1 + x | g) + cdar(t; by=g, cor=C)
    y .~ Normal.(mu, 1)
end)

function build(builder, backend)
    if backend === :sb
        sb = SBBRMI(builder; mod=@__MODULE__, total_groups=())
        problem = Base.invokelatest(StanBlocks.stan_instantiate, sb)
        sb, problem, (;)
    else
        rk = RKBRMI(builder)
        rk, rk_logdensity_problem(rk; ad_backend=AD), (; fields=true)
    end
end

wrap(model, problem, kw; extra...) =
    adaptive_centering_problem(model, problem, AD; block_means=false, kw..., extra...)

function finite_gradient(f, x; h=1e-6)
    map(eachindex(x)) do j
        a, b = copy(x), copy(x)
        a[j] += h
        b[j] -= h
        (f(a) - f(b)) / (2h)
    end
end

n_states(map) = sum(length(c.states) for c in map.indexed.chains; init=0)

# A model several sets read, built when the first of them asks. A set that got one
# calls its density through `Base.invokelatest`: the model's code is then newer than
# the set.
const MODELS = Dict{Any,Any}()
shared_model(builder, backend) = get!(() -> build(builder, backend), MODELS, (builder, backend))

function finite_jacobian(f, x; h=1e-5)
    reduce(hcat, map(eachindex(x)) do j
        a, b = copy(x), copy(x)
        a[j] += h
        b[j] -= h
        (f(a) - f(b)) / (2h)
    end)
end

# Exact coordinates, Jacobian, density and gradient of a wrapper against its original
# target. The wrapped density is the target's plus the map's own log Jacobian, so only
# the determinant of the map's derivative shows a wrong one.
function check_exact(wrapped, problem; rng=Xoshiro(55))
    map = WarmupHMC.reparametrizer(wrapped)
    x = 0.2 .* randn(rng, LDP.dimension(problem))
    invjac, source = WarmupHMC.InverseFunctions.inverse(map)(x)
    jac, recovered = map(source)
    @test recovered ≈ x atol=1e-12
    @test jac ≈ -invjac atol=1e-12
    @test first(logabsdet(finite_jacobian(a -> last(map(a)), source))) ≈ jac atol=3e-7
    @test Base.invokelatest(LDP.logdensity, wrapped, source) ≈
        Base.invokelatest(LDP.logdensity, problem, x) + jac atol=1e-9
    value, gradient = Base.invokelatest(LDP.logdensity_and_gradient, wrapped, source)
    @test isfinite(value) && all(isfinite, gradient)
    @test gradient ≈ finite_gradient(
        v -> Base.invokelatest(LDP.logdensity, wrapped, v), source) rtol=2e-5 atol=2e-6
end

@stestset "the level frame, the default, is the original model: density, gradient, draws" begin
    rng = Xoshiro(9017)
    for backend in (:sb, :rk), builder in (SHARED, CORRELATED)
        model, problem, kw = shared_model(builder, backend)
        # `cdar_coordinates` chooses the frame.
        probe = WarmupHMC.reparametrizer(wrap(model, problem, kw))
        @test probe isa WarmupHMC.ComposedReparametrization
        @test probe.fixed isa EXT._BRMCDARFixedMap
        @test WarmupHMC.reparametrizer(wrap(model, problem, kw;
            cdar_coordinates=:level)) isa WarmupHMC.ComposedReparametrization
        @test WarmupHMC.reparametrizer(wrap(model, problem, kw;
            cdar_coordinates=:innovations)) isa WarmupHMC.IndexedReparametrization
        @test_throws "cdar_coordinates must be :level or :innovations" wrap(model,
            problem, kw; cdar_coordinates=:levels)
        n = length(probe.indexed.pairs) + n_states(probe)
        for centeredness in (nothing, 0.35, collect(range(0.0, 1.0; length=n)))
            @testset "$backend $(builder === SHARED ? :shared : :correlated) $(typeof(centeredness))" begin
                wrapped = wrap(model, problem, kw; centeredness)
                check_exact(wrapped, problem; rng)
                rows = adaptive_centering_controls(wrapped, model)
                @test length(rows) == n
                expected = centeredness isa AbstractVector ? centeredness :
                    isnothing(centeredness) ? nothing : fill(centeredness, n)
                isnothing(expected) || @test [r.c for r in rows] ≈ expected
            end
        end
        @test_throws DimensionMismatch wrap(model, problem, kw; centeredness=zeros(n + 1))
    end
    # On RKBRMI `fields = true` stays the activation: without it the walk
    # passes through, whatever `cdar_coordinates` says.
    rk, problem, _ = shared_model(SHARED, :rk)
    @test WarmupHMC.reparametrizer(adaptive_centering_problem(rk, problem, AD; block_means=false)) isa
        WarmupHMC.IndexedReparametrization
end

@stestset "the controls report: contrast pairs, then every walk state" begin
    model, problem, kw = shared_model(SHARED, :sb)
    wrapped = wrap(model, problem, kw)
    map = WarmupHMC.reparametrizer(wrapped)
    rows = adaptive_centering_controls(wrapped, model)
    names = StanBlocks.BridgeStan.param_unc_names(problem.model)
    # Two groups: one standardized contrast; one path group over three steps.
    @test [r.family for r in rows] == [:ranef, :cdar, :cdar, :cdar]
    @test rows[1].level == (:contrast, 1)
    @test rows[1].target == 0.0
    path = only(map.fixed.frame.paths)
    @test [r.index for r in rows[2:end]] == path.effects
    @test [r.name for r in rows[2:end]] == names[path.effects]
    @test all(r -> r.target == 1.0 && r.c == 1.0, rows[2:end])
    @test [r.cell for r in rows] == 1:4
    # The common coordinate the reflection keeps is not adapted.
    @test length(map.indexed.pairs) == 1
end

const WALKED = @brm(DATA, begin
    mu ~ 1 + rw(t) + cdar(t; by=g, cor=C)
    y .~ Normal.(mu, 1)
end)

@stestset "rw walks and learned order compose as ordered stages" begin
    for backend in (:sb, :rk)
        # The walk's projected rw contribution: rw pairs, then the level chains.
        model, problem, kw = shared_model(WALKED, backend)
        for centeredness in (nothing, 0.4)
            wrapped = wrap(model, problem, kw; centeredness)
            adaptive = WarmupHMC.reparametrizer(wrapped).indexed
            @test adaptive isa WarmupHMC.OrderedReparametrization
            @test length(adaptive.stages) == 2
            @test all(s -> s isa WarmupHMC.IndexedReparametrization, adaptive.stages)
            @test isempty(adaptive.stages[1].chains) && isempty(adaptive.stages[2].pairs)
            rows = adaptive_centering_controls(wrapped, model)
            @test [r.family for r in rows] == vcat(
                fill(:rw, length(adaptive.stages[1].pairs)),
                fill(:cdar, length(adaptive.coordinates[2])))
            check_exact(wrapped, problem)
        end
        # BRM's learned order is its own stage, before the level chains.
        model, problem, kw = shared_model(CORRELATED, backend)
        for centeredness in (nothing, 0.3)
            wrapped = wrap(model, problem, kw; ranef_order=:learned, centeredness)
            adaptive = WarmupHMC.reparametrizer(wrapped).indexed
            @test adaptive isa WarmupHMC.OrderedReparametrization
            @test first(adaptive.stages) isa WarmupHMC.AdaptiveStage
            rows = adaptive_centering_controls(wrapped, model)
            ranef = [r for r in rows if r.family === :ranef]
            @test !isempty(ranef) && all(r -> !isnothing(r.rank), ranef)
            isnothing(centeredness) || @test all(r -> r.c ≈ centeredness, rows)
            check_exact(wrapped, problem)
        end
        # Without a correlated block there is no order to learn.
        model, problem, kw = shared_model(SHARED, backend)
        @test WarmupHMC.reparametrizer(wrap(model, problem, kw;
            ranef_order=:learned)).indexed isa WarmupHMC.IndexedReparametrization
    end
end

@stestset "a scale whose exp overflows is -Inf in the level frame" begin
    model, problem, kw = shared_model(SHARED, :sb)
    wrapped = wrap(model, problem, kw)
    names = StanBlocks.BridgeStan.param_unc_names(problem.model)
    origin = zeros(length(names))
    @test isfinite(Base.invokelatest(LDP.logdensity, wrapped, origin))
    for name in ("cdar_mu_t_sigma", "r_mu_g_log_scale")
        i = findfirst(==(name), names)
        @test !isnothing(i)
        isnothing(i) && continue
        q = copy(origin)
        q[i] = 710.0
        @test Base.invokelatest(LDP.logdensity, wrapped, q) == -Inf
        value, gradient = Base.invokelatest(LDP.logdensity_and_gradient, wrapped, q)
        @test value == -Inf && axes(gradient) == axes(q)
    end
end

@stestset "a short warm-up adapts every stage and returns model draws" begin
    for (builder, extra) in ((SHARED, (;)), (CORRELATED, (; ranef_order=:learned)), (WALKED, (;)))
        model, problem, kw = shared_model(builder, :sb)
        wrapped = wrap(model, problem, kw; extra...)
        # Each stage's controls: the pairs, the learned order and the level chains.
        stages(wrapped) = (controls = WarmupHMC.reparam_controls(
            WarmupHMC.reparametrizer(wrapped)).indexed;
            hasproperty(controls, :stages) ? controls.stages : (controls,))
        before = deepcopy(stages(wrapped))
        result = Base.invokelatest(WarmupHMC.adaptive_warmup_mcmc, Xoshiro(0x20261211), wrapped;
            n_draws=20, n_evaluations=300, stepsize_adaptation_limit=20,
            max_tree_depth=7, progress=nothing, monitor_ess=false)
        @test size(result.posterior_position, 1) == LDP.dimension(problem)
        @test size(result.posterior_position, 2) >= 20
        @test all(isfinite, result.posterior_position)
        after = stages(wrapped)
        @test length(after) == length(before)
        @test all(!isequal(a, b) for (a, b) in zip(after, before))
        # The draws are the model's coordinates, not the sampler's.
        @test result.posterior_log_density ≈
            [Base.invokelatest(LDP.logdensity, problem, q) for q in eachcol(result.posterior_position)]
        rows = adaptive_centering_controls(wrapped, model)
        @test all(r -> 0 <= r.c <= 1, rows)
        @test WarmupHMC.reparam_controls(WarmupHMC.reparametrizer(wrapped)).composed
    end
end

# WarmupHMC announces `scale_centering` as deprecated. Remove this set in the change
# that raises BRM's WarmupHMC version past the option's removal; until then it is the
# only test of BRM's level chains with widened controls.
@stestset "scale_centering = true widens cdar level chains without mutating the wrapper" begin
    model, problem, kw = shared_model(SHARED, :sb)
    wrapped = wrap(model, problem, kw)
    before = WarmupHMC.reparam_controls(WarmupHMC.reparametrizer(wrapped))
    result = Base.invokelatest(WarmupHMC.adaptive_warmup_mcmc, Xoshiro(0x20261216), wrapped;
        n_draws=20, n_evaluations=300, stepsize_adaptation_limit=20,
        max_tree_depth=7, progress=nothing, monitor_ess=false,
        scale_centering=true)
    @test size(result.posterior_position, 1) == LDP.dimension(problem)
    @test size(result.posterior_position, 2) >= 20
    @test all(isfinite, result.posterior_position)
    @test result.total_evaluation_counter > result.first_pass.total_evaluation_counter > 0
    @test result.selected_centering.composed
    @test result.selected_centering.fixed.definition === :brm_cdar_deviations_v2
    chain = only(result.selected_centering.indexed.chains)
    @test haskey(chain, :midpoint) && haskey(chain, :kappa)
    @test length(chain.midpoint) == 3 && length(chain.kappa) == 3
    @test all(!isnan, chain.midpoint) && all(isfinite, chain.kappa)
    # The caller's wrapper remains on constant controls.
    @test isnothing(only(WarmupHMC.reparametrizer(wrapped).indexed.chains).curves)
    @test isequal(WarmupHMC.reparam_controls(WarmupHMC.reparametrizer(wrapped)), before)
end

# Decision 08pzxwi: "Existing warm-up checkpoints need an explicit
# map-compatibility check." A level-frame checkpoint resumes with the same
# controls; a checkpoint of either frame is refused before sampling by a
# wrapper of the other. The controls report transports through `centeredness`.
@stestset "checkpoints resume the level map and refuse the other frame" begin
    model, problem, kw = shared_model(SHARED, :sb)
    go(w, dir; kws...) = Base.invokelatest(WarmupHMC.adaptive_warmup_mcmc, Xoshiro(7), w; n_draws=20,
        n_evaluations=200, stepsize_adaptation_limit=20, max_tree_depth=7,
        progress=nothing, monitor_ess=false, checkpoint_dir=dir, kws...)
    level_dir, innovations_dir = mktempdir(), mktempdir()
    wrapped = wrap(model, problem, kw)
    go(wrapped, level_dir)
    fresh = wrap(model, problem, kw)
    resumed = go(fresh, level_dir; resume=true)
    @test all(isfinite, resumed.posterior_position)
    @test isequal(WarmupHMC.reparam_controls(WarmupHMC.reparametrizer(fresh)),
                  WarmupHMC.reparam_controls(WarmupHMC.reparametrizer(wrapped)))
    @test_throws ArgumentError go(wrap(model, problem, kw;
        cdar_coordinates=:innovations), level_dir; resume=true)
    go(wrap(model, problem, kw; cdar_coordinates=:innovations), innovations_dir)
    @test_throws ArgumentError go(wrap(model, problem, kw), innovations_dir; resume=true)
    # The report's `c` column restores the pairs exactly and restarts each
    # state from its `c`, with `phi = 1 - c`; warm-up refits `phi`, which only
    # checkpoints carry.
    rows = adaptive_centering_controls(wrapped, model)
    adapted = WarmupHMC.reparam_controls(WarmupHMC.reparametrizer(wrapped)).indexed
    again = WarmupHMC.reparam_controls(WarmupHMC.reparametrizer(
        wrap(model, problem, kw; centeredness=[r.c for r in rows]))).indexed
    @test isequal(again.pairs, adapted.pairs)
    @test [s.c for s in again.chains] == [s.c for s in adapted.chains]
    @test all(s -> s.phi == 1 .- s.c, again.chains)
end

const FIXED_SD = @brm(DATA, begin
    mu ~ 1 + (1 | g) + cdar(t; by=world)
    sd(mu, cdar(t)) = 0.5
    y .~ Normal.(mu, 1)
end)

for backend in (:sb, :rk)
    @stestset "fixed marginal SD in both cdar frames ($backend)" begin
        model, problem, kw = build(FIXED_SD, backend)
        names = backend === :sb ? StanBlocks.BridgeStan.param_unc_names(problem.model) :
            String.(ReactiveKernelsPPL.coordinate_names(model.model.layout))
        cells = adaptive_centering_cells(model, names; kw..., cdar_coordinates=:innovations).cells
        walk = filter(c -> c.family === :cdar, cells)
        @test length(walk) == 3
        @test all(c -> c.scale.sigma == (; coordinate=0, lower=0.5, upper=0.5), walk)
        rho = first(walk).scale.rho.coordinate
        @test rho > 0

        for cdar_coordinates in (:level, :innovations)
            wrapped = wrap(model, problem, kw; cdar_coordinates, centeredness=0.4)
            check_exact(wrapped, problem)
            @test count(r -> r.family === :cdar, adaptive_centering_controls(wrapped, model)) == 3
        end

        # A self-consistent change of variables could still use the wrong scale.
        # At rho = 1/2, a unit initial shock decays geometrically in the level map.
        level = wrap(model, problem, kw)
        effects = [c.effect for c in walk]
        x = zeros(length(names))
        x[effects[1]] = 1
        _, source = WarmupHMC.InverseFunctions.inverse(WarmupHMC.reparametrizer(level))(x)
        @test source[effects] ≈ [0.5, 0.25, 0.125]
        # In the innovations frame each cell uses its own marginal spread.
        innovations = wrap(model, problem, kw; cdar_coordinates=:innovations, centeredness=1.0)
        x[effects] .= 1
        _, source = WarmupHMC.InverseFunctions.inverse(WarmupHMC.reparametrizer(innovations))(x)
        @test source[effects] ≈ 0.5 .* sqrt.([1.0, 1.25, 1.3125])

        # Even though the marginal scale cannot underflow, the innovation scale can.
        x[rho] = 1600
        @test Base.invokelatest(LDP.logdensity, level, x) == -Inf
        value, gradient = Base.invokelatest(LDP.logdensity_and_gradient, level, x)
        @test value == -Inf && axes(gradient) == axes(x)
    end
end

# Decision 08pzxwi asks the level frame to cover supported scale bounds: a
# `Uniform`-bounded walk scale and persistence, and a Student-t common block
# (per-level mixing in its reflection).
const BOUNDED = @brm(DATA, begin
    mu ~ 1 + (1 | g) + cdar(t; by=g, cor=C)
    sd(:, cdar(t)) ~ Uniform(0.05, 2.0)
    ar(:, cdar(t)) ~ Uniform(0.2, 0.9)
    y .~ Normal.(mu, 1)
end)
const STUDENT = @brm(DATA, begin
    mu ~ 1 + (1 | g) + cdar(t; by=world)
    ranef(:, g) ~ TDist(4)
    y .~ Normal.(mu, 1)
end)

# A Gaussian and a Student-t random intercept beside one walk: the frame's common
# blocks have two Julia types, so its loop over them is a loop over a mixed tuple
# (snag cdar-level-frame-bc14fc2c).
const MIXED = @brm(DATA, begin
    mu ~ 1 + (1 | g) + (1 | h) + cdar(t; by=world)
    ranef(mu, g) ~ TDist(4)
    y .~ Normal.(mu, 1)
end)

for backend in (:sb, :rk)
    @stestset "Gaussian and Student-t blocks share one level frame ($backend)" begin
        model, problem, kw = build(MIXED, backend)
        for centeredness in (nothing, 0.4)
            wrapped = wrap(model, problem, kw; centeredness)
            commons = WarmupHMC.reparametrizer(wrapped).fixed.frame.commons
            @test Set(typeof.(commons)) ==
                Set((BRM.AdaptiveCenteringBlock, BRM.R2D2AdaptiveCenteringBlock))
            check_exact(wrapped, problem)
        end
    end
end

for backend in (:sb, :rk)
    @stestset "bounded and Student-t scales in the level frame ($backend)" begin
        for builder in (BOUNDED, STUDENT)
            model, problem, kw = build(builder, backend)
            for centeredness in (nothing, 0.4)
                wrapped = wrap(model, problem, kw; centeredness)
                @test WarmupHMC.reparametrizer(wrapped) isa WarmupHMC.ComposedReparametrization
                check_exact(wrapped, problem)
            end
        end
    end
end

# The reporter's panel reads `mu` only inside a `@plate` likelihood, so no
# observed response sizes its intercept-only population design. The level
# location must still hold the intercept: without it the data-pinned sum of
# intercept and walk stays a ridge (snag cdar-shared-walk-ba8bb383).
const PLATED = @brm(DATA, begin
    mu ~ 1 + (1 | g) + cdar(t; by=world)
    log(sigma) ~ 1
    atanh(phi) ~ 1
    @plate for p in groups(g; order = t)
        y[p] ~ AR1Normal(mu[p], sigma[p], phi[p]; time = t[p])
    end
end)

# An analytic target. The wrapper reads the coordinates' names from the RK model and
# applies the map's own gradient to whatever its target returns.
struct NormalTarget
    n::Int
end
LDP.dimension(p::NormalTarget) = p.n
LDP.capabilities(::Type{NormalTarget}) = LDP.LogDensityOrder{1}()
LDP.logdensity(::NormalTarget, x) = -sum(abs2, x) / 2
LDP.logdensity_and_gradient(p::NormalTarget, x) = (LDP.logdensity(p, x), -x)

for backend in (:sb, :rk)
    @stestset "a plate-only predictor's intercept enters the level ($backend)" begin
        # RK's own density and gradient of an `AR1Normal` plate are checked in
        # ar1_normal.jl, and of a walk in rk_cdar.jl.
        model, problem, kw = if backend === :sb
            build(PLATED, :sb)
        else
            rk = RKBRMI(PLATED)
            rk, NormalTarget(rk.model.layout.total), (; fields=true)
        end
        wrapped = wrap(model, problem, kw)
        frame = WarmupHMC.reparametrizer(wrapped).fixed.frame
        names = backend === :sb ? StanBlocks.BridgeStan.param_unc_names(problem.model) :
            String.(ReactiveKernelsPPL.coordinate_names(model.model.layout))
        location = only(frame.locations)
        @test length(location.coordinates) == 1
        @test occursin("mu", names[only(location.coordinates)])
        @test only(location.weights) ≈ 1
        @test location.common_blocks == [1]
        check_exact(wrapped, problem)
    end
end

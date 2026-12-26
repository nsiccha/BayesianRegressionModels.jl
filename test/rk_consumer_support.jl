# Public consumer semantics: full normalized density, ordinary reverse AD,
# independent oracles, actual emitted Stan, and complete printed RK replay.
using Test, BayesianRegressionModels, Distributions, StanBlocks
using ReactiveKernels, ReactiveKernelsPPL, Enzyme, LogDensityProblems
using DifferentiationInterface: AutoEnzyme
import BridgeStan
using CategoricalArrays
import LogExpFunctions
const BRM = BayesianRegressionModels
include(joinpath(@__DIR__, "testset_filter.jl"))
include(joinpath(@__DIR__, "rk_source_roundtrip.jl"))
include(joinpath(@__DIR__, "rk_density.jl"))

# `ad_backend=nothing` prepares the density alone, for a test that reads no gradient.
function consumer_problem(brmi; ad_backend=AutoEnzyme(; mode=Enzyme.Reverse))
    backend = check_rk_source_roundtrip(RKBRMI(brmi))
    println("RK_NAMES=", coordinate_names(backend.model.layout)); flush(stdout)
    backend, rk_logdensity_problem(backend; ad_backend)
end

# A bounded `Uniform(lo, hi)` coordinate is `lo + (hi - lo) * logistic(u)`, as
# Stan's lower/upper transform; its log Jacobian is below.
uniform_value(u, lo, hi) = lo + (hi - lo) * LogExpFunctions.logistic(u)
uniform_logjac(u, lo, hi) = log(hi - lo) - LogExpFunctions.log1pexp(-u) -
    LogExpFunctions.log1pexp(u)

# The position of the coordinate called `name`.
function coordinate(names, name)
    index = findfirst(==(name), names)
    index === nothing && error("missing coordinate $name in $names")
    index
end

# Compile `sb`, and keep its program as `<name>.stan` for reading. StanBlocks'
# build store keys a library by its program and its source file's name, so `name`
# stays out of the build: equal programs share one library, whatever a test calls
# them.
function build_stan(sb, name)
    program = StanBlocks.stan_model(sb)
    path = stan_program_path(name)
    mkpath(dirname(path))
    write(path, Base.invokelatest(StanBlocks.stan_code, program))
    Base.invokelatest(StanBlocks.stan_instantiate, program)
end
stan_program_path(name) = joinpath(tempdir(), "brm-rk-consumer", name * ".stan")
# Whether the programs built under these names are one text: what differs between
# their models is data, and they shared one library.
same_stan_program(names...) = allequal(read(stan_program_path(name), String) for name in names)

function consumer_stan(brmi, name; mod=@__MODULE__)
    problem = build_stan(SBBRMI(brmi; mod, total_groups=()), name)
    println("STAN_NAMES=", BridgeStan.param_unc_names(problem.model)); flush(stdout)
    problem
end

# The compiled Stan model's full log density at three fixed unconstrained
# points, with its coordinate names: equal results for two models mean the
# same density under the same parameterisation.
function stan_density_points(brmi, name)
    stan = consumer_stan(brmi, name)
    n = BridgeStan.param_unc_num(stan.model)
    names = BridgeStan.param_unc_names(stan.model)
    points = (zeros(n), fill(0.1, n), collect(range(-0.4, 0.4; length=n)))
    names, [BridgeStan.log_density(stan.model, u; propto=false) for u in points]
end

function check_consumer_point(problem, u, oracle)
    before = copy(u)
    value, gradient = LogDensityProblems.logdensity_and_gradient(problem, u)
    @test value ≈ oracle(u) atol=2e-11 rtol=2e-11
    step = 1e-5
    independent_gradient = similar(u)
    for j in eachindex(u)
        plus, minus = copy(u), copy(u)
        plus[j] += step; minus[j] -= step
        independent_gradient[j] = (oracle(plus) - oracle(minus)) / (2step)
    end
    @test gradient ≈ independent_gradient atol=2e-8 rtol=2e-8
    @test isequal(u, before)
    value, gradient
end

# Stan's log density and gradient at the RK coordinates `u`, the gradient in their order.
function consumer_stan_gradient(stan, mapping, backend, u)
    permutation = BRM.resolve_sb_map(mapping, coordinate_names(backend.model.layout),
        BridgeStan.param_unc_names(stan.model); case_id="public-consumer")
    stan_u = BRM.apply_sb_map(u, permutation)
    gradient = similar(stan_u)
    value, _ = BridgeStan.log_density_gradient!(stan.model, stan_u, gradient;
        propto=false, jacobian=true)
    value, BRM.unmap_sb_grad(gradient, permutation)
end

# `coarse` names coordinates whose Stan derivative is itself inexact; they are
# compared to `coarse_atol`, every other one tightly.
function check_consumer_stan(problem, stan, mapping, backend, u; density_offset=0.,
        coarse=(), coarse_atol=0.)
    value, stan_gradient = consumer_stan_gradient(stan, mapping, backend, u)
    rk_value, rk_gradient = LogDensityProblems.logdensity_and_gradient(problem, u)
    @test rk_value ≈ value+density_offset atol=2e-11 rtol=2e-11
    tight = [!(name in coarse) for name in coordinate_names(backend.model.layout)]
    @test rk_gradient[tight] ≈ stan_gradient[tight] atol=2e-10 rtol=2e-10
    all(tight) || @test rk_gradient[.!tight] ≈ stan_gradient[.!tight] atol=coarse_atol
end

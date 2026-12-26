# test/stanblocks_boundary.jl — StanBlocks and BridgeStan are the Stan
# extension's, and BRM reaches them only through src/stan_vocabulary.jl.
#
# StanBlocks (and BridgeStan, which it requires) is a weak dependency of BRM
# (snag `stanblocks-and-b-0e9cf921`, user pick `079l8hv`): an environment that
# only uses RKBRMI carries neither. The Stan backend's definitions are
# ext/BayesianRegressionModelsStanBlocksExt. BRM code asks the functions
# src/stan_vocabulary.jl declares, whose fallbacks answer for a session without
# StanBlocks, and the extension adds the methods that answer with it
# (its sb_vocabulary.jl). This file checks that rule on the parsed source
# (comments and strings do not count), the Project.toml entries, a fresh
# process that loads only BRM, and both answers of every vocabulary function.
#
# Run: julia --startup-file=no --project=test test/stanblocks_boundary.jl
using Test, BayesianRegressionModels, StanBlocks
using Distributions: Exponential, Normal
const BRM = BayesianRegressionModels

const REPO = dirname(@__DIR__)
const STAN_NAMES = (:StanBlocks, :BridgeStan, :SBBRMI)

# Every unquoted identifier in `ex`, with its line.
function _identifiers!(out, ex, line=0)
    if ex isa Symbol
        push!(out, (ex, line))
    elseif ex isa LineNumberNode
        return ex.line
    elseif ex isa QuoteNode
        return line
    elseif ex isa Expr
        ex.head === :quote && return line
        for a in ex.args
            a isa LineNumberNode ? (line = a.line) : _identifiers!(out, a, line)
        end
    end
    line
end

function _named_stan(path)
    out = Tuple{Symbol,Int}[]
    _identifiers!(out, Meta.parseall(read(path, String); filename=path))
    [(name, line) for (name, line) in out if name in STAN_NAMES]
end

# Every BRM source file, and every extension but the two Stan ones. The Stan
# backend's definitions are ext/BayesianRegressionModelsStanBlocksExt; the
# RK extension's Stan-builtin table is BayesianRegressionModelsReactiveKernelsStanBlocksExt.
const STAN_EXTENSIONS = ("BayesianRegressionModelsStanBlocksExt",
    "BayesianRegressionModelsReactiveKernelsStanBlocksExt")
const BRM_FILES = vcat(
    [joinpath("src", f) for f in sort!(readdir(joinpath(REPO, "src"))) if endswith(f, ".jl")],
    [joinpath("ext", f) for f in sort!(readdir(joinpath(REPO, "ext")))
        if endswith(f, ".jl") && !(first(splitext(f)) in STAN_EXTENSIONS)])

@testset "BRM code outside the Stan extensions never names StanBlocks or BridgeStan" begin
    @test length(BRM_FILES) > 200
    violations = String[]
    for file in BRM_FILES
        for (name, line) in _named_stan(joinpath(REPO, file))
            name === :SBBRMI && continue
            push!(violations, "$file:$line names `$name`; ask a function " *
                "src/stan_vocabulary.jl declares, or move the definition into " *
                "ext/BayesianRegressionModelsStanBlocksExt")
        end
    end
    isempty(violations) || foreach(v -> @error(v), violations)
    @test isempty(violations)
    # Positive control: the scan sees a name in code, not in a comment or a
    # string.
    probe = tempname() * ".jl"
    write(probe, "# StanBlocks in a comment\nf() = \"BridgeStan in a string\"\ng(x) = StanBlocks.normal(x)\n")
    @test _named_stan(probe) == [(:StanBlocks, 3)]
    rm(probe)
end

@testset "StanBlocks is a weak dependency and BridgeStan none" begin
    project = Base.parsed_toml(joinpath(REPO, "Project.toml"))
    @test haskey(project["weakdeps"], "StanBlocks")
    @test !haskey(project["deps"], "StanBlocks")
    @test !haskey(project["deps"], "BridgeStan") && !haskey(project["weakdeps"], "BridgeStan")
    @test project["extensions"]["BayesianRegressionModelsStanBlocksExt"] == "StanBlocks"
    @test Set(project["extensions"]["BayesianRegressionModelsReactiveKernelsStanBlocksExt"]) ==
        Set(["ReactiveKernels", "StanBlocks"])
    @test Base.get_extension(BRM, :BayesianRegressionModelsStanBlocksExt) !== nothing
end

# The extension imports every BRM binding, but a whole-module `using` in BRM
# (`using Distributions`, `using LinearAlgebra`, …) gives BRM names it has no
# binding for until used. So the extension repeats each top-level `using` and
# `import` of BRM's files, and the definitions moved there see the same names.
function _toplevel_usings(path; module_body=false)
    ex = Meta.parseall(read(path, String); filename=path)
    body = module_body ? only(a for a in ex.args if Meta.isexpr(a, :module)).args[3].args : ex.args
    Set(string(a) for a in body if Meta.isexpr(a, (:using, :import)))
end
@testset "the Stan extension loads every package BRM's files load" begin
    ext_file = joinpath(REPO, "ext", "BayesianRegressionModelsStanBlocksExt",
        "BayesianRegressionModelsStanBlocksExt.jl")
    ext_usings = _toplevel_usings(ext_file; module_body=true)
    missing_usings = String[]
    for file in sort!(readdir(joinpath(REPO, "src")))
        endswith(file, ".jl") || continue
        path = joinpath(REPO, "src", file)
        for stmt in _toplevel_usings(path; module_body=file == "BayesianRegressionModels.jl")
            stmt in ext_usings || push!(missing_usings, "src/$file: `$stmt`")
        end
    end
    isempty(missing_usings) || foreach(m -> @error("add to the Stan extension's module: " * m), missing_usings)
    @test isempty(missing_usings)
    # Positive control: the parse finds the statements themselves.
    @test "using SHA: sha256" in ext_usings && length(ext_usings) > 15
end

function _fresh(script)
    cmd = `$(Base.julia_cmd()) --startup-file=no --project=$(Base.active_project()) -e $script`
    out = read(pipeline(cmd; stderr=devnull), String)
    Dict(first(split(l, ' '; limit=2)) => last(split(l, ' '; limit=2))
        for l in split(out, '\n') if occursin(' ', l))
end

@testset "using BRM loads neither package; SBBRMI names StanBlocks until it is loaded" begin
    lines = _fresh("""
        using BayesianRegressionModels
        const BRM = BayesianRegressionModels
        loaded() = Set(k.name for k in keys(Base.loaded_modules))
        println("EAGER ", join(sort!(collect(intersect(loaded(), ["StanBlocks", "BridgeStan",
            "StanLogDensityProblems"]))), ","))
        model = @brm begin
            slope ~ Normal(0.0, 1.0)
            y .~ Normal.(slope * x, 1.0)
        end
        brmi = model((; x=[0.0, 1.0], y=[0.1, 0.9]))
        message = try SBBRMI(brmi); "no error" catch err sprint(showerror, err) end
        println("NAMES ", occursin("needs StanBlocks", message) && occursin("using StanBlocks", message))
        # Enter this function before the extension adds its signature method.
        function late_shape()
            @eval using StanBlocks
            shift = @eval begin
                StanBlocks.@deffun late_shift(x::vector[n], a::real)::vector[n] = x + a
                late_shift
            end
            size(BRM._brm_probe_call(shift, ([1.0, 2.0], 0.5), (;)))
        end
        println("LATE ", late_shape() == (2,))
        println("EXT ", Base.get_extension(BRM, :BayesianRegressionModelsStanBlocksExt) !== nothing)
        sb = Base.invokelatest(SBBRMI, brmi)
        println("BUILT ", sb isa SBBRMI)
        """)
    @test lines["EAGER"] == ""
    @test lines["NAMES"] == "true"
    @test lines["LATE"] == "true"
    @test lines["EXT"] == "true"
    @test lines["BUILT"] == "true"
end

# Every call head in `ex`.
_call_heads!(out, ex) = out
function _call_heads!(out, ex::Expr)
    ex.head === :call && !isempty(ex.args) && push!(out, ex.args[1])
    foreach(a -> _call_heads!(out, a), ex.args)
    out
end

# A model built for the caller's module names BRM's submodels, which are the
# extension's, so each call head becomes a `GlobalRef` into the extension
# (StanBlocks 0.2.72 embeds a submodel called through one like its name,
# binding its data through the call's keywords). Its raw SLIC body reads the
# qualified name. The generative plan still names each family as the symbol
# BRM's tables are keyed by.
@testset "a caller-module model embeds BRM's submodels and plans them by name" begin
    model = @brm begin
        sigma ~ Exponential(1)
        mu ~ 1 + x + (1 | g)
        y .~ Normal.(mu, sigma)
    end
    brmi = model((; x=[0.0, 1.0, 2.0, 3.0], g=[1, 1, 2, 2], y=[1.0, 1.5, 2.0, 2.4]))
    default = SBBRMI(brmi; total_groups=())
    caller = SBBRMI(brmi; total_groups=(), mod=@__MODULE__)
    @test caller.model.mod === @__MODULE__
    @test StanBlocks.stan_code(caller) == StanBlocks.stan_code(default)
    ext = Base.get_extension(BRM, :BayesianRegressionModelsStanBlocksExt)
    heads = _call_heads!(Any[], caller.model.model)
    @test GlobalRef(ext, :popefs) in heads
    @test GlobalRef(ext, :ranef_intercept) in heads
    @test !any(h -> h isa Union{StanBlocks.SlicModel,StanBlocks.SubmodelFn}, heads)
    @test occursin("BayesianRegressionModelsStanBlocksExt.popefs(", string(caller.model.model))
    for sb in (default, caller)
        families = Dict(d.target => d.family for d in generative_plan(sb).declarations)
        @test families[:r_mu_g] === :ranef_intercept
        @test families[:pop_mu] === :popefs
    end
end

# StanBlocks finds a family's companions (`foo_rng`, `foo_lpdfs`, `foo_lcdf`) and
# names its emitted Stan functions by the family's module (`_callable_key`,
# `_companion_sibling`, `_family_companion_binding`). So every family BRM or its
# Stan extension registers (`@lpxf`, which defines the three `lpxf_expr` hooks)
# keeps them all in one module. A family BRM code names is BRM's, declared with
# all its companions in src/stan_backend_functions.jl.
@testset "each Stan family keeps its companions in one module" begin
    ext = Base.get_extension(BRM, :BayesianRegressionModelsStanBlocksExt)
    families = Function[]
    for m in methods(StanBlocks.lpxf_expr)
        sig = Base.unwrap_unionall(m.sig)
        T = sig.parameters[end]
        (T isa DataType && isdefined(T, :instance)) || continue
        f = T.instance
        f isa Function && parentmodule(f) in (BRM, ext) && push!(families, f)
    end
    @test length(families) > 30
    split = String[]
    for f in families
        mod = parentmodule(f)
        for c in (StanBlocks.lpxf_expr(f), StanBlocks.rng_expr(f), StanBlocks.likelihood_expr(f))
            parentmodule(c) === mod ||
                push!(split, "$(nameof(f)) is $mod's but $(nameof(c)) is $(parentmodule(c))'s")
        end
        for suffix in ("_lcdf", "_lccdf", "_cdf")
            name = Symbol(nameof(f), suffix)
            isdefined(ext, name) || continue
            v = getfield(ext, name)
            v isa Function && parentmodule(v) === mod ||
                push!(split, "$(nameof(f)) is $mod's but $name is not")
        end
    end
    isempty(split) || foreach(s -> @error(s), split)
    @test isempty(split)
    for f in (BRM.brm_censored_delay, BRM.brm_ordinal, BRM.brm_affine, BRM.hurdle_poisson)
        @test parentmodule(f) === BRM
        @test f in families
    end
end

# `invoke` on the fallback's signature gives the answer for a session without
# StanBlocks: no value is a StanBlocks object there and no SLIC name exists.
# The function BRM calls asks `…_loaded`, which has the fallback.
fallback(f, args...) = invoke(f, Tuple{ntuple(_ -> Any, length(args))...}, args...)

StanBlocks.@deffun boundary_shift(x::vector[n], a::real)::vector[n] = x + a
boundary_plain(x) = 2 .* x

@testset "each vocabulary function answers with and without StanBlocks" begin
    @test BRM._brm_stan_token(:normal) === StanBlocks.normal
    @test BRM._brm_stan_token(:weighted) === StanBlocks.weighted
    @test BRM._brm_stan_token(:no_such_slic_name) === nothing
    @test fallback(BRM._brm_stan_token_loaded, :normal) === nothing

    @test BRM._brm_stan_builtin(:ode_rk45) === StanBlocks.builtin.ode_rk45
    @test BRM._brm_stan_builtin(:no_such_builtin) === nothing
    @test fallback(BRM._brm_stan_builtin_loaded, :ode_rk45) === nothing
    @test BRM._brm_stan_builtin_ref(:ode_rk45) == GlobalRef(StanBlocks.builtin, :ode_rk45)
    @test_throws r"Stan's builtin spelling, which needs StanBlocks" fallback(BRM._brm_stan_builtin_ref_loaded, :ode_rk45)

    for name in (:normal, :student_t, :weighted, :censored, :truncated, :interval_censored)
        @test BRM._brm_stan_family(getfield(StanBlocks, name)) === name
        @test fallback(BRM._brm_stan_family_loaded, getfield(StanBlocks, name)) === nothing
    end
    # The tokens are told apart by identity, so a Julia value is never one.
    @test BRM._brm_stan_family(Normal) === nothing
    @test BRM._brm_stan_family(sum) === nothing
    @test BRM._brm_stan_family(StanBlocks.builtin.ode_rk45) === nothing

    @test BRM._brm_stan_value_family_label(sum) === nothing
    @test BRM._brm_stan_value_family_label(Normal) === nothing

    @test BRM._brm_stan_return_shape(boundary_shift, ([1.0, 2.0, 3.0], 0.5)) == (3,)
    @test fallback(BRM._brm_stan_return_shape, boundary_shift, ([1.0, 2.0, 3.0], 0.5)) === nothing
    # A plain Julia function is no SLIC callable; StanBlocks refuses to type it.
    @test_throws ArgumentError BRM._brm_stan_return_shape(boundary_plain, ([1.0],))

    message(f, args...) = try fallback(f, args...); "" catch err sprint(showerror, err) end
    @test occursin("declared by StanBlocks", message(BRM._brm_stan_family_support_loaded, sum, 1.0))
    @test occursin("needs StanBlocks", message(BRM._brm_stan_param_unc_names, nothing))
end

# An RK program that binds no observation plans its prior from BRM's own
# program (snag `stanblocks-and-b-0e9cf921`, step 3), so it builds, draws and
# replays in a session without StanBlocks, and so does the omitted-response
# classification of a bound program. test/rk_prior_draws.jl checks the same
# classification against the Stan backend's declaration plan.
@testset "a prior-only RK program builds, draws and replays without StanBlocks" begin
    lines = _fresh("""
        using BayesianRegressionModels, ReactiveKernels, ReactiveKernelsPPL,
            ReactiveKernelsDistributionKernels
        const BRM = BayesianRegressionModels
        model = @brm begin
            scale ~ Exponential(1.0)
            slope ~ Normal(0.0, scale)
            mu = slope * dose
            y .~ Normal.(mu, 1.0)
        end
        prior = RKBRMI(model((; dose=[1.0, 2.0])))
        println("PLAN ", isempty(BRM._rk_conditioned_names(prior.plan)), " ",
            join((name for (name, column) in prior.plan.columns
                if BRM._rk_omitted_column(column)), ","))
        draws = rk_prior_draws(prior, 64; seed=5)
        values = rk_draw_values(prior, draws, (:scale, :slope))
        println("DRAWS ", length(values.scale), " ", all(>(0), values.scale))
        replay = reprocess(prior, (; dose=[3.0]))
        mu = rk_draw_values(replay, draws, (:mu,)).mu
        println("REPLAY ", all(i -> mu[i] == [3.0 * values.slope[i]], eachindex(mu)))
        restricted_model = @brm begin
            center ~ Normal(0, 1)
            bounded ~ restricted(Normal(0.2, 0.7), center, center + 2)
            y ~ Normal(bounded, 0.8)
        end
        message = try
            rk_prior_draws(RKBRMI(restricted_model((;))), 2; seed=1); "no error"
        catch err
            sprint(showerror, err)
        end
        # A moving bound is refused where the RK program is built (0be6ca56),
        # before any prior draw, still without StanBlocks.
        println("MOVING ", occursin("sampled or assigned live bounds are unsupported", message))
        two = @brm begin
            mu ~ 1 + x
            y1 .~ Normal.(mu, 1.0)
            y2 .~ Normal.(mu, 1.0)
        end
        omitted = BRM._rk_omitted_response_columns(two((; x=[0.0, 1.0], y1=[0.2, 0.4])))
        println("OMITTED ", join(sort!(collect(keys(omitted))), ","))
        println("LOADED ", join(sort!(collect(intersect(Set(k.name for k in keys(Base.loaded_modules)),
            ["StanBlocks", "BridgeStan", "StanLogDensityProblems"]))), ","))
        """)
    @test lines["PLAN"] == "true y"
    @test lines["DRAWS"] == "64 true"
    @test lines["REPLAY"] == "true"
    @test lines["MOVING"] == "true"
    @test lines["OMITTED"] == "y2"
    @test lines["LOADED"] == ""
end

# The functions emitted RK source calls by name must run without StanBlocks, so
# each has a Julia method and none comes from the Stan backend's files (a SLIC
# `@deffun @juliacompat` method is generated by StanBlocks there). This also
# checks that a `@deffun` extending one of them added no Julia method.
_stan_file(m) = (f = basename(string(m.file)); f == "sbimpl.jl" || startswith(f, "sb_"))
@testset "every callable RK source imports from BRM is plain Julia" begin
    names = BRM._RK_SOURCE_IMPORTS.BayesianRegressionModels
    @test :brm_rw2_transform in names && :brm_rw2_basis_path in names
    for name in names
        ms = methods(getfield(BRM, name))
        @test !isempty(ms)
        stan = [m for m in ms if _stan_file(m)]
        isempty(stan) || @error "`$name` has methods from the Stan backend's files" stan
        @test isempty(stan)
    end
    @test !isempty(methods(BRM.brm_rw2_factors)) && !any(_stan_file, methods(BRM.brm_rw2_factors))
end

# The rw2 basis transform, checked against its definition rather than a
# recorded output: with D the second differences, AA' = DD' and
# CC' = A'A + sigma² I, and the transform returns r = A(C' \ z) and
# log|A| - log|C| (src/rw2_walk.jl).
@testset "the plain-Julia rw2 transform satisfies its defining identities" begin
    LA = BRM.LinearAlgebra
    for (m, sigma) in ((1, 0.3), (2, 0.7), (5, 0.05), (12, 1.3))
        n = m + 2
        b = BRM.brm_rw2_factors(sigma, m)
        A = zeros(m, m); C = zeros(m, m)
        for i in 1:m
            A[i, i] = b[i, 1]; C[i, i] = b[i, 4]
            i > 1 && (A[i, i - 1] = b[i, 2]; C[i, i - 1] = b[i, 5])
            i > 2 && (A[i, i - 2] = b[i, 3]; C[i, i - 2] = b[i, 6])
        end
        D = zeros(m, n)
        for i in 1:m
            D[i, i:i + 2] = [1.0, -2.0, 1.0]
        end
        z = collect(range(-1.0, 1.0; length=n)) .^ 3 .+ 0.1
        out = BRM.brm_rw2_transform(sigma, z)
        @test A * transpose(A) ≈ D * transpose(D) atol=1e-10
        @test C * transpose(C) ≈ transpose(A) * A + sigma^2 * LA.I atol=1e-10
        @test out[1:2] == z[1:2]
        @test out[3:n] ≈ A * (transpose(C) \ z[3:n]) atol=1e-10
        @test out[n + 1] ≈ LA.logdet(A) - LA.logdet(C) atol=1e-10
        path = BRM.brm_rw2_basis_path(sigma, z)
        @test length(path) == n && all(isfinite, path)
    end
end

# The model is the model (decision `16n6qjf`): RKBRMI's emitted program states
# each converted block as its law, and the parametrization it samples is BRM's
# standard overlay, merged in afterwards with RKPPL's `merge`. For every
# converted block the target must equal the non-centred program BRM emitted
# before (the same plan emitted without a law registry): coordinate names in
# order, log density, prior, likelihood and gradient, exactly.
include(joinpath(@__DIR__, "fitting_packages.jl"))
using Test, BayesianRegressionModels, ReactiveKernels, ReactiveKernelsPPL, Distributions
using Enzyme, Random
using DifferentiationInterface: AutoEnzyme
include(joinpath(@__DIR__, "testset_filter.jl"))
include(joinpath(@__DIR__, "rk_source_roundtrip.jl"))
const BRM = BayesianRegressionModels
const EXT = Base.get_extension(BRM, :BayesianRegressionModelsReactiveKernelsExt)
const AD = AutoEnzyme(; mode=Enzyme.Reverse)

strip_lines(x) = x isa Expr ? Expr(x.head, (strip_lines(a) for a in x.args
    if !(a isa LineNumberNode))...) : x
printed(x) = sprint(Base.show_unquoted, strip_lines(x))
definitions(emitted) = Dict(BRM._rk_source_definition(d).name => strip_lines(BRM._brm_undoc(d))
    for d in emitted.defs if BRM._rk_source_definition(d).kind === :rkppl)

const DATA = let rng = Xoshiro(20261129), n = 24
    x = randn(rng, n)
    xm = Vector{Union{Missing,Float64}}(x)
    xm[[3, 8, 15, 21]] .= missing
    (; y=randn(rng, n), x, xm, g=repeat(["a", "b", "c", "d"], 6), h=repeat(1:3, 8))
end

const MODELS = [
    "(1 | g)" => () -> @brm(DATA, begin
        mu ~ 1 + x + (1 | g)
        sigma ~ Exponential(1)
        y ~ Normal(mu, sigma)
    end),
    "(1 + x | g) correlated" => () -> @brm(DATA, begin
        mu ~ 1 + x + (1 + x | g)
        sigma ~ Exponential(1)
        y ~ Normal(mu, sigma)
    end),
    "(1 | g) + (1 | h)" => () -> @brm(DATA, begin
        mu ~ 1 + (1 | g) + (1 | h)
        sigma ~ Exponential(1)
        y ~ Normal(mu, sigma)
    end),
    "mi(xm) + (1 | g)" => () -> @brm(DATA, begin
        sigma_x ~ Exponential(1)
        mu_x ~ 1
        mi(xm) ~ Normal(mu_x, sigma_x)
        mu ~ 1 + xm + (1 | g)
        sigma ~ Exponential(1)
        y ~ Normal(mu, sigma)
    end),
    "mi(xm) + (1 + xm | g) correlated" => () -> @brm(DATA, begin
        sigma_x ~ Exponential(1)
        mu_x ~ 1
        mi(xm) ~ Normal(mu_x, sigma_x)
        mu ~ 1 + xm + (1 + xm | g)
        sigma ~ Exponential(1)
        y ~ Normal(mu, sigma)
    end),
]

# The plan emitted as BRM wrote it before: no law registry, non-centred bodies.
noncentred_build(backend) = let emitted = BRM._rk_emit_ast(backend.plan; laws=nothing)
    @test isempty(emitted.laws)
    translated = EXT._rk_translate_from_emitted(backend.plan, emitted)
    (; translated, model=Base.invokelatest(build_kernel, translated))
end

function exact_against_noncentred(backend)
    reference = noncentred_build(backend)
    names = coordinate_names(backend.model.layout)
    @test names == coordinate_names(reference.model.layout)
    target = EXT._rk_translated(backend)
    rng = Xoshiro(7)
    us = [0.4 .* randn(rng, length(names)) for _ in 1:5]
    for u in us, preset in (:sampler, :prior, :likelihood)
        a = Base.invokelatest(prepare_query(backend.model, target, preset), u)
        b = Base.invokelatest(prepare_query(reference.model, reference.translated, preset), u)
        @test isequal(a, b)
    end
    qa = prepare_sampler(backend.model, target, first(us); backend=AD)
    qb = prepare_sampler(reference.model, reference.translated, first(us); backend=AD)
    for u in us
        ga, gb = similar(u), similar(u)
        va, _ = sampler_value_and_gradient!(qa, ga, u)
        vb, _ = sampler_value_and_gradient!(qb, gb, u)
        @test isequal(va, vb)
        @test isequal(ga, gb)
    end
end

@stestset "law plus standard overlay equals the non-centred emission" begin
    for (label, model) in MODELS
        @testset "$label" begin
            backend = RKBRMI(model(); completions=occursin("mi(", label) ? :noncentered : :centered)
            exact_against_noncentred(backend)
        end
    end
end

@stestset "converted group-level blocks are stated as their law" begin
    backend = RKBRMI(last(MODELS[2])())
    emitted = EXT._rk_program(backend).emitted
    defs = definitions(emitted)
    # Compared as printed text: the emitted bound is the number `Inf`.
    @test printed(defs[:brm_correlated_group_effects]) == printed(:(
        brm_correlated_group_effects(g, K, eta) = begin
            tau[1:K] .~ restricted.(Normal(0, 1), 0.0, Inf)
            L ~ LKJCholesky(K, eta)
            eachrow(b[1:length(levels(g)), 1:K]) .~ MvNormalCholesky(zeros(K), tau .* L)
            return b
        end))
    @test keys(emitted.laws) == Set([:brm_correlated_group_effects])
    # The overlay, in the calling program's names.
    @test strip_lines(BRM._rk_law_overlay(emitted)) == strip_lines(quote
        b_g.z[1:length(levels(g_fit_levels)), 1:2] .~ Normal.(0, 1)
        b_g.b = b_g.z * transpose(b_g.tau .* b_g.L)
    end)
    # The model as written samples the law's coordinates; the backend samples
    # today's non-centred ones.
    program = EXT._rk_program(backend)
    columns = BRM._rk_source_data_columns(backend.plan, program.inputs)
    written = Base.invokelatest(build_kernel, Base.invokelatest(bind_data,
        lower_rkppl(rkppl_model(backend), columns;
            conditioned=BRM._rk_observed_names(backend.plan)), columns))
    @test any(n -> startswith(string(n), "b_g.b."), coordinate_names(written.layout))
    @test !any(n -> startswith(string(n), "b_g.z."), coordinate_names(written.layout))
    @test any(n -> startswith(string(n), "b_g.z."), coordinate_names(backend.model.layout))
    @test !any(n -> startswith(string(n), "b_g.b."), coordinate_names(backend.model.layout))

    single = EXT._rk_program(RKBRMI(last(MODELS[1])())).emitted
    @test definitions(single)[:brm_group_effects] == strip_lines(:(
        brm_group_effects(g) = begin
            tau[1:1] .~ LogNormal.(0, 1)
            b[1:length(levels(g)), 1:1] .~ Normal.(0, tau[1])
            return b
        end))
    @test strip_lines(BRM._rk_law_overlay(single)) == strip_lines(quote
        b_g.z[1:length(levels(g_fit_levels)), 1:1] .~ Normal.(0, 1)
        b_g.b = b_g.z .* b_g.tau[1]
    end)
end

@stestset "a non-centred completion states the centred law" begin
    model = last(MODELS[4])()
    centred = RKBRMI(model; completions=:centered)
    noncentred = RKBRMI(model; completions=:noncentered)
    # The model as written does not depend on the parametrization sampled.
    @test rkppl_source(centred) == rkppl_source(noncentred)
    laws = EXT._rk_program(noncentred).emitted.laws
    @test :brm_missing_covariate in keys(laws)
    @test !(:brm_missing_covariate in keys(EXT._rk_program(centred).emitted.laws))
    @test any(n -> startswith(string(n), "xm.z_mis."), coordinate_names(noncentred.model.layout))
    @test any(n -> startswith(string(n), "xm.y_mis."), coordinate_names(centred.model.layout))
    overlay = strip_lines(BRM._rk_law_overlay(EXT._rk_program(noncentred).emitted))
    @test Meta.isexpr(overlay, :block)
    @test any(s -> Meta.isexpr(s, :call) && s.args[1] === :.~ &&
        Meta.isexpr(s.args[2], :ref) && s.args[2].args[1] == :(xm.z_mis), overlay.args)
end

@stestset "printed source and its laws round-trip" begin
    for (label, model) in MODELS
        check_rk_source_roundtrip(RKBRMI(model(); completions=occursin("mi(", label) ?
            :noncentered : :centered); ad_backend=AD)
    end
end

@stestset "a law callee read outside a main-block call is refused" begin
    emitted = EXT._rk_program(RKBRMI(last(MODELS[1])())).emitted
    callee = only(keys(emitted.laws))
    main = Expr(:block, emitted.main.args..., :(extra = $callee))
    @test_throws r"outside a main-block call" BRM._rk_law_overlay(BRM._rk_with_main(emitted, main))
end

@stestset "rkppl_overlay and part = :overlay give the sampled model" begin
    backend = RKBRMI(last(MODELS[2])())
    overlay = rkppl_overlay(backend)
    @test overlay == BRM._rk_law_overlay(EXT._rk_program(backend).emitted)
    sampled = merge(rkppl_model(backend), overlay)
    program = EXT._rk_program(backend)
    columns = BRM._rk_source_data_columns(backend.plan, program.inputs)
    rebuilt = Base.invokelatest(build_kernel, Base.invokelatest(bind_data,
        lower_rkppl(sampled, columns; conditioned=BRM._rk_observed_names(backend.plan)), columns))
    @test coordinate_names(rebuilt.layout) == coordinate_names(backend.model.layout)
    text = rkppl_source(backend; part=:overlay)
    @test startswith(text, "overlay = quote\n")
    parsed = Meta.parse(text)
    @test strip_lines(parsed.args[2]) == strip_lines(Expr(:quote, overlay))
    @test rkppl_overlay(RKBRMI(@brm(DATA, begin
        sigma ~ Exponential(1)
        mu ~ 1 + x
        y ~ Normal(mu, sigma)
    end))) === nothing
    @test rkppl_source(RKBRMI(@brm(DATA, begin
        sigma ~ Exponential(1)
        mu ~ 1 + x
        y ~ Normal(mu, sigma)
    end)); part=:overlay) == ""
end

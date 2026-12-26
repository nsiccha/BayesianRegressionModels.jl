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

# Law era 5: blocks inside a component's submodel.
@brm function linked_rates(g)
    log(rise) ~ 1 + (1 | rates | g)
    log(fall) ~ 1 + (1 | rates | g)
    sd(rise, rates) ~ Exponential(1)
    sd(fall, rates) ~ Exponential(2)
    cor(:, rates) ~ LKJCholesky(2, 2)
    return rise + fall
end
@brm function wrapped_rates(g)
    inner ~ linked_rates(g)
    return inner
end
@brm function t_levels(g)
    level ~ 1 + (1 | q | g)
    ranef(:, q) ~ TDist(4)
    return level
end
@brm function smooth_level(x)
    level ~ 1 + hsgp(x; k=4)
    return level
end

# Ragged record members, including a nested component and a Student-t block.
@brm function collection_level(record)
    level ~ 0 + (1 | q | record.g)
    return sum(level)
end
@brm function collection_nested(record)
    inner ~ wrapped_rates(record.g)
    return sum(inner)
end
@brm function collection_correlated(record)
    a ~ 0 + (1 | q | record.g)
    b ~ 0 + (1 | q | record.g)
    return sum(a + b)
end
@brm function collection_correlated_student(record)
    a ~ 0 + (1 | q | record.g)
    b ~ 0 + (1 | q | record.g)
    ranef(:, q) ~ TDist(4)
    return sum(a + b)
end
@brm function collection_student(record)
    level ~ 0 + (1 | q | record.g)
    ranef(:, q) ~ TDist(4)
    return sum(level)
end
@brm function scalar_level(g)
    level ~ 0 + (1 | g)
    return sum(level)
end
@brm function collection_nested_scalar(record)
    inner ~ scalar_level(record.g)
    return inner
end
@brm function collection_smooth(record)
    level ~ 0 + hsgp(record.x; k=3)
    return sum(level)
end
const RECORDS = (; records=[(id=:a, g=["b", "a", "b"], x=[-0.8, 0.1, 0.7]),
    (id=:b, g=["a", "c", "b", "c"], x=[-0.6, -0.2, 0.3, 0.9])], g=["a", "b"], y=[0.1, -0.2])

# Law era 9: stratified blocks `gr(g, by=st)`. Levels a-c lie in stratum u,
# d-f in v. The column `i` repeats `g`, so a plate's loop index `i` in the
# overlay would capture it.
const STRATA = let rng = Xoshiro(3), n = 24
    g = repeat(["a", "b", "c", "d", "e", "f"], 4)
    (; y=randn(rng, n), x=randn(rng, n), g, i=g, st=repeat(["u", "u", "u", "v", "v", "v"], 4))
end
@brm function stratified_level(g, st, x)
    level ~ 1 + x + (1 + x | gr(g, by=st))
    return level
end

# Law era 6: completions with known group totals (`mi(x)::shares(total, rows)`),
# as test/mi_group_totals.jl writes them. Groups 1, 2 and 4 miss entries; group
# 6 has no total, so its missing row is free.
const TOTALS = let rng = Xoshiro(2), n = 24
    g = repeat(1:6, inner=4)
    x = randn(rng, n)
    truth = exp.(1.5 .+ 0.4 .* x .+ 0.3 .* randn(rng, n))
    gap = falses(n)
    gap[[1, 2, 6, 7, 8, 13, 22]] .= true
    cells = [1, 2, 3, 4, 5]
    tot = [sum(truth[g .== k]) for k in cells]
    v = Union{Missing,Float64}[m ? missing : t for (m, t) in zip(gap, truth)]
    (; x, g, cells, tot, v, y=1.0 .+ 0.5 .* log.(truth) .+ 0.1 .* randn(rng, n))
end

# The models by the law era (`src/rk_law_overlay.jl`) their newest block belongs to.
const MODELS_BY_ERA = [
    # Group blocks and missing covariates.
    1 => [
        "(1 | g)" => () -> @brm(DATA, begin
            mu ~ 1 + x + (1 | g)
            sigma ~ Exponential(1)
            y .~ Normal.(mu, sigma)
        end),
        "(1 + x | g) correlated" => () -> @brm(DATA, begin
            mu ~ 1 + x + (1 + x | g)
            sigma ~ Exponential(1)
            y .~ Normal.(mu, sigma)
        end),
        "(1 | g) + (1 | h)" => () -> @brm(DATA, begin
            mu ~ 1 + (1 | g) + (1 | h)
            sigma ~ Exponential(1)
            y .~ Normal.(mu, sigma)
        end),
        "mi(xm) + (1 | g)" => () -> @brm(DATA, begin
            sigma_x ~ Exponential(1)
            mu_x ~ 1
            mi(xm) .~ Normal.(mu_x, sigma_x)
            mu ~ 1 + xm + (1 | g)
            sigma ~ Exponential(1)
            y .~ Normal.(mu, sigma)
        end),
        "mi(xm) + (1 + xm | g) correlated" => () -> @brm(DATA, begin
            sigma_x ~ Exponential(1)
            mu_x ~ 1
            mi(xm) .~ Normal.(mu_x, sigma_x)
            mu ~ 1 + xm + (1 + xm | g)
            sigma ~ Exponential(1)
            y .~ Normal.(mu, sigma)
        end),
    ],
    # Student-t, known-correlation and supplied-scale blocks.
    2 => [
        "(1 | p | g) Student-t, constant nu" => () -> @brm(DATA, begin
            mu ~ 1 + x + (1 | p | g)
            ranef(:, p) ~ TDist(4)
            sigma ~ Exponential(1)
            y .~ Normal.(mu, sigma)
        end),
        "(1 | p | g) Student-t, sampled nu, beside (1 | h)" => () -> @brm(DATA, begin
            nu ~ Gamma(2, 10; lower=1.0)
            mu ~ 1 + x + (1 | p | g) + (1 | h)
            ranef(:, p) ~ TDist(nu)
            sigma ~ Exponential(1)
            y .~ Normal.(mu, sigma)
        end),
        "(1 + x | p | g) known correlation" => () -> @brm(DATA, begin
            mu ~ 1 + x + (1 + x | p | g)
            cor(:, p) = [1 0.3; 0.3 1]
            sigma ~ Exponential(1)
            y .~ Normal.(mu, sigma)
        end),
        "(1 + x | p | g) known scale and correlation" => () -> @brm(DATA, begin
            mu ~ 1 + x + (1 + x | p | g)
            sd(:, p) = 0.4
            cor(:, p) = [1 0.3; 0.3 1]
            sigma ~ Exponential(1)
            y .~ Normal.(mu, sigma)
        end),
        "(1 | p | g) R2D2 scale" => () -> @brm(DATA, begin
            sigma ~ Exponential(1)
            mu ~ 1 + x + (1 | p | g)
            sd(:, p) ~ r2d2(mean_R2=0.5, prec_R2=2, concentration=1, reference_scale=sigma)
            y .~ Normal.(mu, sigma)
        end),
        "two-margin R2D2 block" => () -> @brm(DATA, begin
            sigma ~ Exponential(1)
            mu1 ~ 1 + (1 | p | g)
            mu2 ~ 1 + (1 | p | g)
            sd(:, p) ~ r2d2(mean_R2=0.5, prec_R2=2, concentration=1, reference_scale=sigma)
            cor(:, p) ~ LKJCholesky(2, 2)
            y .~ Normal.(mu1 + mu2, sigma)
        end),
    ],
    # HSGP basis weights.
    3 => [
        "hsgp(x)" => () -> @brm(DATA, begin
            mu ~ 1 + hsgp(x; k=5)
            sigma ~ Exponential(1)
            y .~ Normal.(mu, sigma)
        end),
        "hsgp(x; by=g)" => () -> @brm(DATA, begin
            mu ~ 1 + hsgp(x; k=4, by=g)
            sigma ~ Exponential(1)
            y .~ Normal.(mu, sigma)
        end),
        "periodic hsgp(x)" => () -> @brm(DATA, begin
            mu ~ 1 + hsgp(x; k=3, cov=:periodic, period=2.0)
            sigma ~ Exponential(1)
            y .~ Normal.(mu, sigma)
        end),
        "anisotropic hsgp(x, h)" => () -> @brm(DATA, begin
            mu ~ 1 + hsgp(x, h; k=3, iso=false)
            sigma ~ Exponential(1)
            y .~ Normal.(mu, sigma)
        end),
        "hsgp(x; by=g) with sd by level" => () -> @brm(DATA, begin
            mu ~ 1 + hsgp(x; k=4, by=g)
            log(sd(hsgp(x))) ~ 1 + (1 | g)
            sigma ~ Exponential(1)
            y .~ Normal.(mu, sigma)
        end),
        "hsgp(x; by=g, cor=Omega), not converted" => () -> @brm(DATA, begin
            Omega ~ LKJCholesky(4, 2.0)
            mu ~ 1 + hsgp(x; k=3, by=g, cor=Omega)
            sigma ~ Exponential(1)
            y .~ Normal.(mu, sigma)
        end),
    ],
    # Correlated Student-t blocks.
    4 => [
        "(1 + x | p | g) Student-t" => () -> @brm(DATA, begin
            mu ~ 1 + x + (1 + x | p | g)
            ranef(:, p) ~ TDist(4)
            sigma ~ Exponential(1)
            y .~ Normal.(mu, sigma)
        end),
        "(1 + x | p | g) Student-t, sampled nu, beside (1 | h)" => () -> @brm(DATA, begin
            nu ~ Gamma(2, 10; lower=1.0)
            mu ~ 1 + x + (1 + x | p | g) + (1 | h)
            ranef(:, p) ~ TDist(nu)
            sigma ~ Exponential(1)
            y .~ Normal.(mu, sigma)
        end),
        "(1 + x | p | g) Student-t, known correlation" => () -> @brm(DATA, begin
            mu ~ 1 + x + (1 + x | p | g)
            cor(:, p) = [1 0.3; 0.3 1]
            ranef(:, p) ~ TDist(4)
            sigma ~ Exponential(1)
            y .~ Normal.(mu, sigma)
        end),
        "(1 + x | p | g) Student-t, one known scale" => () -> @brm(DATA, begin
            mu ~ 1 + x + (1 + x | p | g)
            sd(mu, p, Intercept) = 0.3
            ranef(:, p) ~ TDist(4)
            sigma ~ Exponential(1)
            y .~ Normal.(mu, sigma)
        end),
    ],
    # Blocks inside a component's submodel.
    5 => [
        "component with a correlated block" => () -> @brm(DATA, begin
            mu ~ linked_rates(g)
            sigma ~ Exponential(1)
            y .~ Normal.(mu, sigma)
        end),
        "nested component" => () -> @brm(DATA, begin
            mu ~ wrapped_rates(g)
            sigma ~ Exponential(1)
            y .~ Normal.(mu, sigma)
        end),
        "component with an hsgp term" => () -> @brm(DATA, begin
            mu ~ smooth_level(x)
            sigma ~ Exponential(1)
            y .~ Normal.(mu, sigma)
        end),
        "Student-t component beside (1 | h)" => () -> @brm(DATA, begin
            a ~ t_levels(g)
            mu ~ 1 + x + (1 | h)
            sigma ~ Exponential(1)
            y .~ Normal.(mu + a, sigma)
        end),
    ],
    # Completions with known group totals.
    6 => [
        "mi(v)::shares(tot, rows) .~ LogNormal, read" => () -> @brm(TOTALS, begin
            sigma ~ Exponential(1)
            mu ~ 1 + x
            rows = groups(g => cells)
            mi(v)::shares(tot, rows) .~ LogNormal.(mu, sigma)
            lv = log.(v)
            m ~ 1 + lv
            y .~ Normal.(m, 0.5)
        end),
        "mi(v)::shares(tot, rows) .~ LogNormal, unread" => () -> @brm(TOTALS, begin
            sigma ~ Exponential(1)
            mu ~ 1 + x
            rows = groups(g => cells)
            mi(v)::shares(tot, rows) .~ LogNormal.(mu, sigma)
        end),
        "mi(v)::shares(tot, rows) .~ Gamma, read" => () -> @brm(TOTALS, begin
            mu ~ 1 + x
            rows = groups(g => cells)
            mi(v)::shares(tot, rows) .~ Gamma.(4.0, exp.(mu) ./ 4.0)
            lv = log.(v)
            m ~ 1 + lv
            y .~ Normal.(m, 0.5)
        end),
        "mi(v)::shares(tot, rows) .~ Gamma, unread" => () -> @brm(TOTALS, begin
            mu ~ 1 + x
            rows = groups(g => cells)
            mi(v)::shares(tot, rows) .~ Gamma.(4.0, exp.(mu) ./ 4.0)
        end),
    ],
    # Collection cells.
    7 => [
        "collection scalar block" => () -> @brm(RECORDS, begin
            for record in records
                blocks[record.id] ~ collection_level(record)
            end
            y .~ Normal.(blocks, 1)
        end),
        "collection nested correlated block" => () -> @brm(RECORDS, begin
            for record in records
                blocks[record.id] ~ collection_nested(record)
            end
            y .~ Normal.(blocks, 1)
        end),
        "collection Student-t block" => () -> @brm(RECORDS, begin
            for record in records
                blocks[record.id] ~ collection_student(record)
            end
            y .~ Normal.(blocks, 1)
        end),
        "collection nested scalar block" => () -> @brm(RECORDS, begin
            for record in records
                blocks[record.id] ~ collection_nested_scalar(record)
            end
            y .~ Normal.(blocks, 1)
        end),
        "collection HSGP block" => () -> @brm(RECORDS, begin
            for record in records
                blocks[record.id] ~ collection_smooth(record)
            end
            y .~ Normal.(blocks, 1)
        end),
        "ordinary component beside collection blocks" => () -> @brm(RECORDS, begin
            shift ~ t_levels(g)
            for record in records
                blocks[record.id] ~ collection_level(record)
            end
            y .~ Normal.(blocks + shift, 1)
        end),
        "collection correlated block" => () -> @brm(RECORDS, begin
            for record in records
                blocks[record.id] ~ collection_correlated(record)
            end
            y .~ Normal.(blocks, 1)
        end),
        "collection correlated Student-t block" => () -> @brm(RECORDS, begin
            for record in records
                blocks[record.id] ~ collection_correlated_student(record)
            end
            y .~ Normal.(blocks, 1)
        end),
    ],
    # Stratified blocks.
    9 => [
        "(1 | gr(g, by=st)) stratified" => () -> @brm(STRATA, begin
            mu ~ 1 + x + (1 | gr(g, by=st))
            sigma ~ Exponential(1)
            y .~ Normal.(mu, sigma)
        end),
        "(1 + x | gr(g, by=st)) stratified" => () -> @brm(STRATA, begin
            mu ~ 1 + x + (1 + x | gr(g, by=st))
            sigma ~ Exponential(1)
            y .~ Normal.(mu, sigma)
        end),
        "(1 + x | gr(g, by=st)) stratified, distinct margin priors" => () -> @brm(STRATA, begin
            mu ~ 1 + x + (1 + x | gr(g, by=st))
            sd(mu, g, Intercept) ~ Exponential(2.0)
            sd(mu, g, x) ~ LogNormal(0, 0.5)
            cor(mu, g) ~ LKJCholesky(2, 3.0)
            sigma ~ Exponential(1)
            y .~ Normal.(mu, sigma)
        end),
        "(1 | gr(i, by=st)) stratified, grouping column i" => () -> @brm(STRATA, begin
            mu ~ 1 + x + (1 | gr(i, by=st))
            sigma ~ Exponential(1)
            y .~ Normal.(mu, sigma)
        end),
        "component with a stratified block" => () -> @brm(STRATA, begin
            mu ~ stratified_level(g, st, x)
            sigma ~ Exponential(1)
            y .~ Normal.(mu, sigma)
        end),
    ],
]
const MODELS = [model for (_, models) in MODELS_BY_ERA for model in models]

# The plan emitted as BRM wrote it before: no law registry, non-centred bodies.
noncentred_build(backend) = let emitted = BRM._rk_emit_ast(backend.plan; laws=nothing)
    @test isempty(emitted.laws)
    translated = EXT._rk_translate_from_emitted(backend.plan, emitted)
    (; translated, model=build_kernel(translated))
end

function exact_against_noncentred(backend)
    emitted = BRM._rk_emit_ast(backend.plan)
    if isempty(emitted.laws)
        # No block has a law, so the overlay adds nothing and both are one program.
        before = BRM._rk_emit_ast(backend.plan; laws=nothing)
        @test strip_lines.(emitted.defs) == strip_lines.(before.defs)
        @test strip_lines(emitted.main) == strip_lines(before.main)
        return
    end
    reference = noncentred_build(backend)
    names = coordinate_names(backend.model.layout)
    @test names == coordinate_names(reference.model.layout)
    target = EXT._rk_translated(backend)
    rng = Xoshiro(7)
    us = [0.4 .* randn(rng, length(names)) for _ in 1:5]
    for preset in (:sampler, :prior, :likelihood)
        a = prepare_query(backend.model, target, preset)
        b = prepare_query(reference.model, reference.translated, preset)
        for u in us
            @test isequal(a(u), b(u))
        end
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

# One set per model, so that a filter can choose a law era ("law era 3") or a model.
for (era, models) in MODELS_BY_ERA, (label, model) in models
    @stestset "law era $era, $label" begin
        backend = RKBRMI(model(); completions=occursin("mi(", label) ? :noncentered : :centered)
        @testset "law plus standard overlay equals the non-centred emission" begin
            exact_against_noncentred(backend)
        end
        @testset "printed source and its laws round-trip" begin
            check_rk_source_roundtrip(backend; ad_backend=AD)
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

model_named(label) = last(only(filter(m -> first(m) == label, MODELS)))()
law_names(backend) = keys(EXT._rk_program(backend).emitted.laws)
# The model as written lowers by itself, its law's value a coordinate.
function written_coordinates(backend)
    program = EXT._rk_program(backend)
    columns = BRM._rk_source_data_columns(backend.plan, program.inputs)
    coordinate_names(Base.invokelatest(build_kernel, Base.invokelatest(bind_data,
        lower_rkppl(rkppl_model(backend), columns;
            conditioned=BRM._rk_observed_names(backend.plan)), columns)).layout)
end

@stestset "law era 8: unit-separated CAR fields" begin
    # Two connected components, an island, and unit borders within a component.
    data = (; area=repeat(1:9, 2), subject=repeat([1, 1, 1, 2, 2, 2, 3, 3, 3], 2),
        from=[1, 2, 3, 4, 5, 7], to=[2, 3, 4, 5, 6, 8],
        y=collect(range(-0.2, 0.3; length=18)))
    models = [
        "icar" => @brm(data, begin
            mu ~ 1 + car(area; edges=(from, to), type=:icar)
            y .~ Normal.(mu, 1)
        end),
        "scaled icar" => @brm(data, begin
            mu ~ 1 + car(area; edges=(from, to), type=:icar, scaled=true)
            y .~ Normal.(mu, 1)
        end),
        "bym2" => @brm(data, begin
            mu ~ 1 + car(area; edges=(from, to), type=:bym2)
            y .~ Normal.(mu, 1)
        end),
    ]
    for (label, model) in models
        @testset "$label" begin
            backend = RKBRMI(model; car_units=data.subject)
            emitted = EXT._rk_program(backend).emitted
            @test all(name -> BRM._rk_law_era(name) == 8, keys(emitted.laws))
            @test length(emitted.laws) == 1
            source = rkppl_source(backend)
            @test occursin("ICAR(", source)
            @test occursin("phi_sums", source)
            @test !occursin("z_1[", source)
            overlay = rkppl_overlay(backend)
            @test count(s -> Meta.isexpr(s, :macrocall) &&
                s.args[1] === Symbol("@remove_factor"), overlay.args) == 1
            @test BRM._rk_program_law_era(BRM._rk_program_statements(
                BRM._rk_retained_program(backend))) == 8
            @test any(n -> occursin(".phi.", string(n)), written_coordinates(backend))
            @test !any(n -> occursin(".phi.", string(n)), coordinate_names(backend.model.layout))
            exact_against_noncentred(backend)
            check_rk_source_roundtrip(backend; ad_backend=AD)
            legacy = BRM._RKLawEra(7)(() -> RKBRMI(model; car_units=data.subject))
            @test isempty(law_names(legacy))
            @test isempty(law_names(RKBRMI(model)))
            @test BRM._rk_program_statements(BRM._rk_retained_program(
                BRM._rk_older_spelling(backend, BRM._RKLawEra(7)))) ==
                BRM._rk_program_statements(BRM._rk_retained_program(legacy))
            replay = reprocess(backend, data)
            @test coordinate_names(replay.model.layout) == coordinate_names(backend.model.layout)
            exact_against_noncentred(replay)
        end
    end
end

@stestset "law era 9: stratified blocks" begin
    @test BRM._rk_law_era(:brm_stratified_group_effects) == 9
    scalar = RKBRMI(model_named("(1 | gr(g, by=st)) stratified"))
    emitted = EXT._rk_program(scalar).emitted
    @test collect(law_names(scalar)) == [:brm_stratified_group_effects]
    # Compared as printed text: the emitted bound is the number `Inf`.
    @test printed(definitions(emitted)[:brm_stratified_group_effects]) == printed(:(
        brm_stratified_group_effects(g, s) = begin
            tau[levels(s), 1:1] .~ restricted.(Normal(0, 1), 0.0, Inf)
            sg = s[something.(indexin(levels(g), g))]
            c[levels(g), 1:1] .~ Normal.(0, tau[sg, 1])
            @plate for i = eachindex(g)
                b[i, 1:1] = c[g[i], :]
            end
            return b
        end))
    # The overlay defines the level matrix and writes each observation's row
    # in the non-centred body's own arithmetic.
    @test printed(rkppl_overlay(scalar)) == printed(quote
        b_g__by__st.z[levels(g), 1:1] .~ Normal.(0, 1)
        b_g__by__st.c = b_g__by__st.tau[b_g__by__st.sg, 1] .* b_g__by__st.z
        @plate for i = eachindex(g)
            b_g__by__st.b[i, 1:1] = b_g__by__st.tau[st[i], :] .* b_g__by__st.z[g[i], :]
        end
    end)
    correlated = RKBRMI(model_named("(1 + x | gr(g, by=st)) stratified"))
    @test printed(definitions(EXT._rk_program(correlated).emitted)[:brm_stratified_group_effects]) ==
        printed(:(brm_stratified_group_effects(g, s, eta) = begin
            tau[levels(s), 1:2] .~ restricted.(Normal(0, 1), 0.0, Inf)
            @plate for k = levels(s)
                L[k] ~ LKJCholesky(2, eta)
            end
            sg = s[something.(indexin(levels(g), g))]
            @plate for j = levels(g)
                c[j, 1:2] ~ MvNormalCholesky(zeros(2), tau[sg[j], :] .* L[sg[j]])
            end
            @plate for i = eachindex(g)
                b[i, 1:2] = c[g[i], :]
            end
            return b
        end))
    @test printed(rkppl_overlay(correlated)) == printed(quote
        b_g__by__st.z[levels(g), 1:2] .~ Normal.(0, 1)
        @plate for j = levels(g)
            b_g__by__st.c[j, 1:2] = (b_g__by__st.tau[b_g__by__st.sg[j], :] .*
                b_g__by__st.L[b_g__by__st.sg[j]]) * b_g__by__st.z[j, :]
        end
        @plate for i = eachindex(g)
            b_g__by__st.b[i, 1:2] = (b_g__by__st.tau[st[i], :] .* b_g__by__st.L[st[i]]) *
                b_g__by__st.z[g[i], :]
        end
    end)
    # A loop index the call's arguments name takes a fresh spelling.
    captured = rkppl_overlay(RKBRMI(model_named("(1 | gr(i, by=st)) stratified, grouping column i")))
    plate = last(strip_lines(captured).args)
    @test first(last(plate.args).args) == :(i_ = eachindex(i))
    for label in ("(1 | gr(g, by=st)) stratified", "(1 + x | gr(g, by=st)) stratified",
            "(1 + x | gr(g, by=st)) stratified, distinct margin priors",
            "(1 | gr(i, by=st)) stratified, grouping column i",
            "component with a stratified block")
        @testset "$label" begin
            model = model_named(label)
            backend = RKBRMI(model)
            emitted = EXT._rk_program(backend).emitted
            @test 9 in BRM._rk_program_law_eras(emitted)
            @test BRM._rk_program_law_era(BRM._rk_program_statements(emitted)) == 9
            # The bare model draws the levels' law, the backend its
            # standardized coordinates, in the non-centred body's order.
            written = string.(written_coordinates(backend))
            @test any(n -> occursin(".c.", n), written)
            @test !any(n -> occursin(".z.", n), written)
            @test any(n -> occursin(".z.", string(n)), coordinate_names(backend.model.layout))
            @test !any(n -> occursin(".c.", string(n)), coordinate_names(backend.model.layout))
            # Era 8 wrote the stratified block non-centred.
            previous = BRM._RKLawEra(8)(() -> RKBRMI(model))
            @test !(:brm_stratified_group_effects in law_names(previous))
            stored = BRM._rk_program_statements(BRM._rk_retained_program(previous))
            own = BRM._rk_program_statements(emitted)
            @test stored != own
            @test BRM._rk_older_program(backend, stored)
            @test BRM._rk_program_statements(BRM._rk_retained_program(
                BRM._rk_older_spelling(backend, BRM._RKLawEra(8)))) == stored
            # A level's rows are one partition: strict locality, and the
            # partition's value, gradient and footprint equal the
            # non-centred body's.
            reference = noncentred_build(backend)
            target = EXT._rk_translated(backend)
            u = 0.4 .* randn(Xoshiro(11), backend.model.layout.total)
            by = (; y=STRATA.g)
            a = prepare_partition(backend.model, target, :y; by, locality=:error)
            b = prepare_partition(reference.model, reference.translated, :y; by, locality=:error)
            qa = prepare_partition_sampler(backend.model, target, :y, u; by, locality=:error,
                compact=false, backend=AD)
            qb = prepare_partition_sampler(reference.model, reference.translated, :y, u; by,
                locality=:error, compact=false, backend=AD)
            ga, gb = similar(u), similar(u)
            for label in unique(STRATA.g)
                @test isequal(a(u, label), b(u, label))
                va, _ = partition_value_and_gradient!(qa, ga, u, label)
                vb, _ = partition_value_and_gradient!(qb, gb, u, label)
                @test isequal(va, vb)
                @test isequal(ga, gb)
                @test ReactiveKernels.partition_footprint(a.kernel, u, label, nothing).unconstrained ==
                    ReactiveKernels.partition_footprint(b.kernel, u, label, nothing).unconstrained
            end
            # A `gr(...)` block does not freeze its group levels yet
            # (`_rk_check_replay_groupings`): the replay rebuilds.
            replay = reprocess(backend, STRATA; freeze_constants=false)
            @test BRM._rk_program_statements(BRM._rk_retained_program(replay)) == own
            @test coordinate_names(replay.model.layout) == coordinate_names(backend.model.layout)
            exact_against_noncentred(replay)
        end
    end
end

@stestset "law era 2: Student-t, known-correlation and supplied-scale blocks" begin
    # A one-margin Student-t block states its Student-t law; its overlay is the
    # scale mixture the non-centred body samples.
    backend = RKBRMI(model_named("(1 | p | g) Student-t, constant nu"))
    emitted = EXT._rk_program(backend).emitted
    @test collect(law_names(backend)) == [:brm_student_t_group_effects]
    # Compared as printed text: the emitted bound is the number `Inf`.
    @test printed(definitions(emitted)[:brm_student_t_group_effects]) == printed(:(
        brm_student_t_group_effects(g, nu) = begin
            tau[1:1] .~ restricted.(Normal(0, 1), 0.0, Inf)
            b[1:length(levels(g)), 1:1] .~ StudentT.(nu, 0, tau[1])
            return b
        end))
    @test strip_lines(BRM._rk_law_overlay(emitted)) == strip_lines(quote
        b_p_g.z[1:length(levels(g_fit_levels)), 1:1] .~ Normal.(0, 1)
        b_p_g.w[1:length(levels(g_fit_levels))] .~ InverseGamma.(4 / 2, 4 / 2)
        b_p_g.b = sqrt.(b_p_g.w) .* (b_p_g.z .* b_p_g.tau[1])
    end)
    written = written_coordinates(backend)
    @test any(n -> startswith(string(n), "b_p_g.b."), written)
    @test !any(n -> startswith(string(n), "b_p_g.w."), written)
    @test any(n -> startswith(string(n), "b_p_g.w."), coordinate_names(backend.model.layout))

    # A sampled `nu` is passed by name; the Gaussian block beside it is era 1's.
    sampled = RKBRMI(model_named("(1 | p | g) Student-t, sampled nu, beside (1 | h)"))
    @test law_names(sampled) == Set([:brm_student_t_group_effects, :brm_group_effects])
    @test BRM._rk_program_law_eras(EXT._rk_program(sampled).emitted.laws) == Set([1, 2])
    @test !isempty(written_coordinates(sampled))

    # A known correlation factor and a known scale are inputs of the same law.
    known = RKBRMI(model_named("(1 + x | p | g) known correlation"))
    @test collect(law_names(known)) == [:brm_known_cor_correlated_group_effects]
    @test any(s -> Meta.isexpr(s, :call) && s.args[1] === :.~ &&
            Meta.isexpr(s.args[2], :call) && s.args[2].args[1] === :eachrow,
        definitions(EXT._rk_program(known).emitted)[:brm_known_cor_correlated_group_effects].args[2].args)
    @test !isempty(written_coordinates(known))
    @test !isempty(law_names(RKBRMI(model_named("(1 + x | p | g) known scale and correlation"))))

    # An R2D2 budget supplies the block's scales.
    for label in ("(1 | p | g) R2D2 scale", "two-margin R2D2 block")
        r2d2 = RKBRMI(model_named(label))
        @test any(name -> startswith(string(name), "brm_scaled_"), law_names(r2d2))
        @test !isempty(written_coordinates(r2d2))
    end
end

@stestset "law era 3: HSGP basis weights" begin
    # An ungrouped term states its weights as their law; its overlay draws the
    # standardized `beta_raw` and scales it by the spectral scales.
    plain = RKBRMI(model_named("hsgp(x)"))
    emitted = EXT._rk_program(plain).emitted
    @test collect(law_names(plain)) == [:brm_hsgp_effect]
    @test BRM._rk_law_era(:brm_hsgp_effect) == 3
    body = definitions(emitted)[:brm_hsgp_effect].args[2].args
    declared(name) = any(s -> Meta.isexpr(s, :call) && s.args[1] === :.~ &&
        Meta.isexpr(s.args[2], :ref) && s.args[2].args[1] === name, body)
    @test declared(:beta) && !declared(:beta_raw)
    @test printed(BRM._rk_law_overlay(emitted)) == printed(quote
        hsgp_x.beta_raw[1:prod(hsgp_x.modes)] .~ Normal.(0, 1)
        hsgp_x.beta = hsgp_x.beta_raw .* hsgp_x.spectral_scale
    end)
    @test !isempty(written_coordinates(plain))

    # A grouped term's scales are shared by every level (one row), unless a
    # hyper-predictor sets them by level.
    for (label, scales) in ("hsgp(x; by=g)" => :(transpose(hsgp_x.spectral_scale)),
            "hsgp(x; by=g) with sd by level" => :(hsgp_x.spectral_scale))
        grouped = RKBRMI(model_named(label))
        @test collect(law_names(grouped)) == [:brm_grouped_hsgp]
        @test printed(BRM._rk_law_overlay(EXT._rk_program(grouped).emitted)) == printed(quote
            hsgp_x.z[1:length(g_fit_levels), 1:prod(hsgp_x.modes)] .~ Normal.(0, 1)
            hsgp_x.beta = hsgp_x.z .* $scales
        end)
        @test !isempty(written_coordinates(grouped))
    end
    # Level-correlated weights are not independent: no law.
    @test isempty(law_names(RKBRMI(model_named("hsgp(x; by=g, cor=Omega), not converted"))))

    # An HSGP model's older programs: the non-centred one (every BRM through
    # 0.2.457 wrote its weights so) and the smooth-term spelling through 0.2.440.
    @test BRM._rk_older_spellings(plain) == [BRM._rk_with_noncentred_bodies, BRM._rk_with_legacy_smooth]
    @test BRM._rk_program_law_era(BRM._rk_program_statements(BRM._rk_retained_program(plain))) == 3
    @test isempty(law_names(BRM._RKLawEra(2)(() -> RKBRMI(model_named("hsgp(x)")))))
end

@stestset "law era 4: correlated Student-t blocks" begin
    # A correlated Student-t block states its multivariate Student-t law; its
    # overlay is the scale mixture the non-centred body samples.
    backend = RKBRMI(model_named("(1 + x | p | g) Student-t"))
    emitted = EXT._rk_program(backend).emitted
    @test collect(law_names(backend)) == [:brm_student_t_correlated_group_effects]
    @test BRM._rk_law_era(:brm_student_t_correlated_group_effects) == 4
    # Compared as printed text: the emitted bound is the number `Inf`.
    @test printed(definitions(emitted)[:brm_student_t_correlated_group_effects]) == printed(:(
        brm_student_t_correlated_group_effects(g, K, eta, nu) = begin
            tau[1:K] .~ restricted.(Normal(0, 1), 0.0, Inf)
            L ~ LKJCholesky(K, eta)
            eachrow(b[1:length(levels(g)), 1:K]) .~ MvTDistCholesky(nu, zeros(K), tau .* L)
            return b
        end))
    @test printed(BRM._rk_law_overlay(emitted)) == printed(quote
        b_p_g.z[1:length(levels(g_fit_levels)), 1:2] .~ Normal.(0, 1)
        b_p_g.w[1:length(levels(g_fit_levels))] .~ InverseGamma.(4.0 / 2, 4.0 / 2)
        b_p_g.b = sqrt.(b_p_g.w) .* (b_p_g.z * transpose(b_p_g.tau .* b_p_g.L))
    end)
    written = written_coordinates(backend)
    @test any(n -> startswith(string(n), "b_p_g.b."), written)
    @test !any(n -> startswith(string(n), "b_p_g.w."), written)
    @test any(n -> startswith(string(n), "b_p_g.w."), coordinate_names(backend.model.layout))

    # A known correlation factor is an input of the same law; its name holds
    # era 2's `_known_cor_` as well, and the newest era wins.
    known = RKBRMI(model_named("(1 + x | p | g) Student-t, known correlation"))
    @test collect(law_names(known)) == [:brm_student_t_known_cor_correlated_group_effects]
    @test BRM._rk_law_era(:brm_student_t_known_cor_correlated_group_effects) == 4
    @test !isempty(written_coordinates(known))
    # Supplied scales take `brm_scaled_`; a one-margin Student-t block stays era 2's.
    @test BRM._rk_law_era(:brm_scaled_student_t_correlated_group_effects) == 4
    @test BRM._rk_law_era(:brm_student_t_group_effects) == 2

    # Eras 2 and 3 wrote the block non-centred: their spelling states no law
    # for it, so a stored program of theirs is the non-centred one.
    model = model_named("(1 + x | p | g) Student-t")
    @test isempty(law_names(BRM._RKLawEra(3)(() -> RKBRMI(model))))
    @test BRM._rk_older_spellings(backend) == [BRM._rk_with_noncentred_bodies]
    # Beside an era-1 block, the older spelling is era 1's: the Gaussian block
    # stated as its law, the Student-t block non-centred.
    sampled = RKBRMI(model_named("(1 + x | p | g) Student-t, sampled nu, beside (1 | h)"))
    @test law_names(sampled) == Set([:brm_student_t_correlated_group_effects, :brm_group_effects])
    @test BRM._rk_program_law_eras(EXT._rk_program(sampled).emitted.laws) == Set([1, 4])
    @test BRM._rk_older_spellings(sampled) == [BRM._RKLawEra(1), BRM._rk_with_noncentred_bodies]
    era3 = BRM._RKLawEra(3)(() -> RKBRMI(model_named("(1 + x | p | g) Student-t, sampled nu, beside (1 | h)")))
    @test law_names(era3) == Set([:brm_group_effects])
    @test BRM._rk_program_law_era(BRM._rk_program_statements(BRM._rk_retained_program(era3))) == 1
    @test BRM._rk_program_law_era(BRM._rk_program_statements(BRM._rk_retained_program(sampled))) == 4
    @test !isempty(written_coordinates(sampled))
end

@stestset "law era 5: blocks inside a component's submodel" begin
    # The component's helper states its block as its law; the overlay reaches
    # it through the call, as `mu.<local>`.
    backend = RKBRMI(model_named("component with a correlated block"))
    emitted = EXT._rk_program(backend).emitted
    @test collect(law_names(backend)) == [:mu_component]
    @test BRM._rk_law_era(:mu_component) == 5
    text = printed(BRM._rk_law_overlay(emitted))
    @test occursin("mu.b_rates_g.z[", text)
    @test occursin("mu.b_rates_g.b = mu.b_rates_g.z * transpose(mu.b_rates_g.tau .* mu.b_rates_g.L)", text)
    helper = only(name for name in keys(definitions(emitted))
        if occursin("correlated_group_effects", string(name)))
    @test occursin("MvNormalCholesky(zeros(K), tau .* L)", printed(definitions(emitted)[helper]))
    written = written_coordinates(backend)
    @test any(n -> startswith(string(n), "mu.b_rates_g.b."), written)
    @test !any(n -> startswith(string(n), "mu.b_rates_g.z."), written)

    # A nested component's blocks are reached through both calls.
    nested = RKBRMI(model_named("nested component"))
    @test collect(law_names(nested)) == [:mu_component]
    @test occursin("mu.inner.b_rates_g.z[", printed(rkppl_overlay(nested)))

    # An HSGP term's weights are reached through the call too.
    smooth = RKBRMI(model_named("component with an hsgp term"))
    @test collect(law_names(smooth)) == [:mu_component]
    @test occursin("mu.hsgp_x.beta_raw", printed(rkppl_overlay(smooth)))

    # Eras 1-4 wrote a component's blocks non-centred.
    model = model_named("component with a correlated block")
    @test isempty(law_names(BRM._RKLawEra(4)(() -> RKBRMI(model))))
    @test BRM._rk_older_spellings(backend) == [BRM._rk_with_noncentred_bodies]
    student = RKBRMI(model_named("Student-t component beside (1 | h)"))
    @test law_names(student) == Set([:a_component, :brm_group_effects])
    @test BRM._rk_older_spellings(student) == [BRM._RKLawEra(1), BRM._rk_with_noncentred_bodies]
    era4 = BRM._RKLawEra(4)(() -> RKBRMI(model_named("Student-t component beside (1 | h)")))
    @test law_names(era4) == Set([:brm_group_effects])
    @test BRM._rk_program_law_era(BRM._rk_program_statements(BRM._rk_retained_program(era4))) == 1
    @test BRM._rk_program_law_era(BRM._rk_program_statements(BRM._rk_retained_program(student))) == 5
end

@stestset "law era 6: completions with known group totals" begin
    # The completion's call states the centred law; the overlay re-spells it
    # non-centred and observes the groups' placeholder in the caller's name.
    model = model_named("mi(v)::shares(tot, rows) .~ LogNormal, read")
    backend = RKBRMI(model; completions=:noncentered)
    emitted = EXT._rk_program(backend).emitted
    @test collect(law_names(backend)) == [:brm_missing_totals]
    @test BRM._rk_law_era(:brm_missing_totals) == 6
    law = printed(definitions(emitted)[:brm_missing_totals])
    @test occursin("y_free[axes(free_rows, 1)] .~ LogNormal.(", law)
    @test occursin("y_shares[axes(grouped_rows, 1)] ~ ", law)
    @test !occursin("z_shares", law) && !occursin("z_free", law)
    overlay = printed(rkppl_overlay(backend))
    @test occursin("v.z_shares[axes(v_shares_coordinates, 1)] .~ Normal.(0, 1)", overlay)
    @test occursin("v_shares_weights .~ ", overlay)
    @test any(n -> startswith(string(n), "v.y_shares."), written_coordinates(backend))
    @test !any(n -> startswith(string(n), "v.z_shares."), written_coordinates(backend))
    @test any(n -> startswith(string(n), "v.z_shares."), coordinate_names(backend.model.layout))
    @test Symbol("v.z_free") in authored_roles(rk_bound_plan(backend)).fitted
    # The unread completion states the same law. Only the shares contribute
    # coordinates to the fit because the free entry has no downstream use.
    unread = RKBRMI(model_named("mi(v)::shares(tot, rows) .~ LogNormal, unread"); completions=:noncentered)
    @test collect(law_names(unread)) == [:brm_missing_totals]
    roles = authored_roles(rk_bound_plan(unread))
    @test Symbol("v.z_shares") in roles.fitted
    @test Symbol("v.z_free") in roles.generated
    @test !any(n -> startswith(string(n), "v.z_free."), coordinate_names(unread.model.layout))
    # A bounded free part keeps the whole completion non-centred; centred
    # completions are the law itself.
    @test isempty(law_names(RKBRMI(model_named("mi(v)::shares(tot, rows) .~ Gamma, read");
        completions=:noncentered)))
    @test isempty(law_names(RKBRMI(model; completions=:centered)))
    # Eras 1-5 wrote the completion non-centred, the spelling of era 0, which a
    # checkpoint of theirs is recognised as.
    era5 = BRM._RKLawEra(5)(() -> RKBRMI(model; completions=:noncentered))
    @test isempty(law_names(era5))
    @test BRM._rk_older_spellings(backend) == [BRM._rk_with_noncentred_bodies]
    stored = BRM._rk_program_statements(BRM._rk_retained_program(era5))
    @test BRM._rk_program_law_era(stored) == 0
    @test BRM._rk_older_program(backend, stored)
    @test BRM._rk_program_law_era(BRM._rk_program_statements(BRM._rk_retained_program(backend))) == 6
end

@stestset "law era 7: collection cells and their earlier spelling" begin
    @testset "$label" for label in ("collection scalar block", "collection nested correlated block",
            "collection Student-t block", "collection nested scalar block", "collection HSGP block",
            "ordinary component beside collection blocks", "collection correlated block",
            "collection correlated Student-t block")
        model = model_named(label)
        backend = RKBRMI(model)
        emitted = EXT._rk_program(backend).emitted
        overlay = rkppl_overlay(backend)
        @test overlay !== nothing
        mixed = label == "ordinary component beside collection blocks"
        @test any(BRM._rk_overlay_has_cell, overlay.args)
        @test all(BRM._rk_overlay_has_cell, overlay.args) == !mixed
        @test 7 in BRM._rk_program_law_eras(emitted)
        @test BRM._rk_program_law_era(BRM._rk_program_statements(emitted)) == 7
        # The bare model draws its law's value, the backend its standardized
        # coordinates. No label count is fixed across these ragged records.
        written = string.(written_coordinates(backend))
        value, raw = label == "collection HSGP block" ? (".beta.", ".beta_raw.") : (".b.", ".z.")
        @test any(n -> occursin(value, n), written)
        @test !any(n -> occursin(raw, n), written)
        @test !any(n -> occursin(".z.", n), written)
        @test any(n -> occursin(raw, string(n)), coordinate_names(backend.model.layout))
        previous = BRM._RKLawEra(6)(() -> RKBRMI(model))
        @test isempty(law_names(previous)) == !mixed
        stored = BRM._rk_program_statements(BRM._rk_retained_program(previous))
        own = BRM._rk_program_statements(emitted)
        @test BRM._rk_program_law_era(stored) == (mixed ? 5 : 0)
        @test BRM._rk_program_law_eras(emitted) == (mixed ? Set([5, 7]) : Set([7]))
        @test stored != own
        @test BRM._rk_older_program(backend, stored)
        older = BRM._RKLawEra(6)(() -> BRM._rk_emit_ast(backend.plan))
        @test BRM._rk_program_statements(older) == stored
        # A collection's fitted group inputs are not exported by
        # brm_fitted_state; replay uses the training backend.
        replay = reprocess(backend, (; RECORDS..., records=reverse(RECORDS.records)))
        @test BRM._rk_program_statements(BRM._rk_retained_program(replay)) == own
        @test coordinate_names(replay.model.layout) == coordinate_names(previous.model.layout)
    end
    # An index on the declaration alone is not a cell scope.
    @test !BRM._rk_overlay_has_cell(:(b_g.z[1:3, 1:1] .~ Normal.(0, 1)))
    @test BRM._rk_overlay_has_cell(:(outer.v[i].z[1:3] .~ Normal.(0, 1)))
end

@stestset "law eras: an earlier era keeps a later era's blocks non-centred" begin
    model = model_named("(1 | p | g) Student-t, sampled nu, beside (1 | h)")
    current = RKBRMI(model)
    era1 = BRM._RKLawEra(1)(() -> RKBRMI(model))
    era0 = BRM._rk_with_noncentred_bodies(() -> RKBRMI(model))
    @test law_names(era1) == Set([:brm_group_effects])
    @test isempty(law_names(era0))
    programs = [BRM._rk_program_statements(BRM._rk_retained_program(rk)) for rk in (current, era1, era0)]
    @test allunique(programs)
    @test BRM._rk_program_law_era.(programs) == [2, 1, 0]
    @test BRM._rk_older_spellings(current) == [BRM._RKLawEra(1), BRM._rk_with_noncentred_bodies]
    @test BRM._rk_program_of_spelling(BRM._RKLawEra(1), programs[2])
    @test !BRM._rk_program_of_spelling(BRM._RKLawEra(1), programs[1])
    @test !BRM._rk_program_of_spelling(BRM._RKLawEra(1), programs[3])
    # A model whose laws are all era 1's writes the same program in eras 1 and 2.
    gaussian = model_named("(1 + x | g) correlated")
    @test BRM._rk_program_statements(BRM._rk_retained_program(RKBRMI(gaussian))) ==
        BRM._rk_program_statements(BRM._rk_retained_program(BRM._RKLawEra(1)(() -> RKBRMI(gaussian))))
    @test BRM._rk_older_spellings(RKBRMI(gaussian)) == [BRM._rk_with_noncentred_bodies]
    # Only era 2 blocks: era 1 writes the non-centred program, listed once.
    student = RKBRMI(model_named("(1 | p | g) Student-t, constant nu"))
    @test BRM._rk_older_spellings(student) == [BRM._rk_with_noncentred_bodies]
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

@stestset "a law callee read outside an overlayable call is refused" begin
    emitted = EXT._rk_program(RKBRMI(last(MODELS[1])())).emitted
    callee = only(keys(emitted.laws))
    # Scan calls remain outside the overlay contract.
    for extra in (:(extra = $callee), :(@scan for i in 1:2
            extra[i] ~ $callee()
        end))
        main = Expr(:block, emitted.main.args..., extra)
        @test_throws r"where no standard overlay reaches" BRM._rk_law_overlay(BRM._rk_with_main(emitted, main))
    end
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
        y .~ Normal.(mu, sigma)
    end))) === nothing
    @test rkppl_source(RKBRMI(@brm(DATA, begin
        sigma ~ Exponential(1)
        mu ~ 1 + x
        y .~ Normal.(mu, sigma)
    end)); part=:overlay) == ""
end

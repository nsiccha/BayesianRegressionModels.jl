include(joinpath(@__DIR__, "fitting_packages.jl"))
include(joinpath(@__DIR__, "nlme_fixtures.jl"))
using LogDensityProblems, LinearAlgebra, Random
include(joinpath(@__DIR__, "nlme_unit_checks.jl"))

include(joinpath(@__DIR__, "nlme_completion_fixture.jl"))

function ordinary_gathered_completion(data)
    @brm data begin
        mu ~ 1 + x + (1 | subject)
        y .~ Normal.(mu, 0.5)
        mu_pub = mu[pos]
        mi(v) .~ LogNormal.(mu_pub, 0.5)
        lv = log.(v)
        w .~ Normal.(lv, 0.5)
    end
end

@stestset "ordinary completions can repeat source rows on a longer response axis" begin
    data = merge(COMPLETION_AXES_DATA, (;
        pos=repeat(COMPLETION_AXES_DATA.pos, 2),
        v=repeat(COMPLETION_AXES_DATA.v, 2), w=fill(1., 16)))
    rk = RKBRMI(ordinary_gathered_completion(data); completions=:noncentered)
    v = brm_nlme_view(rk; subject_group=:subject)
    missing_rows = findall(ismissing, data.v)
    owned = [v.subject[only(findall(==(Symbol("v.z_mis.", k)), v.coordinates))]
        for k in eachindex(missing_rows)]
    @test owned == data.subject[data.pos[missing_rows]]
    m = brm_nlme_model(rk; ad_backend=NLME_AD, subject_group=:subject)
    check_lockstep(m, Xoshiro(49))
    check_unit_problems(m, Xoshiro(50))
end

@stestset "same-length completion gathers preserve row order and reject coupled groups" begin
    data = merge(COMPLETION_AXES_DATA, (;
        pos=[8, 7, 2, 1, 12, 11, 5, 10, 3, 4, 6, 9],
        v=vcat(COMPLETION_AXES_DATA.v, [2., 3., 2., 4.]),
        part=vcat(COMPLETION_AXES_DATA.part, [5, 5, 6, 6]),
        w=fill(1., 12), lo=fill(0.2, 12)))
    rk = RKBRMI(gathered_completion(data); completions=:noncentered)
    v = brm_nlme_view(rk; subject_group=:subject)
    @test v.subject[only(findall(==(Symbol("v.z_shares.1")), v.coordinates))] == 2
    @test v.subject[only(findall(==(Symbol("v.z_free.1")), v.coordinates))] == 2
    m = brm_nlme_model(rk; ad_backend=NLME_AD, subject_group=:subject)
    @test only(last(a) for a in m.attribution if first(a) === :v_obs) == data.subject[data.pos[8:12]]
    check_unit_problems(m, Xoshiro(47))
    crossed = merge(data, (; pos=[8, 1, data.pos[3:end]...]))
    bad = RKBRMI(gathered_completion(crossed); completions=:noncentered)
    @test_throws BRM.BRMNLMEViewError brm_nlme_view(bad; subject_group=:subject)
end

@stestset "gathered completion coordinates and terms belong to their source subjects" begin
    rk = RKBRMI(gathered_completion(COMPLETION_AXES_DATA); completions=:noncentered)
    v = brm_nlme_view(rk; subject_group=:subject)
    for (name, owner) in zip(["v.z_shares.1", "v.z_shares.2", "v.z_shares.3", "v.z_free.1"], [2, 1, 3, 2])
        k = only(findall(==(Symbol(name)), v.coordinates))
        @test v.role[k] === :subject_effect
        @test v.subject[k] == owner
    end
    m = brm_nlme_model(rk; ad_backend=NLME_AD, subject_group=:subject)
    @test only(last(a) for a in m.attribution if first(a) === :v_shares_weights) == [2, 1, 3]
    check_lockstep(m, Xoshiro(43))
    check_unit_problems(m, Xoshiro(44))
end

@stestset "bounded free entries retain their density as subject draws" begin
    rk = RKBRMI(bounded_gathered_completion(COMPLETION_AXES_DATA); completions=:noncentered)
    v = brm_nlme_view(rk; subject_group=:subject)
    k = only(findall(==(Symbol("v.z_free.1")), v.coordinates))
    @test v.role[k] === :subject_effect
    @test v.subject[k] == 2
    m = brm_nlme_model(rk; ad_backend=NLME_AD, subject_group=:subject)
    check_lockstep(m, Xoshiro(45))
    check_unit_problems(m, Xoshiro(46))
end

@stestset "bounded free weights follow three different source subjects" begin
    d = COMPLETION_AXES_DATA
    data = merge(d, (; pos=[d.pos; 3; 10], v=[d.v; missing; missing],
        part=[d.part; 5; 6], w=ones(10), lo=collect(0.1:0.1:1.0)))
    rk = RKBRMI(bounded_gathered_completion(data); completions=:noncentered)
    m = brm_nlme_model(rk; ad_backend=NLME_AD, subject_group=:subject)
    owners = data.subject[data.pos[[7, 9, 10]]]
    @test only(last(a) for a in m.attribution if first(a) === :v_free_weights) == owners
    for (j, owner) in enumerate(owners)
        k = only(findall(==(Symbol("v.z_free.", j)), m.view.coordinates))
        @test m.view.subject[k] == owner
    end
    check_lockstep(m, Xoshiro(51))
    check_unit_problems(m, Xoshiro(52))

    # The first total now couples two subjects through its shares.
    crossed = merge(data, (; pos=[8, 1, data.pos[3:end]...]))
    bad = RKBRMI(bounded_gathered_completion(crossed); completions=:noncentered)
    @test_throws BRM.BRMNLMEViewError brm_nlme_view(bad; subject_group=:subject)
end

@stestset "the indexed bounded weight plate replays only with its original density" begin
    model = bounded_gathered_completion(COMPLETION_AXES_DATA)
    rk = RKBRMI(model; completions=:noncentered)
    state = brm_fitted_state(rk)
    program = copy(state.program)
    i = only(findall(contains("brm_entry_weights_3(z, x,"), program))
    program[i] = "definition: " * BRM._rk_program_text(:(ReactiveKernels.@kernel brm_entry_weights_3(
            z, x, argument_1, argument_2, argument_3) = begin
        indices = eachindex(z)
        weights = ReactiveKernels.plate(indices) do k
            brm_value_function(z[k], x[k], argument_1 isa Real ? argument_1 : argument_1[k],
                argument_2 isa Real ? argument_2 : argument_2[k],
                argument_3 isa Real ? argument_3 : argument_3[k])
        end
        return weights
    end))
    @test program[i] != state.program[i]
    @test BRM._rk_identity_program(BRM._rk_retained_program(rk), rk.plan)[i] == program[i]
    replay = RKBRMI(model, BRM._rk_with_fitted_program(state, program))
    @test brm_fitted_state(replay).program == state.program
    # An earlier fit can lack a helper that a newly stated completion
    # inserts before this plate. Translate only the original definition
    # in place. The subsequent whole-program check decides what may be absent.
    emitted = BRM._rk_retained_program(rk)
    earlier(lines) = deleteat!(copy(lines), i - 1)
    @test BRM._rk_stored_explicit_program(earlier(program), emitted) == earlier(state.program)
    program[i] = replace(program[i], "x[k]" => "x[1]")
    @test BRM._rk_stored_explicit_program(earlier(program), emitted) == earlier(program)
    @test_throws "emits this model differently from this one" RKBRMI(
        model, BRM._rk_with_fitted_program(state, program))
end

# A table of as many devices as there are observations is still no column of the
# units' rows: its entries belong to the devices, whoever reads them.
@stestset "a table as long as the data keeps its own rows" begin
    law_model(d) = @brm d begin
        sigma ~ Exponential(1)
        mi(a) .~ Normal.(0.5, 1.0)
        eta ~ 1 + (1 | region)
        y .~ Normal.(eta .+ a[device], sigma)
    end
    # The table's law and a predictor have the devices' rows too.
    predictor_model(d) = @brm d begin
        sigma ~ Exponential(1)
        mu_a ~ 1 + w
        mi(a) .~ Normal.(mu_a, 1.0)
        dev ~ 1 + a
        read = dev[device]
        eta ~ 1 + read + (1 | region)
        y .~ Normal.(eta, sigma)
    end
    named_model(d) = @brm d begin
        sigma ~ Exponential(1)
        mi(a) .~ Normal.(0.5, 1.0)
        read = a[device]
        eta ~ 1 + read + (1 | region)
        y .~ Normal.(eta, sigma)
    end
    long = Vector{Union{Missing,Float64}}(randn(Xoshiro(2), 16))
    long[[3, 7]] .= missing
    d = (; region=repeat(1:4, inner=4), a=long, w=randn(Xoshiro(3), 16), y=randn(Xoshiro(4), 16),
        device=[1, 2, 4, 5, 3, 6, 8, 9, 7, 10, 11, 12, 3, 13, 14, 15])
    for model in (named_model, law_model, predictor_model), completions in (nothing, :noncentered)
        x = completions === nothing ? RKBRMI(model(d)) : RKBRMI(model(d); completions)
        view = brm_nlme_view(x)
        entries = findall(n -> startswith(string(n), "a."), view.coordinates)
        @test length(entries) == 2 && all(==(:shared_latent), view.role[entries])
        # One row more in the table, which nothing reads: the same model of the data.
        longer = RKBRMI(model((; d..., a=[d.a; 0.7], w=[d.w; 0.1]));
            (completions === nothing ? (;) : (; completions))...)
        @test brm_nlme_view(longer).role == view.role
        @test brm_nlme_model(x; ad_backend=NLME_AD) isa BRMNLMEModel
    end
end

# A covariate with one row per unit is on the units' rows, though the observations
# read it through an index: the index that also picks their unit's effects.
@stestset "a unit's own covariate read through an index stays the unit's" begin
    d = (; region=1:4, a=Union{Missing,Float64}[0.2, missing, -0.4, missing],
        owner=[2, 2, 1, 4, 3, 3, 4, 1], y=randn(Xoshiro(4), 8))
    x = RKBRMI((@brm d begin
        sigma ~ Exponential(1)
        mi(a) .~ Normal.(0.5, 1.0)
        eta ~ 1 + (1 | region)
        y .~ Normal.(eta[owner] .+ a[owner], sigma)
    end); completions=:noncentered)
    view = brm_nlme_view(x; subject_group=:region)
    entries = [findfirst(==(Symbol("a.z_mis.", k)), view.coordinates) for k in 1:2]
    @test view.role[entries] == [:subject_effect, :subject_effect]
    @test view.subject[entries] == [2, 4]
    @test brm_nlme_model(x; ad_backend=NLME_AD, subject_group=:region) isa BRMNLMEModel
end

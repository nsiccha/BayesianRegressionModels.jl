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

# A column read only through an index is no table when its law has unit draws. The
# terms name their groupings in different places, and a law can read another column
# whose missing entries are unit draws.
@stestset "a column whose law has unit draws is no table" begin
    hsgp_model(d) = @brm d begin
        sigma ~ Exponential(1)
        mu_a ~ 1 + hsgp(t; k=4, by=region)
        mi(a) .~ Normal.(mu_a, 1.0)
        read = a[pos]
        y .~ Normal.(read, sigma)
    end
    cdar_model(d) = @brm d begin
        sigma ~ Exponential(1)
        mu_a ~ 1 + cdar(step; by=region)
        mi(a) .~ Normal.(mu_a, 1.0)
        read = a[pos]
        y .~ Normal.(read, sigma)
    end
    chain_model(d) = @brm d begin
        sigma ~ Exponential(1)
        mi(b) .~ Normal.(0.2, 1.0)
        mi(a) .~ Normal.(b, 1.0)
        read = a[pos]
        eta ~ 1 + b + (1 | region)
        z .~ Normal.(eta, sigma)
        y .~ Normal.(read, sigma)
    end
    column(seed, gaps) = (v = Vector{Union{Missing,Float64}}(randn(Xoshiro(seed), 16));
        v[gaps] .= missing; v)
    d = (; region=repeat(1:4, inner=4), step=repeat(1:4, 4), t=repeat([-1.0, -0.3, 0.4, 1.0], 4),
        a=column(2, [3, 7, 14]), b=column(3, [2, 9]), y=randn(Xoshiro(4), 16),
        z=randn(Xoshiro(5), 16),
        pos=[5, 6, 7, 8, 1, 2, 3, 4, 13, 14, 15, 16, 9, 10, 11, 12])
    for model in (hsgp_model, cdar_model, chain_model)
        x = RKBRMI(model(d); completions=:noncentered)
        m = brm_nlme_model(x; ad_backend=NLME_AD, subject_group=:region)
        entries = findall(startswith("a.") ∘ string, m.view.coordinates)
        @test m.view.subject[entries] == d.region[[3, 7, 14]]
        @test only(last(o) for o in m.attribution if first(o) === :y) == d.region[d.pos]
        check_unit_problems(m, Xoshiro(48))
    end
end

@stestset "a predictor of a table that is as long as the data" begin
    # `dev` has one row per device and no unit draws, so it says nothing on whose
    # observation it is, whichever part of the law names it first.
    device_model(d) = @brm d begin
        sigma ~ Exponential(1)
        dev ~ 1 + w
        eta ~ 1 + x + (1 | region)
        y .~ Normal.(eta .+ dev[device], sigma)
    end
    swapped_model(d) = @brm d begin
        sigma ~ Exponential(1)
        dev ~ 1 + w
        eta ~ 1 + x + (1 | region)
        y .~ Normal.(dev[device] .+ eta, sigma)
    end
    d = (; region=repeat(1:4, inner=4), x=randn(Xoshiro(2), 16), w=randn(Xoshiro(3), 16),
        y=randn(Xoshiro(4), 16),
        device=[1, 2, 4, 5, 3, 6, 8, 9, 7, 10, 11, 12, 3, 13, 14, 15])
    for model in (device_model, swapped_model)
        m = brm_nlme_model(RKBRMI(model(d)); ad_backend=NLME_AD)
        @test only(last(o) for o in m.attribution if first(o) === :y) == d.region
        check_unit_problems(m, Xoshiro(49))
    end
    # Two parts with unit draws of different regions are still refused.
    coupled_model(d) = @brm d begin
        sigma ~ Exponential(1)
        eta ~ 1 + x + (1 | region)
        y .~ Normal.(eta .+ eta[device], sigma)
    end
    @test_throws BRM.BRMNLMEViewError brm_nlme_model(RKBRMI(coupled_model(d)); ad_backend=NLME_AD)
end

# A cell's result belongs to the units whose draws its inputs have, row by row. A
# predictor of a table that has as many rows as the data by chance says nothing on it.
@stestset "a plate's result has the rows of its unit draws" begin
    pos = [5, 6, 7, 8, 1, 2, 3, 4, 13, 14, 15, 16, 9, 10, 11, 12]
    d = (; region=repeat(1:4, inner=4), x=randn(Xoshiro(2), 16), w=randn(Xoshiro(3), 16),
        y=randn(Xoshiro(4), 16), scale=1 .+ rand(Xoshiro(5), 16), pos, device=pos,
        a=(a = Vector{Union{Missing,Float64}}(randn(Xoshiro(7), 16)); a[[3, 7, 14]] .= missing; a))
    owners(m, name) = only(last(o) for o in m.attribution if first(o) === name)
    fitted_model(model) = brm_nlme_model(RKBRMI(model; completions=:noncentered);
        ad_backend=NLME_AD, subject_group=:region)
    function check(model, name, expected)
        m = fitted_model(model)
        @test owners(m, name) == expected
        check_unit_problems(m, Xoshiro(50))
        m
    end
    check((@brm d begin
        sigma ~ Exponential(1)
        dev ~ 1 + w
        eta ~ 1 + x + (1 | region)
        @plate for i in eachindex(eta)
            pred[i] = tanh(eta[i]) * scale[i]
        end
        y .~ Normal.(pred .+ dev[device], sigma)
    end), :y, d.region)
    # Read through an index, the cells are the index's.
    check((@brm d begin
        sigma ~ Exponential(1)
        mu ~ 1 + w
        eta ~ 1 + x + (1 | region)
        @plate for i in eachindex(eta)
            pred[i] = tanh(eta[i]) * scale[i]
        end
        y .~ Normal.(pred[pos] .+ mu[pos], sigma)
    end), :y, d.region[pos])
    # The missing entries of a column whose law reads the cells are their units'.
    m = check((@brm d begin
        sigma ~ Exponential(1)
        dev ~ 1 + w
        eta ~ 1 + x + (1 | region)
        @plate for i in eachindex(eta)
            pred[i] = tanh(eta[i]) * scale[i]
        end
        mi(a) .~ Normal.(pred .+ dev[device], 1.0)
        y .~ Normal.(a, sigma)
    end), :y, d.region)
    entries = findall(startswith("a.") ∘ string, m.view.coordinates)
    @test m.view.subject[entries] == d.region[[3, 7, 14]]
    # A plate over the devices has no unit draws, so it is no reason to refuse the model.
    check((@brm d begin
        sigma ~ Exponential(1)
        dev ~ 1 + w
        eta ~ 1 + x + (1 | region)
        @plate for i in eachindex(dev)
            shift[i] = tanh(dev[i])
        end
        y .~ Normal.(eta .+ shift[device], sigma)
    end), :y, d.region)
end

# A cell that picks its own row of the unit draws has that row's unit. Neither the order
# of the data nor another index of the law says so, and where the row cannot be traced
# an observation is measured and the law of missing values refused.
@stestset "a plate's cell picks its own row of the unit draws" begin
    pos = [5, 6, 7, 8, 1, 2, 3, 4, 13, 14, 15, 16, 9, 10, 11, 12]
    back = reverse(1:16)
    with_gaps(rows) = (v = Vector{Union{Missing,Float64}}(randn(Xoshiro(7), 16));
        v[rows] .= missing; v)
    d = (; region=repeat(1:4, inner=4), x=randn(Xoshiro(2), 16), w=randn(Xoshiro(3), 16),
        y=randn(Xoshiro(4), 16), scale=1 .+ rand(Xoshiro(5), 16), pos, device=pos, back,
        a=with_gaps([3, 7, 14]), t=with_gaps([1, 2]))
    own = d.region[back]
    lowered(model) = RKBRMI(model; completions=:noncentered)
    view(rk) = brm_nlme_view(rk; subject_group=:region)
    function traced(rk)
        v = view(rk)
        BRM._brm_nlme_row_subjects(rk, BRM._brm_nlme_row_units(v), (:region,), ())
    end
    subjects(v, name) = v.subject[findall(startswith("$name.") ∘ string, v.coordinates)]
    observed(law) = traced(lowered(law(d))).observations[:y]
    @test observed(d -> @brm d begin
        sigma ~ Exponential(1)
        dev ~ 1 + w
        eta ~ 1 + x + (1 | region)
        @plate for i in eachindex(scale)
            pred[i] = tanh(eta[back[i]]) * scale[i]
        end
        y .~ Normal.(pred .+ dev[device], sigma)
    end) == own
    # Both parts are read at `pos`, which says nothing on the rows inside the cells.
    @test observed(d -> @brm d begin
        sigma ~ Exponential(1)
        dev ~ 1 + w
        eta ~ 1 + x + (1 | region)
        @plate for i in eachindex(scale)
            pred[i] = tanh(eta[back[i]]) * scale[i]
        end
        y .~ Normal.(pred[pos] .+ dev[pos], sigma)
    end) == own[pos]
    @test observed(d -> @brm d begin
        sigma ~ Exponential(1)
        eta ~ 1 + x + (1 | region)
        @plate for i in eachindex(scale)
            pred[i] = tanh(eta[back[i]]) * scale[i]
        end
        y .~ Normal.(pred[pos], sigma)
    end) == own[pos]
    # The missing entries belong to the units of the rows the cells pick.
    rk = lowered(@brm d begin
        sigma ~ Exponential(1)
        dev ~ 1 + w
        eta ~ 1 + x + (1 | region)
        @plate for i in eachindex(scale)
            pred[i] = tanh(eta[back[i]]) * scale[i]
        end
        mi(a) .~ Normal.(pred .+ dev[device], 1.0)
        y .~ Normal.(a, sigma)
    end)
    @test subjects(view(rk), :a) == own[[3, 7, 14]] == [4, 3, 1]
    check_unit_problems(brm_nlme_model(rk; ad_backend=NLME_AD, subject_group=:region),
        Xoshiro(51))
    # An index computed in the cell is not traced: `y` is measured ...
    rk = lowered(@brm d begin
        sigma ~ Exponential(1)
        dev ~ 1 + w
        eta ~ 1 + x + (1 | region)
        @plate for i in eachindex(scale)
            pred[i] = tanh(eta[17 - pos[i]]) * scale[i]
        end
        y .~ Normal.(pred .+ dev[device], sigma)
    end)
    @test traced(rk).observations[:y] === missing
    m = brm_nlme_model(rk; ad_backend=NLME_AD, subject_group=:region)
    @test only(last(o) for o in m.attribution if first(o) === :y) == d.region[17 .- pos]
    check_unit_problems(m, Xoshiro(52))
    # ... and a law of missing values is refused, also next to a traced part.
    untraced(law) = view(lowered(law(d)))
    @test_throws r"`mi\(a\)`: the subjects of its entries are unknown.*`pred` reads `eta`" untraced(
        d -> @brm d begin
            sigma ~ Exponential(1)
            eta ~ 1 + x + (1 | region)
            @plate for i in eachindex(scale)
                pred[i] = tanh(eta[17 - pos[i]]) * scale[i]
            end
            mi(a) .~ Normal.(pred .+ eta, 1.0)
            y .~ Normal.(a, sigma)
        end)
    # What the message says to write instead.
    @test subjects(untraced(d -> @brm d begin
        sigma ~ Exponential(1)
        eta ~ 1 + x + (1 | region)
        picked = eta[back]
        @plate for i in eachindex(scale)
            pred[i] = tanh(picked[i]) * scale[i]
        end
        mi(a) .~ Normal.(pred, 1.0)
        y .~ Normal.(a, sigma)
    end), :a) == [4, 3, 1]
    # A table of devices stays one next to a plate over the devices without unit draws.
    rk = lowered(@brm d begin
        sigma ~ Exponential(1)
        dev ~ 1 + w
        eta ~ 1 + x + (1 | region)
        mi(t) .~ Normal(0, 1)
        @plate for i in eachindex(dev)
            shift[i] = tanh(dev[i])
        end
        y .~ Normal.(eta .+ t[device] .+ shift[device], sigma)
    end)
    @test all(iszero, subjects(view(rk), :t))
    @test traced(rk).observations[:y] == d.region
end

# The unit of `region` whose draws move each of the `n` densities of `y`.
function moved(rk, n)
    view, query = brm_nlme_view(rk; subject_group=:region), BRM._rk_pointwise_query(rk)
    densities(u) = copy(collect(BRM._rk_pointwise_values(query, u).y))
    u = [0.1 + 0.01k for k in eachindex(view.coordinates)]
    base, unit = densities(u), zeros(Int, n)
    for (g, block) in enumerate(view.subject_coordinates), j in block
        startswith(string(view.coordinates[j]), "a.") && continue
        shifted = copy(u)
        shifted[j] += 0.3
        unit[findall(densities(shifted) .!= base)] .= g
    end
    unit
end

# Four cells of lengths 2, 0, 1 and 1 have four entries. Joining them explicitly
# assigns the missing second entry to unit 1, while the scalar control assigns
# the second cell to unit 2. Compare the view with the densities that move
# with each unit's draw. The single-unit queries below test the per-cell sums.
two_entries(x) = [x, x]
@stestset "the entries of a plate's cells are not counted as cells" begin
    d = (; region=1:4, x=[0.3, -0.2, 0.5, 0.1], y=[0.2, -0.4, 0.1, 0.6],
        t=[[1.0, 1.5], Float64[], [0.5], [2.0]], a=[0.4, missing, -0.3, 0.8])
    lowered(model) = RKBRMI(model; completions=:noncentered)
    function traced(rk)
        v = brm_nlme_view(rk; subject_group=:region)
        v, BRM._brm_nlme_row_subjects(rk, BRM._brm_nlme_row_units(v), (:region,), ())
    end
    entry(v) = only(v.subject[findall(startswith("a.") ∘ string, v.coordinates)])
    vectors = lowered(@brm d begin
        sigma ~ Exponential(1)
        eta ~ 1 + x + (1 | region)
        @plate for i in eachindex(eta)
            pred[i] = eta[i] .* t[i]
        end
        loc = reduce(vcat, pred) .+ x
        mi(a) .~ Normal.(loc, 1.0)
        y .~ Normal.(loc .+ a, sigma)
    end)
    @test_throws "model code follows Julia" lowered(@brm d begin
        sigma ~ Exponential(1)
        eta ~ 1 + x + (1 | region)
        @plate for i in eachindex(eta)
            pred[i] = eta[i] .* t[i]
        end
        y .~ Normal.(pred, sigma)
    end)
    v, owned = traced(vectors)
    @test entry(v) == 1
    @test owned.observations[:y] == moved(vectors, 4) == [1, 1, 3, 4]
    numbers = lowered(@brm d begin
        sigma ~ Exponential(1)
        eta ~ 1 + x + (1 | region)
        @plate for i in eachindex(eta)
            pred[i] = eta[i] * (1 + sum(t[i]))
        end
        loc = pred .+ x
        mi(a) .~ Normal.(loc, 1.0)
        y .~ Normal.(loc .+ a, sigma)
    end)
    v, owned = traced(numbers)
    @test entry(v) == 2
    @test owned.observations[:y] == moved(numbers, 4) == 1:4
    m = brm_nlme_model(numbers; ad_backend=NLME_AD, subject_group=:region)
    @test only(last(o) for o in m.attribution if first(o) === :y) == 1:4
    check_unit_problems(m, Xoshiro(53))
    # The code of a cell that calls a function giving a vector does not show how many
    # entries it has: the units of `y` are left to be measured.
    longer = (; d..., y=[0.2, -0.4, 0.1, 0.6, 0.3, -0.1, 0.5, 0.0], w=0.1 .* (1:8))
    unknown = lowered(@brm longer begin
        sigma ~ Exponential(1)
        eta ~ 1 + x + (1 | region)
        @plate for i in eachindex(eta)
            pred[i] = two_entries(eta[i])
        end
        loc = reduce(vcat, pred) .+ w
        y .~ Normal.(loc, sigma)
    end)
    @test traced(unknown)[2].observations[:y] === missing
    @test moved(unknown, 8) == repeat(1:4, inner=2)
end

# `sum.(pred)` calls `sum` once for each cell and has one row per cell, whatever the
# cells' lengths. `reduce(vcat, pred)` has one row per entry.
weighted_total(v; weight) = weight * sum(v)
scaled_total(v, by, scale) = by * scale * sum(v)
total_or_cell(v) = length(v) > 9 ? v : sum(v)
@stestset "a dotted call over a plate has a row per cell and a joined plate one per entry" begin
    d = (; region=1:4, x=[0.3, -0.2, 0.5, 0.1], y=[0.2, -0.4, 0.1, 0.6],
        t=[[1.0], [1.0, 2.0], [1.0], Float64[]], a=[0.4, 0.8, missing, -0.3])
    longer = (; d..., t=[ones(3), ones(2), ones(4), ones(1)])
    cells = (:(eta ~ 1 + x + (1 | region)), :(@plate for i in eachindex(eta)
        pred[i] = eta[i] .* t[i]
    end))
    gap = (:(mi(a) .~ Normal.(loc, 1.0)), :(y .~ Normal.(loc .+ a, sigma)))
    ordinary = (:(y .~ Normal.(loc, sigma)),)
    model(d, lines, law) = Base.invokelatest(brm(
        Expr(:block, :(sigma ~ Exponential(1)), cells..., lines..., law...);
        mod=@__MODULE__), d)
    lowered(d, lines, law) = RKBRMI(model(d, lines, law); completions=:noncentered)
    view(rk) = brm_nlme_view(rk; subject_group=:region)
    entry(v) = only(v.subject[findall(startswith("a.") ∘ string, v.coordinates)])
    function attribution(rk)
        v = view(rk)
        point = [0.1 + 0.01k for k in eachindex(v.coordinates)]
        BRM._brm_nlme_attribution(rk, v, BRM._rk_pointwise_query(rk), point)
    end
    # The draw of the empty cell's unit moves nothing. Entries and cells are both four.
    per_cell, per_entry = [1, 2, 3, 0], [1, 2, 2, 3]
    for (units, lines) in ((per_cell, (:(loc = sum.(pred)),)),
            (per_cell, (:(loc = scaled_total.(pred, eta, sigma)),)),
            (per_cell, (:(loc = weighted_total.(pred; weight=2.0)),)),
            (per_cell, (:(loc = weighted_total.(pred; weight=sigma)),)),
            (per_cell, (:(q = sum.(pred)), :(loc = identity.(q)))),
            (per_entry, (:(loc = reduce(vcat, pred)),)),
            (per_entry, (:(q = reduce(vcat, pred)), :(loc = identity.(q)))))
        rk = lowered(d, lines, gap)
        @test entry(view(rk)) == units[3]
        @test moved(rk, 4) == units
    end
    @test attribution(lowered(d, (:(loc = sum.(pred)),), ordinary)) == ([:y => 1:4], Symbol[])
    # Ten entries in four cells.
    rk = lowered(longer, (:(loc = sum.(pred)),), gap)
    @test entry(view(rk)) == 3
    @test moved(rk, 4) == 1:4
    @test attribution(lowered(longer, (:(loc = sum.(pred)),), ordinary)) ==
        ([:y => 1:4], Symbol[])
    # The value of each unit alone, from the query that computes only that unit's rows.
    # Every unit has one row, whose cell has 3, 2, 4 or 1 entries, all equal. Before
    # ReactiveKernels 0.2.434 the first law stopped with an error, and the plate used the
    # first entry of each cell instead of the sum, without an error.
    in_plate = (:(@plate for i in eachindex(loc)
        y[i] ~ Normal(loc[i], sigma)
    end),)
    for law in (ordinary, in_plate)
        rk = lowered(longer, (:(loc = sum.(pred)),), law)
        v = view(rk)
        point = [0.1 + 0.07k for k in eachindex(v.coordinates)]
        at(name) = point[only(findall(==(Symbol(name)), v.coordinates))]
        sd = exp(point[only(findall(==(:subject_scale), v.role))])
        eta = [at("pop_eta.beta_pop.1") + at("pop_eta.beta_pop.2") * longer.x[i] +
            sd * point[only(v.subject_coordinates[i])] for i in 1:4]
        expected = [logpdf(Normal(n * eta[i], exp(at("sigma"))), longer.y[i])
            for (i, n) in enumerate((3, 2, 4, 1))]
        @test BRM._rk_pointwise_values(BRM._rk_pointwise_query(rk), point).y ≈ expected
        partitioned = BRM._rk_nlme_partitioned(rk, v)
        queries = BRM._brm_nlme_cell_queries(rk,
            BRM._brm_nlme_subject_cells(rk, v, attribution(rk)...), partitioned, point)
        units = BRM._brm_nlme_partition_queries(rk, queries, v, point, partitioned;
            prepared=point)
        @test units.labels == Set(1:4)
        alone = [BRM._rk_nlme_partition_value(units.query, point, i) for i in 1:4]
        @test alone ≈ expected
    end
    # What is not known to give one number per cell is refused for a missing value, and
    # measured for an observation. One that no unit's draw moves counts for the first unit.
    for lines in ((:(loc = total_or_cell.(pred)),), (:(q = pred .* x), :(loc = sum.(q))))
        @test_throws r"`mi\(a\)`: the subjects of its entries are unknown.*reads cells of a" view(
            lowered(d, lines, gap))
    end
    @test attribution(lowered(d, (:(loc = total_or_cell.(pred)),), ordinary)) ==
        ([:y => [1, 2, 3, 1]], [:y])
    # Joined cells are traced on the plate's own result only. The message names two
    # ways to write it, and both give the entry its unit.
    for lines in ((:(loc = reduce(vcat, 2 .* pred)),),
            (:(q = 2 .* pred), :(loc = reduce(vcat, q))),
            (:(loc = reduce(vcat, pred .* x)),))
        @test_throws r"traced only on a `@plate`'s own result.*join first" view(
            lowered(d, lines, gap))
        @test attribution(lowered(d, lines, ordinary)) == ([:y => per_entry], [:y])
    end
    for lines in ((:(loc = 2 .* reduce(vcat, pred)),),
            (:(@plate for i in eachindex(eta)
                twice[i] = 2 .* eta[i] .* t[i]
            end), :(loc = reduce(vcat, twice))))
        rk = lowered(d, lines, gap)
        @test entry(view(rk)) == 2
        @test moved(rk, 4) == per_entry
    end
end

# With cells of 1, 2, 1 and 0 entries, cell 3 is unit 3's and entry 3 of the joined cells
# unit 2's. A second name preserves cell 3. Check what the tracer can prove
# in a component against the unit whose draw changes the observed density.
@brm function third_of(v)
    out = v[3]
    return out
end
@brm function third_total(v)
    @plate for i in eachindex(v)
        s[i] = sum(v[i])
    end
    return s[3]
end
@brm function unit_cells(e, t)
    @plate for i in eachindex(e)
        s[i] = e[i] .* t[i]
    end
    return s
end
@brm function renamed_cells(e, t)
    @plate for i in eachindex(e)
        s[i] = e[i] .* t[i]
    end
    out = s
    return out
end
@brm function same_cells(v)
    return v
end
@stestset "an index into a plate's cells has one unit only where the read is known" begin
    d = (; region=1:4, x=[0.3, -0.2, 0.5, 0.1], y=[0.2, -0.4, 0.1, 0.6],
        t=[[1.0], [1.0, 2.0], [1.0], Float64[]], a=[0.4, 0.8, missing, -0.3])
    cells = :(@plate for i in eachindex(eta)
        pred[i] = eta[i] .* t[i]
    end)
    numbers = :(@plate for i in eachindex(eta)
        num[i] = eta[i] * (1 + sum(t[i]))
    end)
    gap = (:(mi(a) .~ Normal.(loc, 1.0)), :(y .~ Normal.(loc .+ a, sigma)))
    ordinary = (:(y .~ Normal.(loc, sigma)),)
    lowered(lines, law) = RKBRMI(Base.invokelatest(brm(Expr(:block,
            :(sigma ~ Exponential(1)), :(eta ~ 1 + x + (1 | region)), lines..., law...);
            mod=@__MODULE__), d); completions=:noncentered)
    view(rk) = brm_nlme_view(rk; subject_group=:region)
    entry(v) = only(v.subject[findall(startswith("a.") ∘ string, v.coordinates)])
    function attribution(rk)
        v = view(rk)
        point = [0.1 + 0.01k for k in eachindex(v.coordinates)]
        BRM._brm_nlme_attribution(rk, v, BRM._rk_pointwise_query(rk), point)
    end
    joined, alias = :(flat = reduce(vcat, pred)), :(q = pred)
    at3 = :(loc = level .+ x)
    # One unit for all rows, the measured rows of `a` included.
    for (unit, lines) in ((3, (cells, :(loc = pred[3] .+ x))),
            (2, (cells, joined, :(loc = flat[3] .+ x))),
            (2, (cells, joined, :(level ~ third_of(flat)), at3)),
            (3, (cells, :(level ~ third_total(pred)), at3)),
            (3, (:(level ~ unit_cells(eta, t)), :(loc = level[3] .+ x))),
            (3, (:(level ~ renamed_cells(eta, t)), :(loc = level[3] .+ x))),
            (3, (cells, alias, :(loc = q[3] .+ x))),
            (3, (cells, alias, :(p = q), :(loc = 2 .* p[3] .+ x))),
            (3, (numbers, :(q = num), :(loc = q[3] .+ x))),
            (3, (numbers, :(level ~ third_of(num)), at3)))
        rk = lowered(lines, gap)
        @test entry(view(rk)) == unit
        @test moved(rk, 4) == fill(unit, 4)
        @test attribution(rk) == ([:a_obs => fill(unit, 3), :y => fill(unit, 4)], Symbol[])
    end
    for (unit, lines) in ((3, (cells, :(loc = pred[3] .+ x))),
            (2, (cells, joined, :(loc = flat[3] .+ x))))
        @test attribution(lowered(lines, ordinary)) == ([:y => fill(unit, 4)], Symbol[])
    end
    # A plate that reads the cells by their second name has a row per cell. No draw moves
    # the row of the empty cell.
    totals = :(@plate for i in eachindex(eta)
        loc[i] = sum(q[i])
    end)
    rk = lowered((cells, alias, totals), gap)
    @test entry(view(rk)) == 3
    @test moved(rk, 4) == [1, 2, 3, 0]
    # A component reads cell 3 of what it is passed, which is not known to the plan: the
    # missing value is refused, `y` is measured.
    for (units, lines) in ((fill(3, 4), (cells, :(level ~ third_of(pred)), at3)),
            (fill(3, 4), (cells, alias, :(level ~ third_total(q)), at3)),
            (fill(3, 4), (cells, :(level ~ same_cells(pred)), :(loc = level[3] .+ x))))
        @test_throws r"the subjects of its entries are unknown.*of `pred` by another name" view(
            lowered(lines, gap))
        rk = lowered(lines, ordinary)
        @test moved(rk, 4) == units
        @test attribution(rk) == ([:y => units], [:y])
    end
end

# A component returns whole cells and hands them on, and arithmetic in the caller keeps
# them: `(2 .* level)[3]` is unit 3's cell, while entry 3 of all cells is unit 2's.
@brm function unit_numbers(e, t)
    @plate for i in eachindex(e)
        s[i] = e[i] * (1 + sum(t[i]))
    end
    return s
end
@brm function doubled_input(v)
    @plate for i in eachindex(v)
        s[i] = sum(v[i])
    end
    w = 2 .* v
    return (; picked = w[3], total = s[3])
end
@stestset "arithmetic on a component's plate cells leaves their unit open" begin
    d = (; region=1:4, x=[0.3, -0.2, 0.5, 0.1], y=[0.2, -0.4, 0.1, 0.6],
        t=[[1.0], [1.0, 2.0], [1.0], Float64[]], a=[0.4, 0.8, missing, -0.3])
    gap = (:(mi(a) .~ Normal.(loc, 1.0)), :(y .~ Normal.(loc .+ a, sigma)))
    ordinary = (:(y .~ Normal.(loc, sigma)),)
    lowered(lines, law) = RKBRMI(Base.invokelatest(brm(Expr(:block,
            :(sigma ~ Exponential(1)), :(eta ~ 1 + x + (1 | region)), lines..., law...);
            mod=@__MODULE__), d); completions=:noncentered)
    view(rk) = brm_nlme_view(rk; subject_group=:region)
    function attribution(rk)
        v = view(rk)
        point = [0.1 + 0.01k for k in eachindex(v.coordinates)]
        BRM._brm_nlme_attribution(rk, v, BRM._rk_pointwise_query(rk), point)
    end
    level, at3 = :(level ~ unit_cells(eta, t)), :(loc = q[3] .+ x)
    # Unit 3 moves every row: the missing value is refused, `y` is measured.
    on(name) = "arithmetic on `$name` may"
    for (reason, lines) in ((on("level"), (level, :(q = 2 .* level), at3)),
            (on("level"), (level, :(q = level .* x), at3)),
            (on("level"), (level, :(loc = (2 .* level)[3] .+ x))),
            (on("wrapped"), (level, :(wrapped ~ same_cells(level)), :(q = 2 .* wrapped), at3)),
            ("in the component call `level`, `\\*.\\(...\\)` reads cells", (:(@plate for i in eachindex(eta)
                pred[i] = eta[i] .* t[i]
            end), :(level ~ doubled_input(pred)), :(loc = level.picked .+ x))))
        @test_throws Regex("the subjects of its entries are unknown.*$reason") view(
            lowered(lines, gap))
        rk = lowered(lines, ordinary)
        @test moved(rk, 4) == fill(3, 4)
        @test attribution(rk) == ([:y => fill(3, 4)], [:y])
    end
    # Cells indexed first, and cells that are numbers, keep their unit.
    for lines in ((level, :(loc = 2 .* level[3] .+ x)),
            (:(level ~ unit_numbers(eta, t)), :(q = 2 .* level), at3))
        rk = lowered(lines, gap)
        v = view(rk)
        @test only(v.subject[findall(startswith("a.") ∘ string, v.coordinates)]) == 3
        @test moved(rk, 4) == fill(3, 4)
        @test attribution(rk) == ([:a_obs => fill(3, 3), :y => fill(3, 4)], Symbol[])
    end
end

# No model: the owners of `n` cells cost one vector of their entries, not one per cell.
@stestset "the owners of a plate's entries are laid out in one vector" begin
    laid(owners, sizes) = BRM._brm_nlme_entry_owners(BRM._BRMNLMECellOwners(:pred, owners, sizes))
    bytes(owners, sizes) = @allocated laid(owners, sizes)
    for (owners, sizes) in (([4, 2, 2, 7], [2, 0, 1, 1]), ([4, 2, 7], [0, 3, 0]),
            ([4, 2], [0, 0]), (Int[], Int[]))
        @test laid(owners, sizes) == Int[o for (o, n) in zip(owners, sizes) for _ in 1:n]
    end
    for owners in ([3, 1, 2], Int[])
        @test laid(owners, 1) === owners
    end
    for n in (512, 2048)
        owners, sizes = collect(1:n), repeat([2, 0, 1, 1], n ÷ 4)
        bytes(owners, sizes), bytes(owners, 1)
        @test bytes(owners, sizes) <= 2 * sizeof(owners) + 1024
        @test bytes(owners, 1) <= 1024
    end
end

# A function of a whole vector may give its rows in another order, and nothing about its
# result shows it. A component's returned value is traced in the component's own code.
backward(v) = reverse(v)
flip(x::Number) = x
flip(v::AbstractVector) = reverse(v)
double(x::Number) = 2x
shifted_by(x; by=0.0) = x .+ by
@brm function unit_rows(unit, k)
    mu ~ 1 + (1 | unit)
    return (; mu, back = mu[k])
end
@brm function nested_rows(who, k)
    kin ~ unit_rows(who, k)
    loc = kin.back
    return loc
end
@brm function scaled_rows(v, k)
    scale ~ Exponential(1)
    return scale .* v[k]
end
@brm function turned_input(v, j)
    scale ~ Exponential(1)
    return (; same = scale .* v, back = scale .* v[j])
end
@brm function passed_rows(v, k, j)
    pass = v[k]
    loc ~ scaled_rows(pass, j)
    return loc
end
@brm function passed_predictor(unit, j)
    mu ~ 1 + (1 | unit)
    kin ~ turned_input(mu, j)
    loc = kin.back
    return loc
end
@brm function shared_rows(device)
    dev ~ 1 + (1 | device)
    return dev
end
@stestset "functions and components between the unit draws and a law" begin
    d = (; region=1:4, device=[1, 1, 2, 2], k=[4, 3, 2, 1], j=[2, 1, 3, 4],
        x=[0.3, -0.2, 0.5, 0.1], y=[0.2, -0.4, 0.1, 0.6], a=[0.4, missing, -0.3, 0.8])
    eta = :(eta ~ 1 + x + (1 | region))
    law = (:(mi(a) .~ Normal.(loc, 1.0)), :(y .~ Normal.(loc .+ a, sigma)))
    lowered(lines...) = RKBRMI(Base.invokelatest(brm(
            Expr(:block, :(sigma ~ Exponential(1)), lines...); mod=@__MODULE__), d);
        completions=:noncentered)
    view(rk; options...) = brm_nlme_view(rk; subject_group=:region, options...)
    entry(v) = only(v.subject[findall(startswith("a.") ∘ string, v.coordinates)])
    cells = :(@plate for i in eachindex(back)
        loc[i] = 2 * back[i]
    end)
    for (units, lines) in ((1:4, (eta, :(loc = 2 .* eta))), (1:4, (eta, :(loc = double.(eta)))),
            (4:-1:1, (eta, :(loc = eta[k]))),
            (1:4, (:(kin ~ unit_rows(region, k)), :(loc = kin.mu))),
            (4:-1:1, (:(kin ~ unit_rows(region, k)), :(loc = kin.back))),
            (4:-1:1, (:(loc ~ nested_rows(region, k)),)),
            (4:-1:1, (eta, :(loc ~ scaled_rows(eta, k)))),
            (4:-1:1, (eta, :(loc ~ scaled_rows(2 .* eta, k)))),
            (1:4, (eta, :(loc ~ scaled_rows(eta[k], k)))),
            # A component's own value passed on to another one: `eta[k][j]`, `mu[j]`.
            ([3, 4, 2, 1], (eta, :(loc ~ passed_rows(eta, k, j)))),
            ([2, 1, 3, 4], (:(loc ~ passed_predictor(region, j)),)))
        rk = lowered(lines..., law...)
        @test entry(view(rk)) == units[2]
        @test moved(rk, 4) == units
    end
    for (reason, lines) in (("passed whole to `backward`", (eta, :(loc = backward(eta)))),
            ("passed whole to `flip`", (eta, :(back = flip(eta)), cells)),
            ("in its keyword `by`", (eta, :(loc = shifted_by(x; by=eta)))))
        @test_throws reason view(lowered(lines..., law...))
    end
    # Draws that all units share have no unit: the grouping column's rows decide.
    shared = lowered(eta, :(dev ~ shared_rows(device)), :(loc = eta[k] .+ dev), law...)
    @test entry(view(shared; shared_groups=(:device,))) == 3
    # An observation is not refused: its units are measured.
    rk = lowered(eta, :(loc = backward(eta)), :(y .~ Normal.(loc, sigma)))
    v = view(rk)
    point = [0.1 + 0.01k for k in eachindex(v.coordinates)]
    @test BRM._brm_nlme_attribution(rk, v, BRM._rk_pointwise_query(rk), point) ==
        ([:y => [4, 3, 2, 1]], [:y])
end

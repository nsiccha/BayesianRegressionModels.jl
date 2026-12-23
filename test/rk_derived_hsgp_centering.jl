# Model-valued HSGP scales belong to the program chart even though the
# native wrapper has no control for them.
using Test
using BayesianRegressionModels, ReactiveKernels, ReactiveKernelsPPL, Distributions
const BRM = BayesianRegressionModels
const PPL = ReactiveKernelsPPL

@brm function pooled_curve(record, amplitude)
    z ~ Normal(0, 1)
    a = amplitude * exp(z)
    f ~ 0 + hsgp(record.x; k=record.k, c=1.5, cov=:matern32)
    sd(f, hsgp(record.x)) = a
    length_scale(f, hsgp(record.x)) = 1.0
    return sum(f)
end

const pooled = @brm begin
    s ~ LogNormal(0, 1)
    for record in records
        curves[record.id] ~ pooled_curve(record, s)
    end
    y .~ Normal.(curves, 1.0)
end

@brm function scaled_curve(record, amplitude)
    z ~ Normal(0, 1)
    w ~ Normal(0, 1)
    a = amplitude * exp(z)
    rho = exp(w)
    f ~ 0 + hsgp(record.x; k=record.k, c=1.5)
    sd(f, hsgp(record.x)) = a
    length_scale(f, hsgp(record.x)) = rho
    return sum(f)
end

const scaled = @brm begin
    s ~ LogNormal(0, 1)
    for record in records
        curves[record.id] ~ scaled_curve(record, s)
    end
    y .~ Normal.(curves, 1.0)
end

# Compare with the original program at several points. The compiled frame
# is zero, so a chart fraction alpha contributes -alpha * sum(log_scales).
function check_maps(rk, points, expected; underflow=false)
    c = rk_centering_cells(rk)
    key = only(keys(c.cells))
    d = c.design[key]
    @test d.family === :hsgp
    @test isempty(c.skipped)
    @test c.cells[key].coupled && c.cells[key].target == c.cells[key].location == 0
    @test all(isnothing, d.rows) && length(d.rows) == length(d.effects)
    @test isempty(adaptive_centering_cells(rk).cells)
    @test isempty(BRM._rk_adaptive_hsgp_blocks(rk))
    @test PPL.coordinate_names(c.model.layout) == PPL.coordinate_names(rk.model.layout)
    off = rk_centering_cells(rk; hsgp=false)
    @test off.cells === nothing && isempty(off.design) && isempty(off.skipped)
    @test off.model === rk.model
    read_scale = BRM._rk_value_reader(rk, (d.spectral_scale,))
    prog = PPL._chart_program(c.model, c.plan, c.cells)
    query(want) = PPL._chart_query(prog, c.plan, want)
    endpoints = query(prog.wants.endpoints)
    to_model = query(prog.wants.to_model)
    from_model = query(prog.wants.from_model)
    density = query(prog.wants.log_density)
    plain = prepare_query(rk.model, rk_bound_plan(rk), :sampler)
    alpha = 0.35
    chart = NamedTuple{(key,)}((alpha,))
    logs = Vector{Float64}[]
    for x in points
        scales = expected(read_scale(x)[d.spectral_scale])
        ls = BRM.brm_centering_log_scale.(scales)
        @test length(scales) == length(d.effects)
        @test all(isfinite, ls)
        @test vec(Base.invokelatest(endpoints, x, chart)[key][:log_scale]) ≈ ls atol=1e-12
        u = Base.invokelatest(to_model, x, chart)
        @test u[d.effects] ≈ x[d.effects] .* exp.(-alpha .* ls) rtol=1e-12
        @test Base.invokelatest(from_model, u, chart) ≈ x atol=1e-12
        @test Base.invokelatest(density, x, chart) ≈
            Base.invokelatest(plain, u) - alpha * sum(ls) atol=1e-10
        push!(logs, ls)
    end
    underflow && @test any(==(-150.0), last(logs))
    d, logs
end

@testset "computed amplitude, two members sharing a population scale" begin
    records = [(; id=:a, k=3, x=[0.,1.,2.]), (; id=:b, k=3, x=[0.,1.,2.,3.])]
    rk = RKBRMI(pooled((; records, y=[1.,1.])))
    names = String.(PPL.coordinate_names(rk.model.layout))
    x = collect(range(-0.25, 0.35; length=length(names)))
    local_change, shared = copy(x), copy(x)
    local_change[only(findall(endswith(".z.1"), names))] += log(2)
    shared[only(findall(==("s"), names))] += log(3)
    d, ls = check_maps(rk, (x, local_change, shared), s -> reduce(vcat, s))
    @test d.effects == findall(contains(".beta_raw."), names) == collect(4:9)
    @test ls[2] - ls[1] ≈ [fill(log(2), 3); zeros(3)] atol=1e-12
    @test ls[3] - ls[1] ≈ fill(log(3), 6) atol=1e-12
end

@testset "computed amplitude and length in ragged members" begin
    records = [(; id=:a, k=3, x=collect(0.:5.)), (; id=:b, k=4, x=collect(0.:7.))]
    rk = RKBRMI(scaled((; records, y=[0.1,-0.2])))
    names = String.(PPL.coordinate_names(rk.model.layout))
    x = collect(range(-0.2, 0.2; length=length(names)))
    changed = copy(x)
    changed[only(findall(endswith(".w.2"), names))] = 6.
    d, ls = check_maps(rk, (x, changed), s -> reduce(vcat, s); underflow=true)
    @test names[d.effects] == [string(d.term, ".beta_raw.", i, ".", k)
        for (i, rec) in pairs(records) for k in 1:rec.k]
    @test ls[2][1:3] == ls[1][1:3]
end

@testset "computed length with a fixed amplitude" begin
    data = (; x=collect(0.:6.), y=zeros(7))
    rk = RKBRMI(@brm(data, begin
        w ~ Normal(0, 1)
        f ~ 0 + hsgp(x; k=4, cov=:matern32)
        length_scale(f, hsgp(x)) = exp(w)
        sd(f, hsgp(x)) = 0.8
        y .~ Normal.(f, 1)
    end))
    names = String.(PPL.coordinate_names(rk.model.layout))
    x = fill(0.1, length(names))
    changed = copy(x)
    changed[only(findall(==("w"), names))] += log(2)
    d, ls = check_maps(rk, (x, changed), identity)
    @test d.effects == findall(contains(".beta_raw."), names)
    changes = ls[2] - ls[1]
    @test !isapprox(changes[1], changes[2])
end

@testset "computed scales repeat over levels within each basis function" begin
    data = (; x=collect(0.:7.), g=repeat(["a","b"], 4), y=zeros(8))
    rk = RKBRMI(@brm(data, begin
        a ~ Normal(0, 1)
        w ~ Normal(0, 1)
        f ~ 0 + hsgp(x; k=3, by=g)
        sd(f, hsgp(x)) = exp(a)
        length_scale(f, hsgp(x)) = exp(w)
        y .~ Normal.(f, 1)
    end))
    names = String.(PPL.coordinate_names(rk.model.layout))
    x = fill(0.1, length(names))
    changed = copy(x)
    changed[only(findall(==("a"), names))] += log(2)
    d, ls = check_maps(rk, (x, changed), s -> repeat(s; inner=2))
    @test d.group === :g && length(d.effects) == 6
    @test names[d.effects] == [string(d.term, ".z.", g, ".", k) for k in 1:3 for g in 1:2]
    @test ls[2] - ls[1] ≈ fill(log(2), 6) atol=1e-12
end

@testset "computed grouped scales coexist with native rows" begin
    data = (; x=collect(0.:7.), g=repeat(["a","b"], 4), y=zeros(8))
    rk = RKBRMI(@brm(data, begin
        a ~ Normal(0, 1)
        f ~ 0 + hsgp(x; k=3, by=g)
        sd(f, hsgp(x)) = exp(a)
        u ~ 0 + (1 | g)
        y .~ Normal.(u + f, 1)
    end))
    native = adaptive_centering_cells(rk)
    c = rk_centering_cells(rk)
    @test isempty(c.skipped) && length(c.design) == 2
    d = only(d for d in values(c.design) if d.family === :hsgp)
    @test length(d.effects) == length(d.rows) == 6
    @test all(isnothing, d.rows)
    ordinary = only(d for d in values(c.design) if d.family === :ranef)
    @test ordinary.rows == eachindex(native.cells)
    @test ordinary.effects == [cell.effect for cell in native.cells]
    @test only(values(rk_centering_cells(rk; hsgp=false).design)) == ordinary
    @test isdisjoint(d.effects, ordinary.effects)
end

@testset "a scale that reads a charted effect is accounted for" begin
    data = (; x=collect(0.:7.), g=repeat(["a","b"], 4), y=zeros(8))
    rk = RKBRMI(@brm(data, begin
        u ~ 0 + (1 | g)
        a = exp(sum(u))
        f ~ 0 + hsgp(x; k=3)
        sd(f, hsgp(x)) = a
        y .~ Normal.(f, 1)
    end))
    native = adaptive_centering_cells(rk)
    names = String.(PPL.coordinate_names(rk.model.layout))
    c = rk_centering_cells(rk)
    @test only(values(c.design)).effects == [r.effect for r in native.cells]
    @test [s.effect for s in c.skipped] == findall(contains(".beta_raw."), names)
    @test length(c.skipped) == 3
    for s in c.skipped
        @test s.cell === s.block === nothing
        @test s.family === :hsgp && s.name == names[s.effect]
        @test occursin("charted effect", s.reason)
    end
end

@testset "a computed member scale reads an outer chart through a formal argument" begin
    records = [(; id=:a, k=3, x=collect(0.:4.)), (; id=:b, k=4, x=collect(0.:6.))]
    data = (; records, g=["a","b"], y=zeros(2))
    rk = RKBRMI(@brm(data, begin
        u ~ 0 + (1 | g)
        amplitude = exp(sum(u)^2)
        for record in records
            curves[record.id] ~ pooled_curve(record, amplitude)
        end
        y .~ Normal.(curves, 1)
    end))
    # The derivative at zero vanishes. The dependency still exists.
    c = rk_centering_cells(rk)
    @test only(values(c.design)).family === :ranef
    @test length(c.skipped) == 7
    @test all(s -> s.cell === nothing && occursin("charted effect", s.reason), c.skipped)
end

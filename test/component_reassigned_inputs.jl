# test/component_reassigned_inputs.jl — a component that assigns to its own
# argument (`v = log.(v)`), as Julia allows.
#
# The submodel takes such an argument under another name, so each component
# below is compared with the same one written with a new name for the result:
# equal coordinates, densities and gradients on the fit and on new data. Before,
# RKBRMI stopped with a StackOverflowError for a data column, and with "is both
# an argument and a local" for a number, a model value or a record member;
# SBBRMI built a program that read the argument in place of the result, and so
# had another density.
#
# A fit inside a component reads a column the component computes at its training
# value on new data, which is checked against the same term in the model itself.
# Toy data only.
# RUN: julia --project=test test/component_reassigned_inputs.jl
include(joinpath(@__DIR__, "rk_consumer_support.jl"))
using Serialization, Statistics
const EXT = Base.get_extension(BRM, :BayesianRegressionModelsReactiveKernelsExt)

@brm function shifted_a(v); w = v .+ 1; v = log.(v); b ~ Normal(0, 1); return b .* v .+ w; end
@brm function shifted_b(v); w = v .+ 1; u = log.(v); b ~ Normal(0, 1); return b .* u .+ w; end
@brm function fitted_a(v); v = log.(v); mu ~ 1 + zscale(v); return mu; end
@brm function fitted_b(v); u = log.(v); mu ~ 1 + zscale(u); return mu; end
@brm function centred_a(v); c = constant(mean(v)); v = v .- c; b ~ Normal(0, 1); return b .* v; end
@brm function centred_b(v); c = constant(mean(v)); u = v .- c; b ~ Normal(0, 1); return b .* u; end
@brm function number_a(g); g = 2 * g; s ~ Exponential(g); return s; end
@brm function number_b(g); h = 2 * g; s ~ Exponential(h); return s; end
@brm function value_a(p); p = exp(p); b ~ Normal(p, 1); return b; end
@brm function value_b(p); q = exp(p); b ~ Normal(q, 1); return b; end
@brm function nested_a(v); v = log.(v); m ~ shifted_a(v .+ 3); return m .+ v; end
@brm function nested_b(v); u = log.(v); m ~ shifted_b(u .+ 3); return m .+ u; end
@brm function returned_a(v); v = log.(v); return v; end
@brm function returned_b(v); u = log.(v); return u; end
@brm function member_a(r, v, g); v = log.(v); g = 2 * g; b ~ Normal(g, r.scale); return b + sum(v); end
@brm function member_b(r, v, g); u = log.(v); h = 2 * g; b ~ Normal(h, r.scale); return b + sum(u); end
@brm function smooth(v); u = log.(v); f ~ 0 + hsgp(u; k=5, c=1.5); return f; end

for side in (:a, :b)
    f(name) = Symbol(name, "_", side)
    for name in (:shifted, :fitted, :centred, :nested)
        @eval $(Symbol(name, "_model_", side))(data) = @brm data begin
            m ~ $(f(name))(x)
            y .~ Normal.(m, 1)
        end
    end
    @eval begin
        returned_model_a_b(::Val{$(QuoteNode(side))}, data) = @brm data begin
            b ~ Normal(0, 1)
            m ~ $(f(:returned))(x)
            y .~ Normal.(b .* m, 1)
        end
        $(Symbol(:scalars_model_, side))(data) = @brm data begin
            s ~ $(f(:number))(guess)
            t ~ Normal(0, 1)
            m ~ $(f(:value))(t)
            y .~ Normal.(m .+ x, s)
        end
        $(Symbol(:members_model_, side))(data) = @brm data begin
            for entry in records
                blocks[entry.id] ~ $(f(:member))(entry, x, guess)
            end
            z .~ Normal.(blocks, 1)
        end
        $(Symbol(:together_model_, side))(data) = @brm data begin
            m ~ $(f(:nested))(x)
            c ~ $(f(:centred))(x)
            s ~ $(f(:number))(guess)
            t ~ Normal(0, 1)
            p ~ $(f(:value))(t)
            y .~ Normal.(m .+ c .+ p, s)
        end
    end
end
returned_model_a(data) = returned_model_a_b(Val(:a), data)
returned_model_b(data) = returned_model_a_b(Val(:b), data)

const RECORDS = [(id=:a, scale=0.5), (id=:b, scale=0.9)]
const TRAIN = (; x=[1.0, 2.0, 3.0, 1.5], y=[0.2, 0.5, 0.1, 0.4], z=[0.3, -0.4],
    guess=0.7, records=RECORDS)
const FUTURE = (; x=[2.5, 1.2, 2.9], y=[0.1, 0.9, 0.3], z=[0.1, 0.8],
    guess=0.7, records=RECORDS)

problem_of(rk) = rk_logdensity_problem(rk; ad_backend=AutoEnzyme(; mode=Enzyme.Reverse))
points(n) = (zeros(n), fill(0.3, n), [0.2i - 0.5 for i in 1:n])
function same_density(left, right)
    names = coordinate_names(left.model.layout)
    @test names == coordinate_names(right.model.layout)
    p, q = problem_of(left), problem_of(right)
    for u in points(length(names))
        (v, g), (w, h) = LogDensityProblems.logdensity_and_gradient.((p, q), Ref(u))
        @test isfinite(v)
        @test v ≈ w rtol=1e-12
        @test g ≈ h rtol=1e-12
    end
end

@stestset "RKBRMI builds a component that assigns to its argument ($name)" for (name, a, b) in (
        ("data column", shifted_model_a, shifted_model_b),
        ("fit of the assigned column", fitted_model_a, fitted_model_b),
        ("constant read above the assignment", centred_model_a, centred_model_b),
        ("component in a component", nested_model_a, nested_model_b),
        ("returned as it is", returned_model_a, returned_model_b),
        ("number and model value", scalars_model_a, scalars_model_b),
        ("record members", members_model_a, members_model_b))
    left, right = check_rk_source_roundtrip(RKBRMI(a(TRAIN))), RKBRMI(b(TRAIN))
    same_density(left, right)
    later = reprocess(left, FUTURE)
    same_density(later, reprocess(right, FUTURE))
    # A data-free replay of the saved fit is the replay of the fit itself.
    io = IOBuffer(); serialize(io, brm_fitted_state(left)); seekstart(io)
    same_density(RKBRMI(a(FUTURE), deserialize(io)), later)
end

@stestset "the assigned argument against an independent density" begin
    oracle(data) = u -> logpdf(Normal(0, 1), only(u)) +
        sum(logpdf.(Normal.(only(u) .* log.(data.x) .+ data.x .+ 1, 1), data.y))
    rk = RKBRMI(shifted_model_a(TRAIN))
    for (backend, data) in ((rk, TRAIN), (reprocess(rk, FUTURE), FUTURE)), u in points(1)
        check_consumer_point(problem_of(backend), u, oracle(data))
    end
end

@stestset "SBBRMI reads the assigned value ($name)" for (name, a, b) in (
        ("together", together_model_a, together_model_b),
        ("record members", members_model_a, members_model_b))
    left = consumer_stan(a(TRAIN), "component-reassigned-$(first(name))-a")
    right = consumer_stan(b(TRAIN), "component-reassigned-$(first(name))-b")
    @test BridgeStan.param_unc_names(left.model) == BridgeStan.param_unc_names(right.model)
    problem = problem_of(RKBRMI(a(TRAIN)))
    n = BridgeStan.param_unc_num(left.model)
    for value in (0.0, 0.3, -0.6)
        # Equal coordinates, so the backends' orders do not matter.
        u = fill(value, n)
        density = BridgeStan.log_density(left.model, u; propto=false)
        @test density ≈ BridgeStan.log_density(right.model, u; propto=false) rtol=1e-12
        @test density ≈ LogDensityProblems.logdensity(problem, u) rtol=1e-10
    end
end

# The prior medians follow from the caller's values through the assignments:
# the component's `g = 2 * guess` and `p = exp(t)`.
@stestset "start values read the assigned value" begin
    median_s = median(Exponential(2 * TRAIN.guess))
    rk = RKBRMI(scalars_model_a(TRAIN))
    u = brm_start(rk, (; t=0.4); base=:prior_median)
    at(name) = u[only(findall(==(name), string.(coordinate_names(rk.model.layout))))]
    @test at("t") ≈ 0.4
    @test at("m.b") ≈ exp(0.4)
    @test at("s.s") ≈ log(median_s)
    @test u ≈ brm_start(RKBRMI(scalars_model_b(TRAIN)), (; t=0.4); base=:prior_median)

    sb = SBBRMI(scalars_model_a(TRAIN); mod=@__MODULE__, total_groups=())
    stan = consumer_stan(scalars_model_a(TRAIN), "component-reassigned-start")
    v = brm_start(sb, stan.model, (; t=0.4); base=:prior_median)
    names = BridgeStan.param_unc_names(stan.model)
    @test v[names .== "t"] ≈ [0.4]
    @test v[names .== "m_b"] ≈ [exp(0.4)]
    @test v[names .== "s_s"] ≈ [log(median_s)]
end

@stestset "SBBRMI computes the assigned value from new data" begin
    built(model) = SBBRMI(model; mod=@__MODULE__, total_groups=())
    sb = built(shifted_model_a(TRAIN))
    for (data, backend) in ((TRAIN, sb), (FUTURE, reprocess(sb, FUTURE)))
        @test stan_data(backend)[:m_component_v] ≈ log.(data.x)
        @test stan_data(backend)[:m_component_w] ≈ data.x .+ 1
    end
    for (a, b) in ((nested_model_a, nested_model_b), (members_model_a, members_model_b))
        values_of(model) = sort!(string.(values(stan_data(reprocess(built(model(TRAIN)), FUTURE)))))
        @test values_of(a) == values_of(b)
    end
end

@stestset "a component's fit of a column it computes keeps the training values" begin
    scaled(data) = @brm data begin
        u = log.(x)
        mu ~ 1 + zscale(u)
        y .~ Normal.(mu, 1)
    end
    waved(data) = @brm data begin
        u = log.(x)
        f ~ 0 + hsgp(u; k=5, c=1.5)
        y .~ Normal.(f, 1)
    end
    called(data) = @brm data begin
        m ~ smooth(x)
        y .~ Normal.(m, 1)
    end
    density(rk, u) = Base.invokelatest(
        prepare_query(rk.model, EXT._rk_translated(rk), :sampler), u)
    for (component, model) in ((fitted_model_b, scaled), (called, waved))
        inner, outer = RKBRMI(component(TRAIN)), RKBRMI(model(TRAIN))
        for data in (TRAIN, FUTURE)
            c, m = data === TRAIN ? (inner, outer) : reprocess.((inner, outer), Ref(data))
            for u in points(length(coordinate_names(m.model.layout)))
                @test only(density(c, u)) ≈ only(density(m, u)) rtol=1e-12
            end
        end
    end
end

# The constant names the assigned column, a model value, although the data hold
# a field of that name. Before, it silently read the field.
@brm function late_constant(v)
    v = log.(v)
    c = constant(mean(v))
    b ~ Normal(0, 1)
    return b .* (v .- c)
end
@stestset "a constant does not read past an assignment to its input" begin
    late(data) = @brm data begin
        x = log.(x)
        c = constant(mean(x))
        b ~ Normal(0, 1)
        y .~ Normal.(b .* (x .- c), 1)
    end
    inside(data) = @brm data begin
        m ~ late_constant(x)
        y .~ Normal.(m, 1)
    end
    @test_throws "`c = constant(...)` reads `x`, which the model assigns above" late(TRAIN)
    for backend in (RKBRMI, brmi -> SBBRMI(brmi; mod=@__MODULE__))
        @test_throws "`c = constant(...)` reads `v`, which the model assigns above" backend(inside(TRAIN))
    end
    # Above the assignment, and below an observation, the name is the data's.
    early = @brm TRAIN begin
        c = constant(mean(x))
        x = log.(x)
        b ~ Normal(0, 1)
        y .~ Normal.(b .* (x .- c), 1)
        d = constant(mean(y))
        z .~ Normal.(d, 1)
    end
    u = [0.4]
    value = LogDensityProblems.logdensity(problem_of(RKBRMI(early)), u)
    @test value ≈ logpdf(Normal(0, 1), 0.4) +
        sum(logpdf.(Normal.(0.4 .* (log.(TRAIN.x) .- mean(TRAIN.x)), 1), TRAIN.y)) +
        sum(logpdf.(Normal(mean(TRAIN.y), 1), TRAIN.z)) rtol=1e-12
end

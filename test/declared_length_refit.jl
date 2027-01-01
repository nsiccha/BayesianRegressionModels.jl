# test/declared_length_refit.jl — a declared vector or matrix follows its length
# on a refit replay.
#
# `reprocess(sb, new; freeze_constants=false)` computes a length read from the
# data (`loc[1:n_groups]`) again, so it gives the program and data a build on the
# new data gives. A frozen replay keeps the fitted length. The length is at model
# scope or in a component, whose argument can be an expression or come from an
# enclosing component's input.
#
# Run: julia --startup-file=no --project=test test/declared_length_refit.jl

include(joinpath(@__DIR__, "rk_consumer_support.jl"))
using LinearAlgebra: Diagonal

module RefitLengths
using BayesianRegressionModels
using BayesianRegressionModels: Normal, Exponential

@brm function effects(n)
    loc[1:n] .~ Normal.(0.0, 1.0)
    return loc
end
@brm function doubled(n)
    inner ~ effects(n)
    twice = 2.0 .* inner
    return twice
end
@brm function by_code(code)
    loc[1:maximum(code)] .~ Normal.(0.0, 1.0)
    return loc
end

# Each model reads entry `g` of a value with one entry per group.
model(declaration, read) = brm(Expr(:block, declaration.args...,
    :(sigma ~ Exponential(1.0)), :(y .~ Normal.($read, sigma))); mod=@__MODULE__)
const MODELS = (;
    vector=model(:(begin loc[1:n_groups] .~ Normal.(0.0, 1.0) end), :(loc[g])),
    expression=model(:(begin loc[1:(n_groups + 1)] .~ Normal.(0.0, 1.0) end), :(loc[g])),
    column=model(:(begin loc[1:maximum(g)] .~ Normal.(0.0, 1.0) end), :(loc[g])),
    matrix=model(:(begin W[1:n_groups, 1:2] .~ Normal.(0.0, 1.0) end), :(W[g, 1])),
    component=model(:(begin z ~ effects(n_groups) end), :(z[g])),
    component_expression=model(:(begin z ~ effects(n_groups + 1) end), :(z[g])),
    component_column=model(:(begin z ~ by_code(g) end), :(z[g])),
    nested=model(:(begin z ~ doubled(n_groups) end), :(z[g])),
    nested_expression=model(:(begin z ~ doubled(n_groups + 1) end), :(z[g])))
end

const FIT = (; n_groups=3, g=[1, 2, 3, 1], y=[0.1, 0.2, 0.3, 0.4])
const NEW = (; n_groups=4, g=[1, 2, 3, 4, 4], y=[0.1, 0.2, 0.3, 0.4, 0.5])
sb_build(model, data) = SBBRMI(model(data); mod=RefitLengths, total_groups=())

@stestset "a refit replay sizes a declaration by the new data" begin
    @testset "$name" for (name, model) in pairs(RefitLengths.MODELS)
        fitted, rebuilt = sb_build(model, FIT), sb_build(model, NEW)
        # Positive control: the two data sets need different lengths.
        @test Dict(fitted.data) != Dict(rebuilt.data)
        refit = reprocess(fitted, NEW; freeze_constants=false)
        @test Dict(refit.data) == Dict(rebuilt.data)
        @test stan_code(refit) == stan_code(rebuilt)
        # A refit replays again.
        @test Dict(reprocess(refit, FIT; freeze_constants=false).data) == Dict(fitted.data)
        # RKBRMI gives the same sizes.
        rk = reprocess(RKBRMI(model(FIT)), NEW; freeze_constants=false)
        @test length(coordinate_names(rk.model.layout)) ==
            length(coordinate_names(RKBRMI(model(NEW)).model.layout))
    end
end

@stestset "a declared length without new data keeps its fitted value" begin
    rows = (; g=[3, 2], y=[0.5, 0.6])
    for name in (:vector, :component, :component_expression, :nested_expression)
        fitted = sb_build(RefitLengths.MODELS[name], FIT)
        lengths(sb) = Dict(k => v for (k, v) in sb.data if endswith(string(k), "loc_n"))
        @test !isempty(lengths(fitted))
        # Frozen, even when the data name another length.
        @test lengths(reprocess(fitted, (; n_groups=4, rows...))) == lengths(fitted)
        # A refit whose data omit the field.
        @test lengths(reprocess(fitted, rows; freeze_constants=false)) == lengths(fitted)
    end
    fractional = sb_build(RefitLengths.MODELS.vector, FIT)
    @test_throws "nonnegative integer" reprocess(fractional, merge(NEW, (; n_groups=2.5));
        freeze_constants=false)
end

# A number that Julia computes from the data for the law is data of the program.
@stestset "a refit replay computes the numbers of a law again" begin
    for (n, law) in (("3", :(Normal.(2 * mu0, 1.0))), ("3", :(Normal.(settings.mu, 1.0))), ("3, 1:1", :(Normal.(2 * mu0, 1.0))))
        z = Meta.parse("z[1:$n]")
        model = brm(quote
            $z .~ $law
            y .~ Normal.(sum(z), 1.0)
        end; mod=@__MODULE__)
        data(mu) = (; y=[0.1, 0.2], mu0=mu / 2, settings=(; mu, name=:q))
        point = [0.1, -0.2, 0.3]
        expected(mu) = sum(logpdf.(Normal(mu, 1.0), point)) + sum(logpdf.(Normal(0.2, 1.0), [0.1, 0.2]))
        fit = SBBRMI(model(data(0.4)); mod=@__MODULE__, total_groups=())
        density(sb) = BridgeStan.log_density(build_stan(sb, "declared_length_refit_law").model, point; propto=false)
        @test isapprox(density(reprocess(fit, data(5.0); freeze_constants=false)), expected(5.0))
        @test isapprox(density(reprocess(fit, data(5.0))), expected(0.4))
        # RKBRMI binds no record.
        occursin("settings", string(law)) && continue
        rk = reprocess(RKBRMI(model(data(0.4))), data(5.0); freeze_constants=false)
        problem = rk_logdensity_problem(rk; ad_backend=nothing)
        @test isapprox(LogDensityProblems.logdensity(problem, point), expected(5.0))
    end
end

# A whole number stays one, which a law written for Stan can ask for. New data may bring
# another kind of number.
StanBlocks.@deffun begin
    @lpxf whole_mean_lpdf(y::vector[n], k::int, s::real)::real = normal_lpdf(y, k, s)
    whole_mean_rng(vector[n], k::int, s::real)::vector[n] = begin
        out::vector[n]
        for i in 1:n
            out[i] = normal_rng(k, s)
        end
        out
    end
end
@stestset "a whole number of a law, and one that new data makes a fraction" begin
    point = [0.1, -0.2, 0.3]
    density(sb) = BridgeStan.log_density(build_stan(sb, "declared_length_refit_whole").model, point; propto=false)
    expected(mu) = sum(logpdf.(Normal(mu, 1.0), point)) + sum(logpdf.(Normal(0.0, 1.0), point .- 0.1))
    for (law, new) in ((:(whole_mean.(2 * mu0, 1.0)), 5), (:(Normal.(2 * mu0, 1.0)), 5), (:(Normal.(2 * mu0, 1.0)), 0.5))
        model = brm(quote
            z[1:3] .~ $law
            y .~ Normal.(z, 1.0)
        end; mod=@__MODULE__)
        data(mu0) = (; y=fill(0.1, 3), mu0)
        fit = SBBRMI(model(data(2)); mod=@__MODULE__, total_groups=())
        @test isapprox(density(fit), expected(4))
        @test isapprox(density(reprocess(fit, data(new); freeze_constants=false)), expected(2new))
    end
end

@stestset "a number of a law that Stan's whole numbers cannot hold, and names" begin
    build(body, data) = SBBRMI(brm(body; mod=@__MODULE__)(data); mod=@__MODULE__, total_groups=())
    law(x) = :(z[1:3] .~ Normal.($x, 1.0))
    likelihood(x) = :(y .~ Normal.($x, 1.0))
    sb = build(Expr(:block, law(:(n^4)), likelihood(:z)), (; y=fill(0.1, 3), n=300))
    @test only(v for (k, v) in sb.data if startswith(string(k), "z_number")) === 8.1e9
    # The name that BRM gives the number is a parameter of this model.
    err = try
        build(Expr(:block, :(z_number1 ~ Normal(0, 1)), law(:(2 * mu0)), likelihood(:(z .+ z_number1))), (; y=fill(0.1, 3), mu0=1.0))
    catch caught
        caught
    end
    @test occursin("Rename `z_number1`", sprint(showerror, err))
    # So is every name under which BRM stores a length or an argument.
    for (key, declared, value) in ((:z_n, :(z[1:n_groups] .~ Normal.(0, 1)), :z), (:z_n, :(z[1:3] .~ Normal.(0, 1)), :z),
            (:z_arg1, :(z[1:3] .~ Normal.(2 .* v0, 1)), :z), (:W_n, :(W[1:n_groups, 1:2] .~ Normal.(0, 1)), :(W[:, 1])),
            (:W_m, :(W[1:n_groups, 1:2] .~ Normal.(0, 1)), :(W[:, 1])),
            (:z_mu, :(z ~ MvNormal(2 .* v0, Diagonal(v0))), :z), (:z_scale, :(z ~ MvNormal(v0, Diagonal(v0))), :z),
            (:z_alpha, :(z ~ Dirichlet(3, 1.0)), :z), (:sd_v0, :(z ~ 1 + me(v0, 0.2)), :z)),
            given in ([:($key ~ Exponential(1))], [:(tau ~ Normal(0, 1)), :($key = exp(tau))])
        err = try
            build(Expr(:block, given..., declared, likelihood(:($value .+ $key))),
                (; y=fill(0.1, 3), n_groups=3, v0=[1.0, 2.0, 3.0]))
        catch caught
            caught
        end
        @test (key, occursin("Rename `$key`", sprint(showerror, err))) == (key, true)
    end
    # A name that has the stored number itself is the model's to give. New data can make it another.
    density(sb) = BridgeStan.log_density(build_stan(sb, "declared_length_refit_names").model, [0.1, -0.2, 0.3]; propto=false)
    for (given, declared, value) in ((:(z_n = 3), :(z[1:3] .~ Normal.(0, 1)), :(z .+ z_n)),
            (:(z_n = 3), :(z ~ MvNormal(v0, 1)), :(z .+ z_n)),
            (:(z_n = n_groups), :(z[1:n_groups] .~ Normal.(0, 1)), :(z .+ z_n)))
        named = build(Expr(:block, given, declared, likelihood(value)), (; y=fill(0.1, 3), n_groups=3, v0=[1.0, 2.0, 3.0]))
        other = build(Expr(:block, Expr(:(=), :three, last(given.args)), declared, likelihood(:(z .+ three))),
            (; y=fill(0.1, 3), n_groups=3, v0=[1.0, 2.0, 3.0]))
        @test (given, density(named) ≈ density(other)) == (given, true)
    end
    # The rows of new data can give another number than the one that is stored.
    for (key, statements) in ((:z_n, [:(z_n = length(y)), :(z[1:3] .~ Normal.(0, 1)), likelihood(:(z .+ z_n))]),
            (:z_n, [:(z_n = settings.n), :(z[1:3] .~ Normal.(0, 1)), likelihood(:(z .+ z_n))]),
            (:n_g, [:(n_g = maximum(g)), :(z ~ 1 + (1 | g)), likelihood(:(z .+ n_g))]))
        err = try
            build(Expr(:block, statements...), (; y=fill(0.1, 3), g=[1, 2, 3], settings=(; n=3)))
        catch caught
            caught
        end
        @test (key, occursin("Rename `$key`", sprint(showerror, err))) == (key, true)
    end
    fixed = build(Expr(:block, :(z_n = 3), :(z ~ MvNormal(v0, 1)), :(y .~ Normal.(sum(z) + z_n, 1.0))), (; y=fill(0.1, 3), v0=[1.0, 2.0, 3.0]))
    err = try
        reprocess(fixed, (; y=fill(0.1, 3), v0=[1.0, 2.0, 3.0, 4.0]); freeze_constants=false)
    catch caught
        caught
    end
    @test occursin("Rename `z_n` and build the model again", sprint(showerror, err))
    # One number for all entries, and new data with a number for each.
    fit = build(Expr(:block, law(:(2 .* mu0)), likelihood(:z)), (; y=fill(0.1, 3), mu0=1.0))
    err = try
        reprocess(fit, (; y=fill(0.1, 3), mu0=[1.0, 2.0, 3.0]); freeze_constants=false)
    catch caught
        caught
    end
    @test occursin("Build the model on the new data", sprint(showerror, err))
    # A number and a list that change places keep their own argument.
    fit = build(Expr(:block, :(z[1:3] .~ Normal.(2 .* mu0, 2 .* s0)), likelihood(:z)), (; y=fill(0.1, 3), mu0=1.0, s0=[1.0, 2.0, 3.0]))
    err = try
        reprocess(fit, (; y=fill(0.1, 3), mu0=[1.0, 2.0, 3.0], s0=1.0); freeze_constants=false)
    catch caught
        caught
    end
    @test occursin("Build the model on the new data", sprint(showerror, err))
end

@brm function named_length(n)
    z_n = n
    z[1:n] .~ Normal.(0, 1)
    shifted = z .+ z_n
    return shifted
end
@stestset "a name for the declared length itself" begin
    point = [0.1, -0.2, 0.3]
    data(n) = (; y=fill(0.1, n), n_groups=n)
    density(sb, n) = BridgeStan.log_density(build_stan(sb, "declared_length_refit_named").model, point[1:n]; propto=false)
    expected(n) = sum(logpdf.(Normal(), point[1:n])) + sum(logpdf.(Normal.(point[1:n] .+ n, 1.0), 0.1))
    for body in (:(begin
            z_n = n_groups
            z[1:n_groups] .~ Normal.(0, 1)
            y .~ Normal.(z .+ z_n, 1.0)
        end), :(begin
            z ~ named_length(n_groups)
            y .~ Normal.(z, 1.0)
        end))
        fit = SBBRMI(brm(body; mod=@__MODULE__)(data(3)); mod=@__MODULE__, total_groups=())
        @test isapprox(density(fit, 3), expected(3))
        @test isapprox(density(reprocess(fit, data(2); freeze_constants=false), 2), expected(2))
    end
end

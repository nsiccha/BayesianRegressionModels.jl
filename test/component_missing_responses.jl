# An unread mi(v) completion contributes only its observed likelihood.
# Check the same response at model scope, in one call and in a record loop.
module ComponentMissingResponsesTest
include(joinpath(@__DIR__, "rk_consumer_support.jl"))

const direct = @brm begin
    a ~ Normal(0, 1)
    mi(v) .~ Normal.(a, 1)
end
@brm function reading(v)
    a ~ Normal(0, 1)
    mi(v) .~ Normal.(a, 1)
    return a
end
const single = @brm begin
    path ~ reading(v)
end
const shared = @brm begin
    path ~ reading(readings)
    y .~ Normal.(readings, 1)
end
@brm function member(entry)
    a ~ Normal(0, 1)
    mi(entry.v) .~ Normal.(a, 1)
    return a
end
@brm function guarded_member(entry)
    a ~ Normal(0, 1)
    if entry.on
        mi(entry.v) .~ Normal.(a, 1)
    end
    return a
end
const collection = @brm begin
    for e in records
        paths[e.id] ~ member(e)
    end
end
const guarded = @brm begin
    for e in records
        paths[e.id] ~ guarded_member(e)
    end
end

# Independent locations in key order. The three vectors have zero, one
# and two missing entries, with different lengths and observed positions.
const complete = [1.1, -0.8]
const partial = [0.3, missing, 0.7]
const records = [(; id=:c, on=true, v=[missing, -0.4, 0.2, missing, 1.4]),
                 (; id=:a, on=true, v=complete),
                 (; id=:b, on=true, v=partial)]

function check_response(model, label, columns; other=nothing)
    rk, problem = consumer_problem(model)
    stan = consumer_stan(model, label).model
    n = length(columns)
    @test rk.model.layout.total == BridgeStan.param_unc_num(stan) == n
    references = [rk_logdensity_problem(RKBRMI(direct((; v)));
        ad_backend=AutoEnzyme(; mode=Enzyme.Reverse)) for v in columns]
    likelihood = prepare_query(rk.model, rk_bound_plan(rk), :likelihood)
    observed(u) = sum(sum(logpdf.(Normal(a, 1), skipmissing(v)))
        for (a, v) in zip(u, columns))
    density(u) = sum(logpdf.(Normal(), u)) + observed(u)
    for u in (zeros(n), [0.4, -0.7, 0.2][1:n], [-0.3, 1.1, -0.6][1:n])
        # A local observation mistaken for a prior factor gives the same
        # total density but the wrong likelihood.
        @test Base.invokelatest(likelihood, u) ≈ observed(u) atol=1e-10
        value, gradient = check_consumer_point(problem, u, density)
        parts = [LogDensityProblems.logdensity_and_gradient(p, [a])
            for (p, a) in zip(references, u)]
        @test value ≈ sum(first, parts) atol=1e-10
        @test gradient ≈ [only(g) for (_, g) in parts] atol=1e-10
        sv, sg = BridgeStan.log_density_gradient(stan, u; propto=false)
        @test value ≈ sv atol=1e-9
        @test gradient ≈ sg atol=1e-9
        if other !== nothing
            ov, og = LogDensityProblems.logdensity_and_gradient(other, u)
            @test value ≈ ov atol=1e-10
            @test gradient ≈ og atol=1e-10
        end
    end
end

@stestset "A component observes the present entries of its argument" begin
    for v in (partial, complete)
        check_response(single((; v)), "single-mi", [v])
    end
    # The component owns its completion. Another use of the raw column in
    # the caller still needs ordinary data, even under a different name.
    @test_throws "never silently drops rows" RKBRMI(shared((; readings=partial, y=zeros(3))))
end

@stestset "Record members observe their own rows, with or without a guard" begin
    for members in (records, [(; id=:a, on=true, v=complete)])
        data = (; records=members)
        _, other = consumer_problem(guarded(data))
        columns = [r.v for r in sort(members; by=r -> r.id)]
        check_response(collection(data), "members-mi", columns; other)
    end
end
end

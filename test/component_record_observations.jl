# A record member that observes its own field with a statement of its body,
# `entry.y .~ Normal.(a, entry.s)`, with and without a declaration guard around
# it. The field is a column only once a record is bound, so the definition must
# not read it as a declared vector parameter (snag `unguarded-record-f6aff42c`).
module ComponentRecordObservationsTest
include(joinpath(@__DIR__, "rk_consumer_support.jl"))

# The component observing with `statement`, bare or inside `if entry.on`.
component(statement; guarded=false) = brm(Expr(:function, :(reading(entry)), Expr(:block,
    :(a ~ Normal(0, 1)),
    guarded ? Expr(:if, :(entry.on), Expr(:block, statement)) : statement,
    :(return a))); mod=@__MODULE__)
const bare_normal = component(:(entry.y .~ Normal.(a, entry.s)))
const guarded_normal = component(:(entry.y .~ Normal.(a, entry.s)); guarded=true)
const delay_law = :(entry.y .~ weighted.(double_interval_censored.(Gamma(exp(a) + 1, 1.0),
    Uniform.(0, entry.pwindow), 0, entry.obs_time, entry.swindow), fweights(entry.n)))
const bare_scalar = component(:(entry.y ~ Normal(a, entry.s)))
const bare_delay = component(delay_law)

collection(name) = brm(Expr(:block, Expr(:for, :(entry = records),
    Expr(:block, :(members[entry.id] ~ $name(entry))))); mod=@__MODULE__)

# Supplied out of key order, with a different number of readings each.
const normal_records = [(; id=:b, on=true, y=[0.9, 0.1], s=1.1),
                        (; id=:a, on=true, y=[0.3, 1.2, 0.7], s=0.8)]
const scalar_records = [(; id=:b, on=true, y=0.9, s=1.1), (; id=:a, on=true, y=0.3, s=0.8)]
const delay_records = [
    (; id=:b, on=true, y=[1.0, 4.0], pwindow=[1.0, 1.0], obs_time=[9.0, 12.0],
        swindow=[1.0, 1.0], n=[3, 1]),
    (; id=:a, on=true, y=[0.0, 2.0, 3.0], pwindow=[1.0, 2.0, 1.0], obs_time=[8.0, 10.0, 7.0],
        swindow=[1.0, 1.0, 2.0], n=[1, 2, 1])]

# Members are fitted in key order: a, then b.
normal_member(r, a) = sum(logpdf.(Normal.(a, r.s), r.y))
delay_member(r, a) = sum(r.n .* logpdf.(double_interval_censored.(Gamma(exp(a) + 1, 1.0),
    Uniform.(0, r.pwindow), 0, r.obs_time, r.swindow), r.y))
oracle(records, member) = u -> sum(logpdf(Normal(), u[i]) + member(r, u[i])
    for (i, r) in enumerate(sort(records; by=r -> r.id)))

@stestset "A member observes its own field without a guard" begin
    # The guarded spelling once; the oracle and Stan check the other laws.
    _, guarded = consumer_problem(collection(:guarded_normal)((; records=normal_records)))
    for (label, bare, records, member) in (
            ("normal", :bare_normal, normal_records, normal_member),
            ("scalar", :bare_scalar, scalar_records, normal_member),
            ("delay", :bare_delay, delay_records, delay_member))
        m = collection(bare)((; records))
        _, problem = consumer_problem(m)
        stan = consumer_stan(m, "record-observation-" * label)
        density = oracle(records, member)
        @test BridgeStan.param_unc_num(stan.model) == 2
        for u in ([0.0, 0.0], [0.4, -0.7], [-0.3, 1.1])
            value, gradient = check_consumer_point(problem, u, density)
            if label == "normal"
                expected, expected_gradient =
                    LogDensityProblems.logdensity_and_gradient(guarded, u)
                @test value ≈ expected
                @test gradient ≈ expected_gradient
            end
            stan_value, stan_gradient =
                BridgeStan.log_density_gradient(stan.model, u; propto=false)
            @test stan_value ≈ value atol=1e-9 rtol=1e-9
            @test stan_gradient ≈ gradient atol=1e-7 rtol=1e-7
        end
    end
end

@stestset "Only a field of an input is taken for data" begin
    declared = "a vector parameter is declared"
    # `other` is no input, so nothing can bind it.
    @test_throws declared component(:(other.y .~ Normal.(a, 1)))
    # A declared range on a field is neither a parameter nor an observation.
    @test_throws declared component(:(entry.y[1:2] .~ Normal.(a, 1)))
    # The other spellings of an observation are read once the record is bound.
    @test component(:(mi(entry.y) .~ Normal.(a, 1))) isa BRMComponent
    @test component(:([entry.y, entry.z] ~ MvNormal([a, a], entry.cov))) isa BRMComponent
end

@stestset "A record passed without a collection is refused by name" begin
    for name in (:bare_normal, :guarded_normal)
        single = brm(:(begin path ~ $name(entry) end); mod=@__MODULE__)
        @test_throws ["`entry.y .~ Normal.(a, entry.s)` observes a record field",
            "component bound in a record collection"] RKBRMI(single((; entry=first(normal_records))))
    end
end
end

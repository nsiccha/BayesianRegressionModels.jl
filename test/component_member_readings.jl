# A record member that observes its own field, as in
# `record.y[s] .~ Normal.(loc[s], scale)` inside its own plate, owns that
# field's predictive draws and log densities in `brm_descriptor`.
module MemberReadingsTest
using Test, BayesianRegressionModels, Distributions, StanBlocks
import BridgeStan
const BRM = BayesianRegressionModels
include(joinpath(@__DIR__, "testset_filter.jl"))

@brm function probe(entry, signal)
    offset ~ Normal(0, 1)
    if entry.noisy
        scale ~ LogNormal(0, 1)
    else
        scale = entry.sd
    end
    @plate for s in eachindex(entry.y)
        loc[s] = signal[entry.subject[s]] .+ offset .+ entry.shift[s]
        entry.y[s] .~ Normal.(loc[s], scale)
    end
    return (; loc)
end
const study = @brm begin
    mu ~ 1 + (1 | site)
    root .~ Normal.(mu, 1)
    @plate for i in eachindex(mu)
        signal[i] = 2 * mu[i]
    end
    for entry in entries
        probes[entry.id] ~ probe(entry, signal)
    end
end

# `b` and `a` share one emitted collection, `c` has the other declaration.
# Subject 2 of `a` and subject 1 of `c` have no readings. `a` and `b` have as
# many subjects as readings in total, split differently between them.
record(id, y; noisy=false) = (; id, noisy, sd=0.4, subject=collect(eachindex(y)), y,
    shift=[fill(0.1 * s, length(v)) for (s, v) in enumerate(y)])
const entries = [record(:b, [[0.6], Float64[]]),
                 record(:c, [Float64[], [0.4, -0.3, 0.2]]; noisy=true),
                 record(:a, [[0.1], [0.2, 0.3]])]
const data = (; site=[1, 2], root=[0.2, -0.1], entries)

instantiate(sb, name) = StanBlocks.stan_instantiate(sb;
    path=joinpath(mkpath(joinpath(tempdir(), "brm-member-readings")), name * ".stan")).model

# Each member's draws, log densities and fitted locations, selected by its key.
function member_values(sb, stan, u, seed)
    d = brm_descriptor(sb)
    names = BridgeStan.param_names(stan; include_tp=true, include_gq=true)
    x = BridgeStan.param_constrain(stan, u; include_tp=true, include_gq=true,
        rng=BridgeStan.StanRNG(stan, seed))
    function read(key, field; role=nothing)
        output = brm_output(d, field; submodel=(:probes, key), role)
        indices = brm_output_coordinates(output, names)
        @test indices == brm_output_coordinates(d, field, names; submodel=(:probes, key), role)
        x[indices]
    end
    d, names, read
end

# Positions follow the subjects' readings, so the draws of every member and
# site together are exactly the carrier's elements.
function check_partition(d, names, keys, role)
    outputs = [brm_output(d, :y; submodel=(:probes, key), role) for key in keys]
    for name in unique(o.name for o in outputs)
        carrier = only(o for o in d.outputs if o.name === name)
        found = reduce(vcat, brm_output_coordinates(o, names) for o in outputs if o.name === name)
        @test sort(found) == brm_output_coordinates(carrier, names)
    end
end

@stestset "A member's own readings are addressed by its record field" begin
    fit = SBBRMI(study(data); mod=@__MODULE__, total_groups=())
    reordered = (; data..., entries=reverse(entries))
    longer = (; data..., entries=[record(:a, [Float64[], [0.5, 0.1]]),
        record(:b, [[0.3, 0.2, 0.9], [0.7]]), record(:c, [[0.2], Float64[]]; noisy=true)])
    emptied = (; data..., entries=[record(:a, [Float64[], Float64[]]),
        record(:b, [[0.3], [0.7]]), record(:c, [[0.2], Float64[]]; noisy=true)])
    for (i, (design, sb)) in enumerate(((data, fit), (reordered, reprocess(fit, reordered)),
            (longer, reprocess(fit, longer)), (emptied, reprocess(fit, emptied))))
        stan = instantiate(sb, "member-readings")
        u = collect(range(-0.4, 0.5; length=BridgeStan.param_unc_num(stan)))
        d, names, read = member_values(sb, stan, u, i)
        ids = [e.id for e in design.entries]
        check_partition(d, names, ids, :posterior_predictive)
        check_partition(d, names, ids, :pointwise_loglik)
        for e in design.entries
            loc = read(e.id, :loc)
            scale = e.noisy ? only(read(e.id, :scale)) : e.sd
            ends = cumsum(length.(e.y))
            subjects = [stop-length(y)+1:stop for (stop, y) in zip(ends, e.y)]
            @test length(read(e.id, :y; role=:posterior_predictive)) == last(ends)
            # One log density per subject: the joint density of its readings.
            @test read(e.id, :y; role=:pointwise_loglik) ≈
                [sum(logpdf.(Normal.(loc[r], scale), y)) for (r, y) in zip(subjects, e.y)]
        end
        roles(key) = Set(o.role for o in brm_outputs(d; submodel=(:probes, key), logical=:y))
        @test all(key -> roles(key) == Set((:posterior_predictive, :pointwise_loglik)), ids)
        @test_throws "pass `role=`" brm_output(d, :y; submodel=(:probes, :a))
        @test_throws "binds no `sd`" brm_output(d, :sd; submodel=(:probes, :a))
    end
end

@stestset "Each member's draws follow its own fitted locations" begin
    sb = SBBRMI(study(data); mod=@__MODULE__, total_groups=())
    stan = instantiate(sb, "member-readings")
    u = collect(range(-0.4, 0.5; length=BridgeStan.param_unc_num(stan)))
    n = 4000
    draws = Dict(e.id => zeros(sum(length, e.y)) for e in entries)
    d = brm_descriptor(sb)
    names = BridgeStan.param_names(stan; include_tp=true, include_gq=true)
    indices = Dict(e.id => brm_output_coordinates(d, :y, names;
        submodel=(:probes, e.id), role=:posterior_predictive) for e in entries)
    rng = BridgeStan.StanRNG(stan, 11)
    for _ in 1:n
        x = BridgeStan.param_constrain(stan, u; include_tp=true, include_gq=true, rng)
        for e in entries
            draws[e.id] .+= x[indices[e.id]] ./ n
        end
    end
    _, _, read = member_values(sb, stan, u, 1)
    for e in entries
        scale = e.noisy ? only(read(e.id, :scale)) : e.sd
        @test draws[e.id] ≈ read(e.id, :loc) atol = 5 * scale / sqrt(n)
    end
end

@stestset "A new population's draws keep each member's readings" begin
    fit = SBBRMI(study(data); mod=@__MODULE__, total_groups=())
    rows = (; site=[7, 8, 9], root=[0., 0., 0.], entries=[
        record(:a, [[0., 0.], Float64[], [0.]]), record(:b, [[0.], [0., 0., 0.], [0.]]),
        record(:c, [Float64[], [0.], [0., 0.]]; noisy=true)])
    sb = reprocess(fit, rows; resample_groups=[:site])
    stan = instantiate(sb, "member-readings-population")
    u = zeros(BridgeStan.param_unc_num(stan))
    d, names, read = member_values(sb, stan, u, 5)
    ids = [e.id for e in rows.entries]
    check_partition(d, names, ids, :posterior_predictive)
    for e in rows.entries
        @test length(read(e.id, :y; role=:posterior_predictive)) == sum(length, e.y)
        @test length(read(e.id, :loc)) == sum(length, e.y)
    end
end

@stestset "The description selects the same member elements" begin
    d = brm_descriptor(SBBRMI(study(data); mod=@__MODULE__, total_groups=()))
    nodes = filter(c -> c.kind === :observation && haskey(c.provenance, :member),
        brm_description_components(brm_description(d)))
    for e in entries, role in (:posterior_predictive, :pointwise_loglik)
        node = only(c for c in nodes if c.provenance.member == (:probes, e.id))
        described = only(o for o in node.outputs if o.role === role)
        output = brm_output(d, :y; submodel=(:probes, e.id), role)
        @test described.name === output.name
        @test described.selection == output.member
    end
end

# Members whose plate cell observes one reading. The returned field `y` is the
# readings' location, not the record field `y`.
@brm function gauge(entry)
    level ~ Normal(0, 1)
    @plate for i in eachindex(entry.y)
        loc[i] = level * entry.x[i]
        entry.y[i] ~ Normal(loc[i], 2)
    end
    return (; y=loc)
end
const gauges = @brm begin
    for entry in entries
        levels[entry.id] ~ gauge(entry)
    end
end

@stestset "Members observe one reading per plate cell" begin
    entries = [(; id=:b, x=[1., 2.], y=[0.5, 0.9]), (; id=:a, x=[3.], y=[0.1]),
               (; id=:c, x=Float64[], y=Float64[])]
    sb = SBBRMI(gauges((; entries)); mod=@__MODULE__, total_groups=())
    stan = instantiate(sb, "member-gauges")
    d = brm_descriptor(sb)
    names = BridgeStan.param_names(stan; include_tp=true, include_gq=true)
    x = BridgeStan.param_constrain(stan, [0.2, -0.5, 0.8]; include_tp=true, include_gq=true,
        rng=BridgeStan.StanRNG(stan, 3))
    carriers = Set{Int}()
    for e in entries
        submodel = (:levels, e.id)
        level = only(x[brm_output_coordinates(d, :level, names; submodel)])
        @test x[brm_output_coordinates(d, :y, names; submodel)] ≈ level .* e.x
        drawn = brm_output_coordinates(d, :y, names; submodel, role=:posterior_predictive)
        @test length(drawn) == length(e.y)
        @test isdisjoint(carriers, drawn)
        union!(carriers, drawn)
    end
end
end

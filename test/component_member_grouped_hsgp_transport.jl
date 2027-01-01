module ComponentMemberGroupedHSGPTransportTest

# `brm_coordinate_transport` pairs HSGP terms (grouped by `by = ...` as well as
# ungrouped) declared inside a repeated record component member and inside a
# standalone `@brm function` component call: length scales, amplitudes and
# level x basis weights by member/call scope, parameter role and level label.
# Toy data only.

include(joinpath(@__DIR__, "rk_consumer_support.jl"))
using LinearAlgebra

function check_transport_parity(check_pairs, m, label)
    sb = SBBRMI(m; mod=@__MODULE__, total_groups=())
    stan = consumer_stan(m, "member-grouped-hsgp-" * label; mod=@__MODULE__).model
    names = BridgeStan.param_unc_names(stan)
    rk, problem = consumer_problem(m)
    t = brm_coordinate_transport(rk, sb, names)
    n = length(names)
    @test length(t.pairs) == n
    @test sort(t.permutation) == collect(1:n)
    # Supplied Stan names are addresses, not a required sorting order.
    reversed = brm_coordinate_transport(rk, sb, reverse(names))
    @test Dict(p.rk => p.stan for p in reversed.pairs) ==
          Dict(p.rk => p.stan for p in t.pairs)
    points = (collect(range(-0.35, 0.30; length=n)),
              [0.25 * sin(1.7 * i) for i in 1:n])
    for u in points
        v = brm_rk_point_to_stan(t, u)
        @test brm_stan_point_to_rk(t, v) ≈ u
        @test brm_check_coordinate_transport(t, rk, stan, u).max_error < 1e-10
    end
    report = brm_backend_agreement(t, problem, stan, points;
        value_rtol=1e-9, gradient_rtol=1e-8)
    @test report.agree
    check_pairs(t)
    t
end

# Guarded component: one member has an ungrouped trend HSGP beside a per-group
# deviation HSGP (anchored and clamped, with floor-bounded length-scale priors),
# a parent-block margin and plated readings; another member has neither HSGP.
@brm function guarded_channel(entry, walk)
    base ~ 1 + (1 | parentblock(:p) | entry.subject)
    effect(base, Intercept) ~ Normal(0.0, 1.0)
    scale ~ Exponential(1.0)
    if entry.has_smooth
        trend ~ 0 + hsgp(entry.time; k=entry.k, c=entry.c,
            extrapolate=:clamp, anchor=0.0)
        length_scale(trend, hsgp(entry.time)) ~ Uniform(length_scale_floor, entry.span)
        sd(trend, hsgp(entry.time)) ~ Normal(0.0, entry.time_sd)
        deviation ~ 0 + hsgp(entry.time; k=entry.k, c=entry.c, by=entry.time_subject,
            extrapolate=:clamp, anchor=0.0)
        length_scale(deviation, hsgp(entry.time)) ~ Uniform(length_scale_floor, entry.span)
        sd(deviation, hsgp(entry.time)) ~ Normal(0.0, entry.time_sd)
        curve = trend .+ deviation
    else
        curve = entry.baseline
    end
    @plate for s in eachindex(entry.y)
        entry.y[s] .~ Normal.(walk[s] .+ base[entry.unit_rows[s]] .+
            curve[entry.pick[s]], scale)
    end
    return (; base, curve)
end

const guarded_channels = @brm begin
    root ~ 0 + (1 | p | subject)
    primary .~ Normal.(root, 1.0)
    @plate for s in eachindex(input)
        walk[s] = input[s] * root[s]
    end
    for entry in records
        channels[entry.id] ~ guarded_channel(entry, walk)
    end
end

@stestset "Guarded record member pairs grouped and ungrouped HSGP beside a plain member" begin
    subjects = ["s3", "s1", "s2"]
    times = [0.0, 1.0, 2.5, 4.0]
    time_all = repeat(times, length(subjects))
    time_subject = repeat(subjects; inner=length(times))
    smooth_rec = (; id=:smooth, has_smooth=true, subject=subjects,
        time=time_all, time_subject, k=4, c=1.5, span=20.0, time_sd=0.8,
        unit_rows=[fill(1, 4), fill(2, 4), fill(3, 4)],
        pick=[collect(1:4), collect(5:8), collect(9:12)],
        y=[[0.2, 0.4, 0.1, -0.2], [-0.3, 0.0, 0.3, 0.5], [0.1, -0.1, 0.2, 0.4]])
    plain_rec = (; id=:plain, has_smooth=false, subject=subjects,
        baseline=[0.1, -0.2, 0.3],
        unit_rows=[[1, 1], [2], [3, 3]],
        pick=[[1, 1], [2], [3, 3]],
        y=[[0.3, 0.1], [-0.2], [0.4, 0.2]])
    # Input order (:plain, :smooth) differs from sorted key order.
    m = guarded_channels((; subject=subjects, primary=[0.2, -0.1, 0.3],
        input=[0.4, 0.7, -0.3], records=[plain_rec, smooth_rec]))
    check_transport_parity(m, "guarded-member") do t
        hsgp_pairs = [p for p in t.pairs if p.address.kind === :hsgp]
        @test all(p -> p.address.scope == (:channels, :smooth), hsgp_pairs)
        dev_pairs = [p for p in hsgp_pairs if p.address.predictor === :deviation]
        trend_pairs = [p for p in hsgp_pairs if p.address.predictor === :trend]
        # 1 length_scale + 1 sd + 3 levels * 4 basis weights = 14 grouped coordinates.
        @test length(dev_pairs) == 14
        @test count(p -> p.address.parameter === :length_scale, dev_pairs) == 1
        @test count(p -> p.address.parameter === :sd, dev_pairs) == 1
        weights = [p for p in dev_pairs if p.address.parameter === :basis_weights]
        @test length(weights) == 12
        @test Set(p.address.level for p in weights) == Set(["s1", "s2", "s3"])
        for lvl in ("s1", "s2", "s3")
            @test sort([p.address.index for p in weights if p.address.level == lvl]) == [1, 2, 3, 4]
        end
        # 1 length_scale + 1 sd + 4 basis weights = 6 ungrouped coordinates.
        @test length(trend_pairs) == 6
    end
end

# Multi-member variant: all members share one plate, with varying level counts,
# varying basis counts and non-alphabetical level labels.
@brm function grouped_curve(entry)
    deviation ~ 0 + hsgp(entry.time; k=entry.k, c=1.5, by=entry.group,
        extrapolate=:clamp, anchor=0.0)
    length_scale(deviation, hsgp(entry.time)) ~ Uniform(length_scale_floor, entry.span)
    sd(deviation, hsgp(entry.time)) ~ Normal(0.0, entry.sd_scale)
    return sum(deviation)
end

const grouped_curves = @brm begin
    for entry in records
        curves[entry.id] ~ grouped_curve(entry)
    end
    y .~ Normal.(curves, 1.0)
end

@stestset "Multiple members pair ragged and equal-sized grouped HSGPs by key and level" begin
    # Ragged: :b has 3 levels x 4 basis (12 weights), :a has 2 levels x 3 basis (6 weights).
    # Input order (:b, :a) is reversed from sorted key order.
    rec_b = (; id=:b, k=4, span=25.0, sd_scale=0.7,
        time=repeat([0.0, 1.0, 2.5, 4.0], 3),
        group=repeat(["z", "a", "m"]; inner=4))
    rec_a = (; id=:a, k=3, span=18.0, sd_scale=1.1,
        time=repeat([0.0, 0.8, 2.0], 2),
        group=repeat(["q", "p"]; inner=3))
    m_ragged = grouped_curves((; records=[rec_b, rec_a], y=[0.5, -0.3]))
    check_transport_parity(m_ragged, "ragged-members") do t
        weights = [p for p in t.pairs if p.address.kind === :hsgp &&
            p.address.parameter === :basis_weights]
        @test length(weights) == 18
        @test Set(p.address.level for p in weights if p.address.scope == (:curves, :a)) ==
              Set(["p", "q"])
        @test Set(p.address.level for p in weights if p.address.scope == (:curves, :b)) ==
              Set(["a", "m", "z"])
        @test count(p -> p.address.scope == (:curves, :a), weights) == 6
        @test count(p -> p.address.scope == (:curves, :b), weights) == 12
    end

    # Equal-sized: both members have 2 levels x 3 basis (6 weights each), distinct labels.
    rec_c = (; id=:b, k=3, span=20.0, sd_scale=0.9,
        time=repeat([0.0, 1.0, 3.0], 2),
        group=repeat(["w", "x"]; inner=3))
    rec_d = (; id=:a, k=3, span=15.0, sd_scale=1.2,
        time=repeat([0.0, 0.5, 1.5], 2),
        group=repeat(["m", "k"]; inner=3))
    m_equal = grouped_curves((; records=[rec_c, rec_d], y=[0.2, -0.4]))
    check_transport_parity(m_equal, "equal-members") do t
        weights = [p for p in t.pairs if p.address.kind === :hsgp &&
            p.address.parameter === :basis_weights]
        @test length(weights) == 12
        @test Set(p.address.level for p in weights if p.address.scope == (:curves, :a)) ==
              Set(["k", "m"])
        @test Set(p.address.level for p in weights if p.address.scope == (:curves, :b)) ==
              Set(["w", "x"])
    end
end

# Computed length scale, fixed amplitude and a member-local random effect
# inside a ragged record collection.
@brm function assigned_scale_curve(record)
    w ~ Normal(0.0, 1.0)
    offset ~ 0 + (1 | record.g)
    f ~ 0 + hsgp(record.x; k=record.k, c=1.5, by=record.g)
    sd(f, hsgp(record.x)) = 1.0
    length_scale(f, hsgp(record.x)) = exp(w)
    return sum(offset) + sum(f)
end

const assigned_scale_curves = @brm begin
    for record in records
        curves[record.id] ~ assigned_scale_curve(record)
    end
    y .~ Normal.(curves, 1.0)
end

@stestset "Record member grouped HSGP with computed scales and local ranef pairs cleanly" begin
    records = [
        (; id=:b, k=4, x=collect(0.0:7.0), g=repeat(["e", "d"], 4)),
        (; id=:a, k=3, x=collect(0.0:5.0), g=repeat(["c", "a", "b"], 2)),
    ]
    m = assigned_scale_curves((; records, y=[-1.3, 0.7]))
    check_transport_parity(m, "assigned-scales") do t
        # 2 member scalars w + 2 ranef scales + 5 ranef draws + 17 HSGP weights = 26.
        @test length(t.pairs) == 26
        hsgp_pairs = [p for p in t.pairs if p.address.kind === :hsgp]
        @test length(hsgp_pairs) == 17
        @test all(p -> p.address.parameter === :basis_weights, hsgp_pairs)
        @test Set(p.address.level for p in hsgp_pairs if p.address.scope == (:curves, :a)) ==
              Set(["a", "b", "c"])
        @test Set(p.address.level for p in hsgp_pairs if p.address.scope == (:curves, :b)) ==
              Set(["d", "e"])
        ranef_z = [p for p in t.pairs if p.address.kind === :ranef_z]
        @test length(ranef_z) == 5
        @test Set(p.address.level for p in ranef_z if p.address.scope == (:curves, :a)) ==
              Set(["a", "b", "c"])
        @test Set(p.address.level for p in ranef_z if p.address.scope == (:curves, :b)) ==
              Set(["d", "e"])
    end
end

# Standalone `@brm function` component calls: repeated calls, nested call and `cor = L`.
@brm function standalone_group_curve(t, g)
    deviation ~ 0 + hsgp(t; k=3, c=1.5, by=g)
    return deviation
end

@brm function nested_group_curve(t, g)
    inner ~ standalone_group_curve(t, g)
    shift ~ Normal(0.0, 0.5)
    return inner .+ shift
end

@brm function correlated_group_curve(t, g)
    L ~ LKJCholesky(3, 2.0)
    level ~ 1 + hsgp(t; k=3, c=1.5, by=g, cor=L)
    return level
end

const repeated_standalone = @brm begin
    left ~ standalone_group_curve(t1, g1)
    right ~ standalone_group_curve(t2, g2)
    outer ~ nested_group_curve(t1, g1)
    y1 .~ Normal.(left .+ outer, 0.8)
    y2 .~ Normal.(right, 0.8)
end

const correlated_standalone = @brm begin
    comp ~ correlated_group_curve(t1, g1)
    sigma ~ Exponential(1.0)
    y1 .~ Normal.(comp, sigma)
end

@stestset "Standalone and nested component calls pair grouped HSGP by scope and level" begin
    data = (;
        t1=repeat([0.0, 1.0, 2.5], 3),
        g1=repeat(["c", "a", "b"]; inner=3),
        t2=repeat([0.0, 1.5, 3.0], 2),
        g2=repeat(["y", "x"]; inner=3),
        y1=[0.1, -0.2, 0.3, 0.0, 0.4, -0.1, 0.2, -0.3, 0.5],
        y2=[0.2, -0.1, 0.3, -0.4, 0.1, 0.2],
    )
    check_transport_parity(repeated_standalone(data), "standalone-repeated") do t
        weights = [p for p in t.pairs if p.address.kind === :hsgp &&
            p.address.parameter === :basis_weights]
        @test Set(p.address.scope for p in weights) ==
              Set(((:left,), (:right,), (:outer, :inner)))
        @test Set(p.address.level for p in weights if p.address.scope == (:left,)) ==
              Set(["a", "b", "c"])
        @test Set(p.address.level for p in weights if p.address.scope == (:right,)) ==
              Set(["x", "y"])
        @test Set(p.address.level for p in weights if p.address.scope == (:outer, :inner)) ==
              Set(["a", "b", "c"])
    end

    check_transport_parity(correlated_standalone(data), "standalone-correlated") do t
        @test length(t.correlations) == 1
        weights = [p for p in t.pairs if p.address.kind === :hsgp &&
            p.address.parameter === :basis_weights]
        @test length(weights) == 9
        @test all(p -> p.address.scope == (:comp,), weights)
        @test Set(p.address.level for p in weights) == Set(["a", "b", "c"])
    end
end

end

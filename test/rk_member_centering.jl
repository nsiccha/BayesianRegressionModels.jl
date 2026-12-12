# A single plate program can have a different basis, level table and set of
# scale coordinates at every position. Compare the rows to the sampled names
# and to the spectral scales in the bound program.
using Test, BayesianRegressionModels, ReactiveKernels, ReactiveKernelsPPL
const BRM = BayesianRegressionModels

@brm function trend(config)
    population ~ 0 + hsgp(config.time; k=config.k, c=1.5)
    deviations ~ 0 + hsgp(config.time; k=config.k, c=1.5, by=config.unit,
                          extrapolate=:clamp, anchor=0.0)
    length_scale(deviations, hsgp(config.time)) ~ Uniform(0.2, 4.0)
    sd(deviations, hsgp(config.time)) ~ Normal(0.0, 1.0)
    value = sum(population + deviations)
    return value
end

const trends = @brm begin
    for e in records
        curves[e.id] ~ trend(e)
    end
    y .~ Normal.(curves, 1)
end

@brm function shift(config)
    base ~ 1 + (1 | q | config.unit)
    return sum(base)
end

const shifts = @brm begin
    for e in records
        curves[e.id] ~ shift(e)
    end
    y .~ Normal.(curves, 1)
end

function check_accounting(rk, rows; nskipped=length(rows.cells))
    chart = rk_centering_cells(rk)
    @test length(chart.skipped) == nskipped
    covered = Int[i for d in values(chart.design) for i in d.rows]
    @test sort(vcat(covered, [s.cell for s in chart.skipped])) == eachindex(rows.cells)
    for s in chart.skipped
        c = rows.cells[s.cell]
        @test (s.name, s.block, s.family) == (c.name, c.block, c.family)
        @test occursin("plate", s.reason)
    end
    chart
end

@testset "record members with grouped and ungrouped basis weights" begin
    records = [(; id=:a, k=3, time=collect(range(0.0, 2.0; length=6)),
                unit=repeat(["u1", "u2", "u3"], 2)),
               (; id=:b, k=4, time=collect(range(-2.0, 2.0; length=8)),
                unit=repeat(["v1", "v2"], 4))]
    rk = RKBRMI(trends((; records, y=[0.3, -0.2])))
    names = String.(BRM._rk_layout_coordinate_names(rk))
    rows = adaptive_centering_cells(rk)
    @test length(rows.cells) == 24
    @test allunique(c.effect for c in rows.cells)
    @test all(c -> c.family === :hsgp && names[c.effect] == c.name, rows.cells)
    @test isempty(adaptive_centering_cells(rk; hsgp=false).cells)
    @test length(unique(b.term for b in rows.blocks)) == 4
    @test [b.n_basis for b in rows.blocks] == [3, 3, 3, 3, 4, 4, 4]
    @test [b.level_index for b in rows.blocks] == [1, 1, 2, 3, 1, 1, 2]
    member = only(r for r in BRM._rk_coordinate_records(rk) if r.kind === :cell_component)
    terms = [t for t in member.members if t.kind === :hsgp]
    ports = Tuple(Symbol(member.declaration, ".", t.declaration, ".", t.spectral) for t in terms)
    x = collect(range(-0.45, 0.6; length=length(names)))
    scales = BRM._rk_value_reader(rk, ports)(x)
    physical(h) = h.lower + (isfinite(h.upper) ?
        (h.upper - h.lower) / (1 + exp(-x[h.coordinate])) : exp(x[h.coordinate]))
    for (i, record) in pairs(records), (t, port) in zip(terms, ports)
        prefix = string(member.declaration, ".", t.declaration, ".")
        nlevels = t.grouped ? length(unique(record.unit)) : 1
        width = 1.5 * (maximum(record.time) - minimum(record.time)) / 2
        for g in 1:nlevels, k in 1:record.k
            name = t.grouped ? string(prefix, t.locals.weights, ".", i, ".", g, ".", k) :
                string(prefix, "beta_raw.", i, ".", k)
            c = only(c for c in rows.cells if c.name == name)
            @test (c.level_index, c.term) == (g, k)
            sd, rho = c.scale.sigma, only(c.scale.length_scales)
            @test names[sd.coordinate] == string(prefix, t.grouped ? t.locals.scales.sd : :sigma, ".", i)
            @test startswith(names[rho.coordinate], prefix) && endswith(names[rho.coordinate], ".$i")
            if t.grouped
                @test (rho.lower, rho.upper) == (0.2, 4.0)
            end
            omega2 = only(c.scale.omega2)
            @test omega2 ≈ (k * pi / (2 * width))^2
            s, l = physical(sd), physical(rho)
            @test log(s) + log(l * sqrt(2pi)) / 2 - l^2 * omega2 / 4 ≈
                log(scales[port][i][k]) atol=1e-12
        end
    end
    @test check_accounting(rk, rows).cells === nothing
end

@testset "record members have separate random-effect locations and scales" begin
    records = [(; id=:a, unit=["u1", "u2", "u3", "u1"]),
               (; id=:b, unit=["u1", "u2", "u1", "u2"])]
    rk = RKBRMI(shifts((; records, y=[0.1, -0.2])))
    names = String.(BRM._rk_layout_coordinate_names(rk))
    rows = adaptive_centering_cells(rk)
    @test length(rows.cells) == 5
    @test allunique(c.effect for c in rows.cells)
    @test length(unique(b.binding for b in rows.blocks)) == 2
    @test [b.n_levels for b in rows.blocks] == [3, 2]
    blocks = adaptive_centering_blocks(rk)
    for b in rows.blocks
        scale = only(only(b.log_scales).linear).coordinate
        @test names[scale] == "curves_member_all.b_q_config_unit.tau_1.$(b.block)"
    end
    for c in rows.cells
        @test c.family === :ranef && c.name == names[c.effect]
        @test c.name == string(blocks[c.block].ranef.z, ".", c.level_index, ".1")
        @test isempty(c.location.containers)
        @test names[c.location.coefficient] == "curves_member_all.base_Intercept.$(c.block)"
    end
    @test check_accounting(rk, rows).cells === nothing

    # Omitted levels still have sampled coordinates on a frozen replay.
    fewer = [(; id=:a, unit=["u1", "u1"]), (; id=:b, unit=["u2", "u2"])]
    replay = reprocess(rk, (; records=fewer, y=[0.1, -0.2]))
    @test adaptive_centering_cells(replay) == rows

    # A member's unavailable JAX endpoint does not hide an ordinary block
    # or a top-level grouped HSGP term.
    mixed = @brm begin
        for e in records
            curves[e.id] ~ shift(e)
        end
        mu ~ 1 + (1 | g) + hsgp(t; k=3, c=1.5, by=g)
        y .~ Normal.(curves, 1)
        w .~ Normal.(mu, 1)
    end
    both = RKBRMI(mixed((; records, y=[0.1, -0.2], w=[0.0, 0.2, -0.1, 0.3],
                           g=["u1", "u2", "u1", "u2"], t=[0.0, 0.5, 1.0, 1.5])))
    chart = check_accounting(both, adaptive_centering_cells(both); nskipped=5)
    @test Set(keys(chart.cells)) == Set((Symbol("b_g.z"), Symbol("hsgp_t.z")))
end

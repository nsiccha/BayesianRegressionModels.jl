# A single plate program can have a different basis, level table and set of
# scale coordinates at every position. Compare the rows to the sampled names,
# the spectral scales in the bound program, native chart maps, WarmupHMC's
# `_centering_cells` accessor, and end-to-end Python/JAX charted modules.
using Test
include(joinpath(@__DIR__, "jax_module_driver.jl"))
using BayesianRegressionModels, ReactiveKernels, ReactiveKernelsPPL, Random
using ReactiveKernelsJAX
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

@brm function slope_member(config)
    base ~ 1 + config.x + (1 + config.x | q | config.unit)
    return sum(base)
end

const member_slopes = @brm begin
    for e in records
        curves[e.id] ~ slope_member(e)
    end
    y .~ Normal.(curves, 1)
end

# The budget sets the slope's prior. Each member's intercept location
# includes the slope times that unit's mean of x.
@brm function r2d2_member(config)
    base ~ 1 + config.x + (1 | q | config.unit)
    sd(:, q) ~ r2d2(include=:population)
    return sum(base)
end

const member_r2d2 = @brm begin
    for e in records
        curves[e.id] ~ r2d2_member(e)
    end
    y .~ Normal.(curves, 1)
end

@brm function student_member(config)
    base ~ 1 + (1 | q | config.unit)
    ranef(:, q) ~ TDist(4.0)
    return sum(base)
end

const member_student_t = @brm begin
    for e in records
        curves[e.id] ~ student_member(e)
    end
    y .~ Normal.(curves, 1)
end

@brm function known_sd_member(config)
    base ~ 1 + (1 | q | config.unit)
    sd(:, q) = 0.5
    return sum(base)
end

const member_known_sd = @brm begin
    for e in records
        curves[e.id] ~ known_sd_member(e)
    end
    y .~ Normal.(curves, 1)
end

@brm function uncorr_slope_member(config)
    base ~ 1 + config.x + (1 + config.x || config.unit)
    return sum(base)
end

const member_uncorr_slopes = @brm begin
    for e in records
        curves[e.id] ~ uncorr_slope_member(e)
    end
    y .~ Normal.(curves, 1)
end

@brm function bounded_sd_member(config)
    base ~ 1 + (1 | q | config.unit)
    sd(:, q) ~ Uniform(0.1, 2.0)
    return sum(base)
end

const member_bounded_sd = @brm begin
    for e in records
        curves[e.id] ~ bounded_sd_member(e)
    end
    y .~ Normal.(curves, 1)
end

@brm function corr_zero_loc_member(config)
    base ~ 0 + (1 + config.x | q | config.unit)
    return sum(base)
end

const member_corr_zero_loc = @brm begin
    for e in records
        curves[e.id] ~ corr_zero_loc_member(e)
    end
    y .~ Normal.(curves, 1)
end

# A member's `|q|` block over predictors on different row sets, joined by the
# labels of `unit` and `unit_b` (snag rk-centering-cel-c3d0e188): the native
# rows centre each term on its intercept alone, `b`'s slope projected nowhere.
@brm function joined_member(config)
    a ~ 1 + (1 | q | config.unit)
    b ~ 1 + config.x + (1 | q | config.unit_b)
    return sum(a) + sum(b)
end

const member_joined = @brm begin
    for e in records
        curves[e.id] ~ joined_member(e)
    end
    y .~ Normal.(curves, 1)
end

# `unit_b` names fewer labels than `unit` in the first record and one it never
# names in the second.
const records_joined = [
    (; id=:a, unit=["u1", "u2", "u3", "u1"], unit_b=["u2", "u3", "u3"], x=[-0.5, 0.4, 1.1]),
    (; id=:b, unit=["v1", "v2", "v1"], unit_b=["v2", "v3"], x=[0.7, -1.2])]

@brm function ungrouped_trend(config)
    population ~ 0 + hsgp(config.time; k=config.k, c=1.5)
    return sum(population)
end

const ungrouped_trends = @brm begin
    for e in records
        curves[e.id] ~ ungrouped_trend(e)
    end
    y .~ Normal.(curves, 1)
end

@brm function simple_grouped_trend(config)
    deviations ~ 0 + hsgp(config.time; k=config.k, c=1.5, by=config.unit)
    return sum(deviations)
end

const simple_grouped_trends = @brm begin
    for e in records
        curves[e.id] ~ simple_grouped_trend(e)
    end
    y .~ Normal.(curves, 1)
end

function check_accounting(rk, rows; nskipped=0)
    chart = rk_centering_cells(rk)
    @test length(chart.skipped) == nskipped
    covered = Int[i for d in values(chart.design) for i in d.rows]
    @test sort(vcat(covered, [s.cell for s in chart.skipped])) == eachindex(rows.cells)
    for s in chart.skipped
        c = rows.cells[s.cell]
        @test (s.name, s.block, s.family) == (c.name, c.block, c.family)
    end
    chart
end

function expected_row_location(c, u)
    loc = c.location.coefficient == 0 ? 0.0 : u[c.location.coefficient]
    for t in c.location.terms
        loc += t.weight * u[t.coordinate]
    end
    loc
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

    # Both the ungrouped (7 rows) and grouped (17 rows) member HSGP terms are
    # covered as plate-scoped chart cells, with zero rows skipped.
    chart = check_accounting(rk, rows; nskipped=0)
    pop_term = only(t for t in terms if !t.grouped)
    dev_term = only(t for t in terms if t.grouped)
    pop_latent = Symbol(member.declaration, ".", pop_term.declaration, ".beta_raw")
    dev_latent = Symbol(member.declaration, ".", dev_term.declaration, ".", dev_term.locals.weights)
    @test Set(keys(chart.cells)) == Set((pop_latent, dev_latent))
    for latent in (pop_latent, dev_latent)
        @test chart.cells[latent].location == 0.0
        @test chart.cells[latent].target == 0.0
        @test chart.cells[latent].coupled === true
    end
    d_pop = chart.design[pop_latent]
    @test d_pop.family === :hsgp && d_pop.group === nothing && d_pop.levels === nothing
    @test d_pop.term == Symbol(member.declaration, ".", pop_term.declaration)
    @test d_pop.spectral_scale == Symbol(d_pop.term, ".", pop_term.spectral)
    @test length(d_pop.rows) == 7
    d_dev = chart.design[dev_latent]
    @test d_dev.family === :hsgp && d_dev.group == dev_term.group && d_dev.levels !== nothing
    @test d_dev.term == Symbol(member.declaration, ".", dev_term.declaration)
    @test d_dev.spectral_scale == Symbol(d_dev.term, ".", dev_term.spectral)
    @test length(d_dev.rows) == 17

    # Native chart endpoints, maps, WarmupHMC `_centering_cells` accessor, and
    # density for both ragged plate cells (plus a floor-underflow point).
    prog = ReactiveKernelsPPL._chart_program(chart.model, chart.plan, chart.cells)
    q_fn(want) = ReactiveKernelsPPL._chart_query(prog, chart.plan, want)
    native = ReactiveKernelsPPL._centering_cells(chart.model, chart.plan, chart.cells;
        u0=nothing, on_error=nothing)
    @test Set(r.name for r in native.records) == Set((pop_latent, dev_latent))
    reader = BRM._rk_value_reader(rk, (d_pop.spectral_scale, d_dev.spectral_scale))
    plain_fn = prepare_query(rk.model, rk_bound_plan(rk), :sampler)
    x_floor = copy(x)
    for row_id in d_pop.rows, h in rows.cells[row_id].scale.length_scales
        h.coordinate == 0 || (x_floor[h.coordinate] = 4.0)
    end
    nlevels = [length(unique(r.unit)) for r in records]
    c_val = NamedTuple{(pop_latent, dev_latent)}((0.35, 0.65))
    for pt in (x, x_floor)
        sc = reader(pt)
        want_pop_ls = reduce(vcat, (BRM.brm_centering_log_scale.(sc[d_pop.spectral_scale][i])
            for i in eachindex(records)))
        want_dev_ls = reduce(vcat, (repeat(BRM.brm_centering_log_scale.(sc[d_dev.spectral_scale][i]),
            inner=nlevels[i]) for i in eachindex(records)))
        ends = Base.invokelatest(q_fn(prog.wants.endpoints), pt, c_val)
        @test ends[pop_latent][:log_scale] ≈ want_pop_ls atol=1e-12
        @test ends[dev_latent][:log_scale] ≈ want_dev_ls atol=1e-12
        nat_vals = Base.invokelatest(native.kernel, pt)
        for rec in native.records
            want = rec.name === pop_latent ? want_pop_ls : want_dev_ls
            @test nat_vals[rec.log_scale] ≈ want atol=1e-12
        end
        u = Base.invokelatest(q_fn(prog.wants.to_model), pt, c_val)
        @test Base.invokelatest(q_fn(prog.wants.from_model), u, c_val) ≈ pt atol=1e-12
        plain_ld = Base.invokelatest(plain_fn, u)
        @test Base.invokelatest(q_fn(prog.wants.log_density), pt, c_val) ≈
            plain_ld - 0.35 * sum(want_pop_ls) - 0.65 * sum(want_dev_ls) atol=1e-12
    end
end

@testset "record members have separate random-effect charts" begin
    # Case 1: one-term Gaussian random intercept with per-member population intercept.
    records_shift = [(; id=:a, unit=["u1", "u2", "u3", "u1"]),
                     (; id=:b, unit=["u1", "u2", "u1", "u2"])]
    rk_shift = RKBRMI(shifts((; records=records_shift, y=[0.1, -0.2])))
    names_shift = String.(BRM._rk_layout_coordinate_names(rk_shift))
    rows_shift = adaptive_centering_cells(rk_shift)
    @test length(rows_shift.cells) == 5
    @test [b.n_levels for b in rows_shift.blocks] == [3, 2]
    for (i, n) in ((1, 3), (2, 2))
        member_cells = [c for c in rows_shift.cells if startswith(c.name, "curves_member_all.b_q_config_unit.z.$i.")]
        @test length(member_cells) == n
        @test all(c -> names_shift[c.location.coefficient] == "curves_member_all.base_Intercept.$i", member_cells)
        scale = only(only(rows_shift.blocks[i].log_scales).linear).coordinate
        @test names_shift[scale] == "curves_member_all.b_q_config_unit.tau_1.$i"
    end
    # Omitted levels still have sampled coordinates on a frozen replay.
    fewer = [(; id=:a, unit=["u1", "u1"]), (; id=:b, unit=["u2", "u2"])]
    @test adaptive_centering_cells(reprocess(rk_shift, (; records=fewer, y=[0.1, -0.2]))) == rows_shift

    # Case 2: correlated random intercept + slope (K = 2, ragged G = [3, 2]) with
    # joint per-member population projection and LKJ correlation factor.
    records_slope = [(; id=:a, unit=["u1", "u2", "u3", "u1", "u2", "u3"],
                      x=[-1.0, 0.0, 1.0, 0.5, -0.5, 2.0]),
                     (; id=:b, unit=["v1", "v2", "v1", "v2"],
                      x=[-0.8, 0.4, 1.2, -0.4])]
    rk_slope = RKBRMI(member_slopes((; records=records_slope, y=[0.2, -0.1])))
    rows_slope = adaptive_centering_cells(rk_slope)
    @test length(rows_slope.cells) == 10
    @test [b.n_levels for b in rows_slope.blocks] == [3, 2]
    @test [b.n_terms for b in rows_slope.blocks] == [2, 2]
    # Vary just the known correlations in two otherwise compatible rows.
    # The diagonals agree, so the existing chart can share its log scales.
    # A single constant in the plate would give one member the wrong sign.
    let cx = BRM._rk_centering_context(rk_slope, String.(BRM._rk_layout_coordinate_names(rk_slope)))
        info = BRM._rk_centering_plate_info(cx)
        plates = Set(keys(info))
        part = BRM._rk_centering_plate_part(first(rows_slope.blocks).binding, plates)
        blocks = [(; b..., correlation=(; free=Int[], cpc=[rho]))
                  for (b, rho) in zip(rows_slope.blocks, (0.4, -0.4))]
        rows = (; blocks, cells=rows_slope.cells)
        analyze(enable) = BRM._rk_centering_member_ranef(cx, rows, info[part.plate],
            part.local_name, collect(eachindex(rows.cells)), plates; cross_terms=enable)
        @test analyze(false) isa NamedTuple
        @test occursin("different known correlations", analyze(true))
    end

    # Case 3: Student-t random intercept (per-level mixing weights, ragged G = [3, 2]).
    rk_student = RKBRMI(member_student_t((; records=records_shift, y=[0.1, -0.2])))
    rows_student = adaptive_centering_cells(rk_student)
    @test length(rows_student.cells) == 5

    # Case 4: known constant scale across members (literal log_scale endpoint).
    rk_known = RKBRMI(member_known_sd((; records=records_shift, y=[0.1, -0.2])))
    rows_known = adaptive_centering_cells(rk_known)
    @test length(rows_known.cells) == 5

    # Case 4b: a joined block, levels [3, 3] over each record's joint labels.
    rk_joined = RKBRMI(member_joined((; records=records_joined, y=[0.1, -0.2])))
    rows_joined = adaptive_centering_cells(rk_joined)
    @test [b.n_levels for b in rows_joined.blocks] == [3, 3]
    @test all(c -> c.location.coefficient != 0 && isempty(c.location.terms), rows_joined.cells)

    cases = Tuple[
        ("shift", rk_shift, rows_shift, 1),
        ("correlated slope", rk_slope, rows_slope, 2),
        ("student-t", rk_student, rows_student, 1),
        ("known scale", rk_known, rows_known, 1),
        ("joined", rk_joined, rows_joined, 2)]

    # Case 5: each member shares one R2D2 budget across its random intercept
    # and population slope. Check the records even before plate lowering.
    model = member_r2d2((; records=records_slope, y=[0.2, -0.1]))
    plan = BRM._brm_rk_plan(model)
    component(adaptive) = only(r for r in BRM._rk_coordinate_records(plan; adaptive)
                               if r.kind === :cell_component)
    @test [r.kind for r in component(false).members] == [:population]
    members = component(true).member_adaptive
    @test length(members) == 2
    @test all(m -> count(r -> r.kind === :r2d2_ranef, m.coordinates) == 1, members)
    @test all(m -> count(r -> r.kind === :population, m.coordinates) == 2, members)
    # ReactiveKernelsPPL first lowered Dirichlet draws inside a plate in 0.1.419.
    if pkgversion(ReactiveKernelsPPL) >= v"0.1.419"
        rk = RKBRMI(model)
        rows = adaptive_centering_cells(rk)
        @test length(rows.cells) == 5
        @test [b.n_levels for b in rows.blocks] == [3, 2]
        @test [b.levels for b in rows.blocks] == [["u1", "u2", "u3"], ["v1", "v2"]]
        names = String.(BRM._rk_layout_coordinate_names(rk))
        for (i, b) in pairs(rows.blocks)
            @test b.binding == Symbol("curves_member_all.$i.b_q_config_unit")
            ls = only(b.log_scales)
            stem = "curves_member_all.b_q_config_unit_r2d2_1"
            @test names[only(ls.linear).coordinate] == "$(stem)_ref_1.$i"
            @test names[only(ls.unit).coordinate] == "$(stem)_R2.$i"
            share = only(ls.simplex)
            @test names[share.coordinates] == ["$(stem)_phi.$i.1"]
            @test share.entry == 1
            for c in rows.cells
                c.block == i || continue
                @test c.name == "curves_member_all.b_q_config_unit.z.$i.$(c.level_index).1"
                @test names[c.location.coefficient] == "curves_member_all.pop_base.beta_pop.$i.1"
            end
        end
        # A replay omits u2, retains its sampled coordinate, and recomputes
        # the projections from the remaining observations.
        fewer = [(; r..., unit=r.unit[[1, end]], x=r.x[[1, end]]) for r in records_slope]
        replay = adaptive_centering_cells(reprocess(rk, (; records=fewer, y=[0.2, -0.1])))
        @test replay.blocks == rows.blocks
        @test [c.name for c in replay.cells] == [c.name for c in rows.cells]
        for (plan, data) in ((rows, records_slope), (replay, fewer)), c in plan.cells
            r = data[c.block]
            x = r.x[r.unit .== c.level]
            if isempty(x) || iszero(sum(x))
                @test isempty(c.location.terms)
            else
                t = only(c.location.terms)
                @test names[t.coordinate] == "curves_member_all.pop_base.beta_pop.$(c.block).2"
                @test t.weight ≈ sum(x) / length(x)
            end
        end
        push!(cases, ("r2d2", rk, rows, 1))
    else
        @test_broken (RKBRMI(model); true)
    end

    for (label, rk, rows, expected_k) in cases
        names = String.(BRM._rk_layout_coordinate_names(rk))
        chart = check_accounting(rk, rows; nskipped=0)
        key = only(keys(chart.cells))
        @test !haskey(chart.cells[key], :coupled)
        @test chart.cells[key].target == 0.0
        d = chart.design[key]
        @test d.family === :ranef && d.n_terms == expected_k
        @test length(d.rows) == length(rows.cells)
        if label == "correlated slope"
            @test d.correlation !== nothing
        elseif label == "student-t"
            @test d.mixing !== nothing
        elseif label == "known scale"
            @test chart.cells[key].log_scale ≈ log(0.5)
        elseif label == "joined"
            # Each term reads its own column's level index into the joint table.
            @test d.level_indices == (Symbol("curves_member_all.config_unit_level"),
                                      Symbol("curves_member_all.config_unit_b_level"))
            @test d.level_index === nothing
        end
        label == "joined" || @test d.level_indices == ntuple(_ -> d.level_index, d.n_terms)

        # Verify native chart endpoints, WarmupHMC `_centering_cells`, roundtrips,
        # and log-density against `adaptive_centering_cells` and the plain model.
        prog = ReactiveKernelsPPL._chart_program(chart.model, chart.plan, chart.cells)
        q_fn(want) = ReactiveKernelsPPL._chart_query(prog, chart.plan, want)
        native = ReactiveKernelsPPL._centering_cells(chart.model, chart.plan, chart.cells;
            u0=nothing, on_error=nothing)
        rec = only(native.records)
        @test rec.name === key && rec.size == length(d.rows)
        plain_fn = prepare_query(rk.model, rk_bound_plan(rk), :sampler)
        rng = Xoshiro(17 + expected_k)
        u_pt = 0.25 .* randn(rng, length(names))
        want_loc = [expected_row_location(rows.cells[id], u_pt) for id in d.rows]
        ncells = length(d.rows)
        c_scalar = NamedTuple{(key,)}((0.35,))
        ends = Base.invokelatest(q_fn(prog.wants.endpoints), u_pt, c_scalar)
        @test ends[key][:location] ≈ want_loc atol=1e-12
        raw_ls = ends[key][:log_scale]
        want_ls = raw_ls isa Real ? fill(Float64(raw_ls), ncells) : collect(Float64, raw_ls)
        @test length(want_ls) == ncells
        nat_vals = Base.invokelatest(native.kernel, u_pt)
        got_loc = rec.scalar_location ? fill(only(nat_vals[rec.location]), ncells) :
            nat_vals[rec.location]
        got_ls = rec.scalar_log_scale ? fill(only(nat_vals[rec.log_scale]), ncells) :
            nat_vals[rec.log_scale]
        @test got_loc ≈ want_loc atol=1e-12
        @test got_ls ≈ want_ls atol=1e-12
        # Cross-check log_scale directly against model values for every case.
        scale_port(k) = Symbol(replace(names[only(first(rows.blocks).log_scales[k].linear).coordinate],
            r"\.\d+$" => ""))
        if label == "shift"
            tau_port = scale_port(1)
            taus = BRM._rk_value_reader(rk, (tau_port,))(u_pt)[tau_port]
            @test want_ls ≈ vcat(fill(log(taus[1]), 3), fill(log(taus[2]), 2)) atol=1e-12
        elseif label == "student-t"
            tau_port = scale_port(1)
            w_port = d.mixing
            vals = BRM._rk_value_reader(rk, (tau_port, w_port))(u_pt)
            @test want_ls ≈ vcat(
                log(vals[tau_port][1]) .+ 0.5 .* log.(vals[w_port][1]),
                log(vals[tau_port][2]) .+ 0.5 .* log.(vals[w_port][2])) atol=1e-12
        elseif label == "correlated slope"
            L_port = d.correlation
            vals = BRM._rk_value_reader(rk, (L_port,))(u_pt)
            b1, b2 = rows.blocks[1], rows.blocks[2]
            ltau(b, k) = u_pt[only(b.log_scales[k].linear).coordinate]
            @test want_ls ≈ vcat(
                fill(ltau(b1, 1), 3),
                fill(ltau(b1, 2) + log(vals[L_port][1][2, 2]), 3),
                fill(ltau(b2, 1), 2),
                fill(ltau(b2, 2) + log(vals[L_port][2][2, 2]), 2)) atol=1e-12

            # Each record packs both columns before the next record starts.
            # The second term must see only the first column of each member.
            c = rk_centering_cells(rk; cross_terms=true)
            @test keys(c.cells) == (key,)
            @test isempty(c.skipped)
            @test c.design[key].effects == d.effects
            @test ReactiveKernelsPPL.coordinate_names(c.model.layout) ==
                  ReactiveKernelsPPL.coordinate_names(rk.model.layout)
            feature = c.design[key].cross_terms[2]
            @test c.design[key].cross_terms == (nothing, feature)
            @test c.cells[key].columns == ((;), (; centre_features=(feature,)))
            q = prepare_query(c.model, c.plan, (feature,))
            reads = ReactiveKernels.partition_footprint(q, zeros(length(names))).unconstrained
            @test reads !== :whole && intersect(d.effects, reads) == d.effects[[1, 2, 3, 7, 8]]
            contributions = Base.invokelatest(q, u_pt)
            @test length.(contributions) == [3, 2]
            for (m, block, range) in ((1, b1, 1:3), (2, b2, 7:8))
                expected = exp(ltau(block, 2)) * vals[L_port][m][2, 1] .* u_pt[d.effects[range]]
                @test contributions[m] ≈ expected atol=1e-12
            end
        elseif label == "known scale"
            @test want_ls ≈ fill(log(0.5), 5) atol=1e-12
        elseif label == "r2d2"
            # The first share of a two-way Stan simplex is logistic(√2 u).
            expected = map(rows.blocks) do b
                ls = only(b.log_scales)
                ref = u_pt[only(ls.linear).coordinate]
                odds = u_pt[only(ls.unit).coordinate]
                phi = u_pt[only(only(ls.simplex).coordinates)]
                ref + (odds - log1p(exp(-sqrt(2) * phi))) / 2
            end
            @test want_ls ≈ vcat(fill(expected[1], 3), fill(expected[2], 2)) atol=1e-12
        end
        q = Base.invokelatest(q_fn(prog.wants.from_model), u_pt, c_scalar)
        @test Base.invokelatest(q_fn(prog.wants.to_model), q, c_scalar) ≈ u_pt atol=1e-12
        plain_ld = Base.invokelatest(plain_fn, u_pt)
        @test Base.invokelatest(q_fn(prog.wants.log_density), q, c_scalar) ≈
            plain_ld - 0.35 * sum(want_ls) atol=1e-12
    end
end

@testset "top-level grouped HSGP coexists with record-member cells" begin
    mixed = @brm begin
        for e in records
            curves[e.id] ~ shift(e)
        end
        top ~ 0 + hsgp(t; k=3, c=1.5, by=g)
        y .~ Normal.(curves, 1)
        z .~ Normal.(top, 1)
    end
    records = [(; id=:a, unit=["u1", "u2", "u3", "u1"]),
               (; id=:b, unit=["u1", "u2", "u1", "u2"])]
    rk = RKBRMI(mixed((; records, y=[0.1, -0.2],
        t=collect(range(-1.0, 1.0; length=6)), g=repeat(["a", "b"], 3),
        z=[0.2, -0.1, 0.3, 0.0, -0.2, 0.1])))
    rows = adaptive_centering_cells(rk)
    chart = check_accounting(rk, rows; nskipped=0)
    @test length(chart.cells) == 2
    @test Set(d.family for d in values(chart.design)) == Set((:hsgp, :ranef))
    @test sum(length(d.rows) for d in values(chart.design)) == length(rows.cells)
end

# ---- Python/JAX verification of record-member chart cells ---------------------

const _BRM_JAX_MEMBER_CHARTED_DRIVER = raw"""
import importlib.util, json, math, sys
import numpy as np
import jax

def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module

m = load(sys.argv[1], "charted")
p = load(sys.argv[2], "plain")
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
exec(open(sys.argv[3]).read())  # DATA, POINTS, CHARTS

def enc(x):
    if isinstance(x, dict):
        return {str(k): enc(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [enc(v) for v in x]
    a = np.asarray(x)
    flat = [(v if math.isfinite(v) else repr(v)) for v in a.astype(np.float64).flatten(order="F").tolist()]
    return {"shape": list(a.shape), "data": flat, "dtype": str(a.dtype)}

def untranslated(u):
    pairs = u.items() if isinstance(u, dict) else ((x, "") for x in u)
    return sorted(str(k) for k, _ in pairs)

pm = m.prepare_data(**DATA)
pp = p.prepare_data(**DATA)
layout = m.parameters(pm) if hasattr(m, "parameters") else m.PARAMETERS
target = {c["name"]: float(c["target"]) for c in m.CELLS}
density = jax.jit(lambda q, c: m.log_density(q, c, **pm))
grad = jax.jit(jax.grad(lambda q, c: m.log_density(q, c, **pm)))

out = {
    "CELLS": [dict(c) for c in m.CELLS],
    "layout": {c["name"]: {"start": int(layout[c["name"]]["start"]),
                           "stop": int(layout[c["name"]]["stop"])}
               for c in m.CELLS},
    "DATA": [list(m.DATA), list(p.DATA)],
    "UNTRANSLATED": [untranslated(getattr(m, "UNTRANSLATED", {})),
                     untranslated(getattr(p, "UNTRANSLATED", {}))],
    "points": [],
}
for u in POINTS:
    u = jnp.asarray(u, dtype=jnp.float64)
    r = {
        "plain": float(p.log_density(u, **pp)),
        "at_target": float(m.log_density(u, target, **pm)),
        "endpoints": enc(m.endpoints(u, target, **pm)),
        "charts": [],
    }
    for chart in CHARTS:
        c = {k: jnp.asarray(v, dtype=jnp.float64) for k, v in chart.items()}
        q = m.from_model(u, c, **pm)
        back = m.to_model(q, c, **pm)
        direction = jnp.cos(jnp.arange(q.size, dtype=q.dtype) + 1) * jnp.minimum(1., jnp.abs(q))
        directional = (density(q + 1e-5 * direction, c) - density(q - 1e-5 * direction, c)) / 2e-5
        gval = grad(q, c)
        r["charts"].append({
            "q": enc(q),
            "to_model": enc(back),
            "roundtrip": enc(m.from_model(back, c, **pm)),
            "log_density": float(m.log_density(q, c, **pm)),
            "jit": float(density(q, c)),
            "grad": enc(gval),
            "directional": float(directional),
            "ad_directional": float(jnp.dot(gval, direction)),
            "endpoints": enc(m.endpoints(q, c, **pm)),
        })
    out["points"].append(r)
print("BRM_JAX_RESULT " + json.dumps(out))
"""

_py_member_chart(v::Real) = _py(Float64(v))
_py_member_chart(v::AbstractArray) = _py(Float64.(v))
_flat_member_endpoint(v::Real, n::Int) = fill(Float64(v), n)
_flat_member_endpoint(v::AbstractArray, n::Int) =
    length(v) == 1 ? fill(Float64(only(v)), n) : vec(Float64.(v))

function brm_jax_member_charted_run(charted, plain, data, points, charts)
    dir = haskey(ENV, "BRM_JAX_WORKDIR") ?
        mktempdir(mkpath(ENV["BRM_JAX_WORKDIR"]); cleanup=false) : mktempdir()
    charted_path = joinpath(dir, "charted.py")
    plain_path = joinpath(dir, "plain.py")
    write(charted_path, charted)
    write(plain_path, plain)
    inputs_path = joinpath(dir, "inputs.py")
    write(inputs_path, "DATA = $(_py(data))\n" *
        "POINTS = [" * join(("[" * join(map(_py, u), ", ") * "]" for u in points), ", ") * "]\n" *
        "CHARTS = [" * join(("{" * join(("$(repr(String(k))): $(_py_member_chart(v))" for (k, v) in chart), ", ") * "}"
                              for chart in charts), ", ") * "]\n")
    driver_path = joinpath(dir, "driver.py")
    write(driver_path, _BRM_JAX_MEMBER_CHARTED_DRIVER)
    errors_path = joinpath(dir, "stderr.txt")
    output = try
        read(pipeline(`$BRM_JAX_PYTHON $driver_path $charted_path $plain_path $inputs_path`;
            stderr=errors_path), String)
    catch e
        e isa ProcessFailedException || rethrow()
        error("the charted member module failed in Python (files in ", dir, "):\n",
            join(last(readlines(errors_path), 40), "\n"))
    end
    line = only(l for l in split(output, '\n') if startswith(l, "BRM_JAX_RESULT "))
    raw = JSON.parse(line[length("BRM_JAX_RESULT ")+1:end])
    merge(raw, Dict("points" => [Dict(k => _jax_decode(v) for (k, v) in r) for r in raw["points"]]))
end

function check_member_jax_chart(rk)
    rows = adaptive_centering_cells(rk)
    before = rkppl_source(rk)
    identity_before = BRM._brm_rk_binding_identity(rk, "member-jax-test")
    c = check_accounting(rk, rows; nskipped=0)
    @test rkppl_source(rk) == before
    @test BRM._brm_rk_binding_identity(rk, "member-jax-test") == identity_before
    plain = jax_source(rk.model, rk_bound_plan(rk))
    src = jax_source(c.model, c.plan; cells=c.cells)
    data = rk_bound_data(rk, src)
    @test data == rk_bound_data(rk, plain)
    names = String.(BRM._rk_layout_coordinate_names(rk))
    rng = Xoshiro(31 + length(names))
    pts = [0.25 .* randn(rng, length(names)), 0.25 .* randn(rng, length(names))]
    if any(r -> r.family === :hsgp, rows.cells)
        for r in rows.cells
            r.family === :hsgp || continue
            for h in r.scale.length_scales
                h.coordinate == 0 || (pts[2][h.coordinate] = 4.0)
            end
        end
    end
    charts = [
        Dict(String(k) => 0.0 for k in keys(c.cells)),
        Dict(String(k) => 0.35 for k in keys(c.cells)),
        Dict(String(k) => 1.0 for k in keys(c.cells)),
        Dict(String(k) => begin
            n = length(c.design[k].rows)
            if startswith(String(k), "curves_member_all.")
                collect(range(0.1, 0.9; length=n))
            else
                G = length(unique(rows.cells[r].level_index for r in c.design[k].rows))
                reshape(collect(range(0.1, 0.9; length=n)), G, n ÷ G)
            end
        end for k in keys(c.cells)),
    ]
    out = brm_jax_member_charted_run(src.text, plain.text, data, pts, charts)
    @test Set(cell["name"] for cell in out["CELLS"]) == Set(String.(keys(c.cells)))
    @test all(cell -> cell["level"] == 1 && cell["target"] == 0.0, out["CELLS"])
    for (k, d) in pairs(c.design)
        @test get(c.cells[k], :coupled, false) == (d.family === :hsgp)
    end
    @test out["DATA"][1] == out["DATA"][2]
    @test out["UNTRANSLATED"][1] == out["UNTRANSLATED"][2]
    for (key, d) in pairs(c.design)
        entry = out["layout"][String(key)]
        @test entry["stop"] - entry["start"] == length(d.rows)
    end
    plain_nat = prepare_query(rk.model, rk_bound_plan(rk), :sampler)
    native = ReactiveKernelsPPL._centering_cells(c.model, c.plan, c.cells;
        u0=nothing, on_error=nothing)
    rec_by_name = Dict(r.name => r for r in native.records)
    for (u, pr) in zip(pts, out["points"])
        nat_ld = Base.invokelatest(plain_nat, u)
        @test pr["plain"] ≈ nat_ld rtol=1e-12
        @test pr["at_target"] ≈ pr["plain"] rtol=1e-12
        nat_vals = Base.invokelatest(native.kernel, u)
        for (k, d) in pairs(c.design)
            rec = rec_by_name[k]
            n = length(d.rows)
            ks = String(k)
            nat_loc = rec.scalar_location ? fill(Float64(only(nat_vals[rec.location])), n) :
                collect(Float64, nat_vals[rec.location])
            nat_ls = rec.scalar_log_scale ? fill(Float64(only(nat_vals[rec.log_scale])), n) :
                collect(Float64, nat_vals[rec.log_scale])
            @test _flat_member_endpoint(pr["endpoints"][ks]["location"], n) ≈ nat_loc atol=1e-12
            @test _flat_member_endpoint(pr["endpoints"][ks]["log_scale"], n) ≈ nat_ls atol=1e-12
        end
        for (chart, cr) in zip(charts, pr["charts"])
            @test cr["to_model"] ≈ u rtol=1e-12 atol=1e-12
            @test cr["roundtrip"] ≈ cr["q"] rtol=1e-12 atol=1e-12
            for (k, d) in pairs(c.design)
                ks = String(k)
                n = length(d.rows)
                for field in ("location", "log_scale")
                    @test _flat_member_endpoint(cr["endpoints"][ks][field], n) ≈
                          _flat_member_endpoint(pr["endpoints"][ks][field], n) rtol=1e-12 atol=1e-12
                end
            end
            jac = sum(keys(c.cells)) do k
                n = length(c.design[k].rows)
                ls = _flat_member_endpoint(pr["endpoints"][String(k)]["log_scale"], n)
                cc = _flat_member_endpoint(chart[String(k)], n)
                sum((c.cells[k].target .- cc) .* ls)
            end
            @test cr["log_density"] ≈ pr["plain"] + jac rtol=1e-10
            @test cr["jit"] ≈ cr["log_density"] rtol=1e-12
            @test all(isfinite, cr["grad"])
            @test cr["ad_directional"] ≈ cr["directional"] rtol=1e-5 atol=1e-5
        end
    end
end

@testset "record-member charts in Python/JAX" begin
    @test pkgversion(ReactiveKernels) >= v"0.2.73"
    @test pkgversion(ReactiveKernelsPPL) >= v"0.2.52"
    if brm_jax_require_python()
        records_shift = [(; id=:a, unit=["u1", "u2", "u3", "u1"]),
                         (; id=:b, unit=["u1", "u2", "u1", "u2"])]
        records_slope = [(; id=:a, unit=["u1", "u2", "u3", "u1", "u2", "u3"],
                          x=[-1.0, 0.0, 1.0, 0.5, -0.5, 2.0]),
                         (; id=:b, unit=["v1", "v2", "v1", "v2"],
                          x=[-0.8, 0.4, 1.2, -0.4])]
        records_hsgp = [(; id=:a, k=3, time=collect(range(0.0, 2.0; length=6)),
                          unit=repeat(["u1", "u2", "u3"], 2)),
                        (; id=:b, k=3, time=collect(range(-2.0, 2.0; length=8)),
                          unit=repeat(["v1", "v2"], 4))]
        mixed_model = @brm begin
            for e in records
                curves[e.id] ~ shift(e)
            end
            top ~ 0 + hsgp(t; k=3, c=1.5, by=g)
            y .~ Normal.(curves, 1)
            z .~ Normal.(top, 1)
        end
        @testset "$label" for (label, rk) in (
                ("shift", RKBRMI(shifts((; records=records_shift, y=[0.1, -0.2])))),
                ("uncorr_slope", RKBRMI(member_uncorr_slopes((; records=records_slope, y=[0.2, -0.1])))),
                ("student_t", RKBRMI(member_student_t((; records=records_shift, y=[0.1, -0.2])))),
                ("known_sd", RKBRMI(member_known_sd((; records=records_shift, y=[0.1, -0.2])))),
                ("bounded_sd", RKBRMI(member_bounded_sd((; records=records_shift, y=[0.1, -0.2])))),
                ("corr_zero_loc", RKBRMI(member_corr_zero_loc((; records=records_slope, y=[0.2, -0.1])))),
                ("joined", RKBRMI(member_joined((; records=records_joined, y=[0.1, -0.2])))),
                ("ungrouped_hsgp", RKBRMI(ungrouped_trends((; records=records_hsgp, y=[0.3, -0.2])))),
                ("grouped_hsgp", RKBRMI(simple_grouped_trends((; records=records_hsgp, y=[0.3, -0.2])))),
                ("combined_trends", RKBRMI(trends((; records=records_hsgp, y=[0.3, -0.2])))),
                ("mixed", RKBRMI(mixed_model((; records=records_shift, y=[0.1, -0.2],
                    t=collect(range(-1.0, 1.0; length=6)), g=repeat(["a", "b"], 3),
                    z=[0.2, -0.1, 0.3, 0.0, -0.2, 0.1])))))
            check_member_jax_chart(rk)
        end

        # R2D2 needs a sampled scale in the population slope's dotted law
        # (ReactiveKernelsPPL 0.2.40) and packed matrix chart endpoints (0.2.41).
        if pkgversion(ReactiveKernelsPPL) >= v"0.2.41"
            @testset "r2d2" begin
                rk = RKBRMI(member_r2d2((; records=records_slope, y=[0.2, -0.1])))
                check_member_jax_chart(rk)
            end
        end

        # Both RK 0.1 JAX gaps (`plate-hcat-drops-c3addaf7` and
        # `plate-stack-padd-e2535de5`) are fixed on ReactiveKernels 0.2.
        @testset "correlated member slopes and varying-k HSGP in Python/JAX" begin
            @testset "corr_slopes" begin
                rk_corr = RKBRMI(member_slopes((; records=records_slope, y=[0.2, -0.1])))
                check_member_jax_chart(rk_corr)
            end
            @testset "ungrouped_hsgp_vary_k" begin
                records_vary_k = [(; id=:a, k=3, time=collect(range(0.0, 2.0; length=6))),
                                  (; id=:b, k=4, time=collect(range(-2.0, 2.0; length=8)))]
                rk_vary = RKBRMI(ungrouped_trends((; records=records_vary_k, y=[0.3, -0.2])))
                check_member_jax_chart(rk_vary)
            end
            # A grouped term draws a level by basis matrix per record, so here
            # both the rows ([3, 2]) and the columns ([3, 4]) differ.
            @testset "grouped_hsgp_vary_k" begin
                records_vary_k = [(; id=:a, k=3, time=collect(range(0.0, 2.0; length=6)),
                                    unit=repeat(["u1", "u2", "u3"], 2)),
                                  (; id=:b, k=4, time=collect(range(-2.0, 2.0; length=8)),
                                    unit=repeat(["v1", "v2"], 4))]
                rk_vary = RKBRMI(simple_grouped_trends((; records=records_vary_k, y=[0.3, -0.2])))
                check_member_jax_chart(rk_vary)
            end
        end
    end
end

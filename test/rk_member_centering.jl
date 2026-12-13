# A single plate program can have a different basis, level table and set of
# scale coordinates at every position. Compare the rows to the sampled names,
# the spectral scales in the bound program, native chart maps, and WarmupHMC's
# `_centering_cells` accessor.
using Test
using BayesianRegressionModels, ReactiveKernels, ReactiveKernelsPPL, Random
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
        want_pop_ls = reduce(vcat, (BRM.brm_centering_log_scale(sc[d_pop.spectral_scale][i])
            for i in eachindex(records)))
        want_dev_ls = reduce(vcat, (repeat(BRM.brm_centering_log_scale(sc[d_dev.spectral_scale][i]),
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

    # Case 3: Student-t random intercept (per-level mixing weights, ragged G = [3, 2]).
    rk_student = RKBRMI(member_student_t((; records=records_shift, y=[0.1, -0.2])))
    rows_student = adaptive_centering_cells(rk_student)
    @test length(rows_student.cells) == 5

    # Case 4: known constant scale across members (literal log_scale endpoint).
    rk_known = RKBRMI(member_known_sd((; records=records_shift, y=[0.1, -0.2])))
    rows_known = adaptive_centering_cells(rk_known)
    @test length(rows_known.cells) == 5

    for (label, rk, rows, expected_k) in (
            ("shift", rk_shift, rows_shift, 1),
            ("correlated slope", rk_slope, rows_slope, 2),
            ("student-t", rk_student, rows_student, 1),
            ("known scale", rk_known, rows_known, 1))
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
        end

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
        elseif label == "known scale"
            @test want_ls ≈ fill(log(0.5), 5) atol=1e-12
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

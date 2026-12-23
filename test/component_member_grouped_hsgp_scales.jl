module ComponentMemberGroupedHSGPScalesTest
# A record member's grouped HSGP, `hsgp(record.x; by = record.g)`, whose length
# scale and amplitude are the member's own computed values:
# `length_scale(f, hsgp(record.x)) = exp(w)` with `w ~ Normal(0, 1)` declared
# in the member, written inline or through a named local (`rho = exp(w)`), and
# with one operand read by both scales.
#
# The emitted grouped block reads those values freely from the member that
# calls it. RKBRMI construction failed with `array plate column reads unknown
# name w` (or `rho`) until ReactiveKernelsPPL 0.1.420 resolved a nested
# submodel's free names in the calls around it (RKPPL snag
# `nested-submodel-405c01f0`; BRM todo `0sn6ibx`). An ungrouped member and a
# top-level grouped term already built.
#
# The members are ragged: three modes over three levels (9 weights) and four
# modes over two levels (8 weights). Each case is checked against a plain-Julia
# oracle of the same model: the full normalized density and its native reverse
# gradient at nontrivial points, each member's spectral scales and returned
# curve, and the exact packed coordinate order. Changing one member's scale
# coordinate changes only that member's scales and curve. The centering chart
# couples all 17 weights in one cell whose log scales follow each member's
# spectral scales (BRM todo `1urky5s`). Toy data only.
# RUN: julia --project=test test/component_member_grouped_hsgp_scales.jl
include(joinpath(@__DIR__, "rk_consumer_support.jl"))
using Random

# The reported model: a computed length scale and a fixed amplitude.
@brm function fixed_amplitude(record)
    w ~ Normal(0, 1)
    f ~ 0 + hsgp(record.x; k=record.k, c=1.5, by=record.g)
    sd(f, hsgp(record.x)) = 1.0
    length_scale(f, hsgp(record.x)) = exp(w)
    return sum(f)
end

# Both scales computed inline.
@brm function inline_scales(record)
    w ~ Normal(0, 1)
    v ~ Normal(0, 1)
    f ~ 0 + hsgp(record.x; k=record.k, c=1.5, by=record.g)
    sd(f, hsgp(record.x)) = exp(v)
    length_scale(f, hsgp(record.x)) = exp(w)
    return sum(f)
end

# Both scales named. The names are the block's own local names, so the block
# must keep its locals apart from the member values it reads.
@brm function named_scales(record)
    w ~ Normal(0, 1)
    v ~ Normal(0, 1)
    rho = exp(w)
    sigma = exp(v)
    f ~ 0 + hsgp(record.x; k=record.k, c=1.5, by=record.g)
    sd(f, hsgp(record.x)) = sigma
    length_scale(f, hsgp(record.x)) = rho
    return sum(f)
end

# One operand read by both scales.
@brm function shared_operand(record)
    w ~ Normal(0, 1)
    v ~ Normal(0, 1)
    f ~ 0 + hsgp(record.x; k=record.k, c=1.5, by=record.g)
    sd(f, hsgp(record.x)) = exp(v)
    length_scale(f, hsgp(record.x)) = exp(w + v)
    return sum(f)
end

collection(component) = brm(quote
    for record in records
        curves[record.id] ~ $component(record)
    end
    y .~ Normal.(curves, 1.0)
end; mod=@__MODULE__)

const RECORDS = [
    (; id=:a, k=3, x=collect(0.0:5.0), g=repeat(["a", "b", "c"], 2)),
    (; id=:b, k=4, x=collect(0.0:7.0), g=repeat(["d", "e"], 4)),
]
const Y = [0.7, -1.3]
const MEMBER = "curves_member_all"
const TERM = MEMBER * ".hsgp_record_x"

# The member's HSGP basis on its own axis: center and half-width from the axis
# (boundary factor `c`), basis function `m`'s frequency and its value per row.
function oracle_basis(x, k; c=1.5)
    center = sum(x) / length(x)
    width = c * maximum(abs.(x .- center))
    omega = [m * pi / (2 * width) for m in 1:k]
    PHI = [sin(omega[m] * (xi - center + width)) / sqrt(width) for xi in x, m in 1:k]
    PHI, omega
end

# The square root of the exponentiated-quadratic spectral density at each
# frequency, for amplitude `sigma` and length scale `rho` (one axis).
oracle_spectral(sigma, rho, omega) =
    sigma .* sqrt(rho * sqrt(2pi)) .* exp.(-0.25 .* rho^2 .* omega .^ 2)

# The packed coordinates in their expected order: the members' scalars, then
# each member's standardized weights, member by member, modes outer and levels
# inner (9 + 8).
function expected_names(computed_amplitude)
    names = [Symbol(MEMBER, ".w.", m) for m in eachindex(RECORDS)]
    computed_amplitude && append!(names, [Symbol(MEMBER, ".v.", m) for m in eachindex(RECORDS)])
    for (m, record) in enumerate(RECORDS)
        levels = length(unique(record.g))
        append!(names, [Symbol(TERM, ".z.", m, ".", l, ".", b)
            for b in 1:record.k for l in 1:levels])
    end
    names
end

# Each member's scales, spectral scales and curve, and the full log density.
# `scales(w, v)` is the case's `(length_scale, amplitude)`; `v` is `nothing`
# when the case declares no amplitude coordinate.
function oracle(u, names, scales, computed_amplitude)
    at(name) = u[coordinate(names, Symbol(name))]
    total = 0.0
    members = map(enumerate(RECORDS)) do (m, record)
        w = at("$MEMBER.w.$m")
        total += logpdf(Normal(0, 1), w)
        v = nothing
        if computed_amplitude
            v = at("$MEMBER.v.$m")
            total += logpdf(Normal(0, 1), v)
        end
        rho, sigma = scales(w, v)
        PHI, omega = oracle_basis(record.x, record.k)
        S = oracle_spectral(sigma, rho, omega)
        levels = unique(record.g)
        Z = [at("$TERM.z.$m.$l.$b") for l in eachindex(levels), b in 1:record.k]
        total += sum(logpdf.(Normal(0, 1), Z))
        group = [findfirst(==(g), levels) for g in record.g]
        f = [sum(PHI[i, b] * Z[group[i], b] * S[b] for b in 1:record.k)
             for i in eachindex(record.x)]
        (; rho, sigma, spectral=S, curve=sum(f))
    end
    total += sum(logpdf(Normal(members[m].curve, 1.0), Y[m]) for m in eachindex(RECORDS))
    (; total, members)
end

# The block's own spectral scales and the returned curves at the points `U`.
spectral_values(rk, U) =
    only(rk_draw_values(rk, U, (Symbol(TERM, ".spectral_scale"),)))
curve_values(rk, U) = only(rk_draw_values(rk, U, (:curves,)))

# One coupled centering chart covers all 9 + 8 standardized weights in packed
# member, mode, level order (`rk_centering_cells`). Its log scales are each
# member's oracle spectral scales, repeated over that member's levels, and its
# maps and density agree with the oracle at a chart fraction of 0.35.
function check_centering(rk, names, points, scales, computed_amplitude)
    members(x) = oracle(x, names, scales, computed_amplitude).members
    expected_log_scales(x) = reduce(vcat,
        (repeat(BRM.brm_centering_log_scale.(member.spectral);
                inner=length(unique(RECORDS[m].g)))
         for (m, member) in enumerate(members(x))))
    c = rk_centering_cells(rk)
    @test isempty(c.skipped)
    key = only(keys(c.cells))
    d = c.design[key]
    @test d.family === :hsgp && d.term === Symbol(TERM)
    @test c.cells[key].coupled && c.cells[key].target == c.cells[key].location == 0
    @test names[d.effects] == expected_names(computed_amplitude)[end-16:end]
    @test length(d.rows) == 17 && all(isnothing, d.rows)
    prog = ReactiveKernelsPPL._chart_program(c.model, c.plan, c.cells)
    query(want) = ReactiveKernelsPPL._chart_query(prog, c.plan, want)
    endpoints = query(prog.wants.endpoints)
    to_model = query(prog.wants.to_model)
    from_model = query(prog.wants.from_model)
    density = query(prog.wants.log_density)
    alpha = 0.35
    chart = NamedTuple{(key,)}((alpha,))
    log_scales(x) = vec(Base.invokelatest(endpoints, x, chart)[key][:log_scale])
    for x in points
        ls = log_scales(x)
        @test ls ≈ expected_log_scales(x) atol=1e-12
        u = Base.invokelatest(to_model, x, chart)
        @test u[d.effects] ≈ x[d.effects] .* exp.(-alpha .* ls) rtol=1e-12
        @test Base.invokelatest(from_model, u, chart) ≈ x atol=1e-12
        @test Base.invokelatest(density, x, chart) ≈
            oracle(u, names, scales, computed_amplitude).total - alpha * sum(ls) atol=1e-10
    end
    # Moving one member's length-scale coordinate moves only its own 9 or 8
    # log scales.
    x = first(points)
    before = log_scales(x)
    spans = (1:9, 10:17)
    for m in eachindex(RECORDS)
        moved = copy(x)
        moved[coordinate(names, Symbol(MEMBER, ".w.", m))] += 0.4
        after = log_scales(moved)
        @test after[spans[m]] != before[spans[m]]
        @test after[spans[3 - m]] == before[spans[3 - m]]
        @test after ≈ expected_log_scales(moved) atol=1e-12
    end
end

const CASES = (
    ("computed length scale, fixed amplitude", fixed_amplitude, false,
        (w, _) -> (exp(w), 1.0)),
    ("inline length scale and amplitude", inline_scales, true, (w, v) -> (exp(w), exp(v))),
    ("named length scale and amplitude", named_scales, true, (w, v) -> (exp(w), exp(v))),
    ("one operand in both scales", shared_operand, true, (w, v) -> (exp(w + v), exp(v))),
)

for (label, component, computed_amplitude, scales) in CASES
    @stestset "grouped member HSGP scales: $label" begin
        brmi = collection(component)((; records=RECORDS, y=Y))
        rk, problem = consumer_problem(brmi)
        names = coordinate_names(rk.model.layout)
        @test names == expected_names(computed_amplitude)
        n = length(names)
        @test n == 2 * (1 + computed_amplitude) + 9 + 8
        density(u) = oracle(u, names, scales, computed_amplitude).total
        points = (collect(range(-0.6, 0.5; length=n)), 0.4 .* randn(Xoshiro(20261213), n))
        for u in points
            check_consumer_point(problem, u, density)
            expected = oracle(u, names, scales, computed_amplitude).members
            U = reshape(u, :, 1)
            spectral = only(spectral_values(rk, U))
            curves = only(curve_values(rk, U))
            for m in eachindex(RECORDS)
                @test length(spectral[m]) == RECORDS[m].k
                @test spectral[m] ≈ expected[m].spectral rtol=1e-12
                @test curves[m] ≈ expected[m].curve rtol=1e-12 atol=1e-14
            end
        end
        # Each member's scales are its own: moving one member's length scale
        # (and amplitude) coordinate leaves the other member's values unchanged.
        u = first(points)
        before_spectral = only(spectral_values(rk, reshape(u, :, 1)))
        before_curves = only(curve_values(rk, reshape(u, :, 1)))
        scalars = computed_amplitude ? ("w", "v") : ("w",)
        for m in eachindex(RECORDS), scalar in scalars
            moved = copy(u)
            moved[coordinate(names, Symbol(MEMBER, ".", scalar, ".", m))] += 0.4
            after_spectral = only(spectral_values(rk, reshape(moved, :, 1)))
            after_curves = only(curve_values(rk, reshape(moved, :, 1)))
            other = 3 - m
            @test after_spectral[m] != before_spectral[m]
            @test after_curves[m] != before_curves[m]
            @test isequal(after_spectral[other], before_spectral[other])
            @test isequal(after_curves[other], before_curves[other])
            expected = oracle(moved, names, scales, computed_amplitude).members
            @test after_spectral[m] ≈ expected[m].spectral rtol=1e-12
            @test after_curves[m] ≈ expected[m].curve rtol=1e-12 atol=1e-14
        end
        check_centering(rk, names, points, scales, computed_amplitude)
    end
end

end

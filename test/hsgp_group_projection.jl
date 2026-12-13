# Joint indicator-space projection, including an unbalanced two-way table.
using Test, LinearAlgebra, Random, Serialization
using BayesianRegressionModels, Distributions, StanBlocks
using ReactiveKernels, ReactiveKernelsPPL, Enzyme, LogDensityProblems
using DifferentiationInterface: AutoEnzyme
const BRM = BayesianRegressionModels
const BS = StanBlocks.BridgeStan
include("rk_source_roundtrip.jl")

const TABLE = let
    pairs = [(c, t) for c in 1:6 for t in 1:5 if (c + 2t) % 5 != 0]
    cell = ["cell-$(c)" for (c, t) in pairs]
    year = [t for (c, t) in pairs]
    east = [sin(c) for (c, t) in pairs]
    north = [cos(0.7c) for (c, t) in pairs]
    time = (year .- 3) ./ 3
    (; cell, year, east, north, time, y=sin.(1.0:length(pairs)))
end

function check_margins(PHI, groups; atol=1e-9)
    for group in groups, level in unique(group)
        @test maximum(abs, sum(PHI[group .== level, :]; dims=1)) < atol
    end
end

@testset "joint least squares, independently checked against a small dense oracle" begin
    rng = Xoshiro(9)
    n = length(TABLE.cell)
    raw = randn(rng, n, 7)
    for factors in ((TABLE.year,), (TABLE.year, TABLE.cell),
                    (TABLE.year, TABLE.cell, TABLE.year),
                    (TABLE.year, TABLE.cell, repeat([:a, :b, :c], 8)),
                    (repeat([1, 2], 12), repeat(["a", "b", "c", "d"], 6)))
        original = deepcopy((raw, factors))
        fit = BRM.brm_hsgp_group_projection_fit(raw, factors)
        projected = BRM._brm_hsgp_apply_group_projection(fit, raw, factors)
        # Only the tiny test oracle forms the indicator matrix.
        Z = hcat([Float64.(g .== level) for g in factors for level in unique(g)]...)
        @test projected ≈ raw - Z * pinv(Z) * raw atol=1e-9
        check_margins(projected, factors)
        @test isequal((raw, factors), original)
        weights = randn(rng, 7)
        @test projected * weights ≈ (I - Z * pinv(Z)) * raw * weights atol=1e-9
        subset = [n, 3, 1, 7]
        @test BRM._brm_hsgp_apply_group_projection(fit, raw[subset, :],
            map(g -> g[subset], factors)) ≈ projected[subset, :] atol=1e-12
    end
    fit = BRM.brm_hsgp_group_projection_fit(raw, (TABLE.year, TABLE.cell))
    @test_throws Exception BRM._brm_hsgp_apply_group_projection(fit, raw,
        (fill(99, n), TABLE.cell))
    @test_throws "at least one fitted row" BRM.brm_hsgp_group_projection_fit(
        zeros(0, 2), (Int[],))
    @test_throws "complete and aligned" BRM.brm_hsgp_group_projection_fit(
        raw, (fill(missing, n),))
end

@testset "unsupported group-projection combinations fail explicitly" begin
    by_model = @brm begin
        mu ~ 1 + hsgp(time; k=4, by=cell, orthogonal_to=(year, cell))
        y .~ Normal.(mu, 1)
    end
    anchor_model = @brm begin
        mu ~ 1 + hsgp(time; k=4, anchor=0.0, orthogonal_to=(year, cell))
        y .~ Normal.(mu, 1)
    end
    for backend in (RKBRMI, SBBRMI)
        @test_throws "cannot yet be combined" backend(by_model(TABLE))
        @test_throws "anchor" backend(anchor_model(TABLE))
    end
end

grouped = @brm begin
    mu ~ 1 + hsgp(east, north, time; k=(3, 2, 3), iso=false,
        domain=((-2.0, 2.0), (-2.0, 2.0), (-1.0, 1.0)),
        orthogonal_to=(:intercept, year, cell))
    y .~ Normal.(mu, 1)
end
gathered = @brm begin
    mu ~ 1 + (change = hsgp(east, north, time; k=(3, 2, 3), iso=false,
        domain=((-2.0, 2.0), (-2.0, 2.0), (-1.0, 1.0)),
        orthogonal_to=(year, cell)))[position]
    y .~ Normal.(mu, 1)
end
single = @brm begin
    mu ~ 1 + hsgp(time; k=4, orthogonal_to=year)
    y .~ Normal.(mu, 1)
end
masked = @brm begin
    mu ~ 1 + hsgp(east, north; k=(3, 3), rows=keep, orthogonal_to=(year, cell))
    y .~ Normal.(mu, 1)
end

basis(sb) = sb.data[only(k for k in keys(sb.data) if startswith(string(k), "PHI_hsgp"))]
rows_of(data, rows) = map(v -> v[rows], data)
function value_at(rk, draw, name)
    inputs = rk_bound_data(rk)
    q = ReactiveKernels.prepare(rk.model.spec; bound=inputs,
        have=(:unconstrained, keys(inputs)...), want=(name,))
    Base.invokelatest(q, draw)
end

@testset "backend basis, frozen subset and fresh projection" begin
    for model in (grouped, single)
        sb = SBBRMI(model(TABLE); mod=@__MODULE__)
        factors = model === single ? (TABLE.year,) : (TABLE.year, TABLE.cell)
        check_margins(basis(sb), factors)
        subset = [24, 3, 9, 4, 5, 12, 18, 2]
        replay = reprocess(sb, rows_of(TABLE, subset))
        @test basis(replay) ≈ basis(sb)[subset, :] atol=1e-12
        fresh = reprocess(sb, rows_of(TABLE, subset); freeze_constants=false)
        check_margins(basis(fresh), map(g -> g[subset], factors))
        text = brm_description_markdown(brm_description(brm_descriptor(sb)))
        @test occursin("joint span", text)
    end
    keep = [i % 3 != 0 for i in eachindex(TABLE.year)]
    data = merge(TABLE, (; keep))
    sb = SBBRMI(masked(data); mod=@__MODULE__)
    @test all(iszero, basis(sb)[.!keep, :])
    check_margins(basis(sb)[keep, :], (TABLE.year[keep], TABLE.cell[keep]))
end

@testset "RK fitted state and named field gathers" begin
    rk = check_rk_source_roundtrip(RKBRMI(grouped(TABLE)))
    saved = brm_fitted_state(rk)
    io = IOBuffer(); serialize(io, saved); seekstart(io)
    saved = deserialize(io)
    subset = [24, 3, 9, 4, 5, 12, 18, 2]
    replay = RKBRMI(grouped(rows_of(TABLE, subset)), saved)
    n = length(coordinate_names(rk.model.layout))
    for draw in (zeros(n), 0.2randn(Xoshiro(17), n))
        @test value_at(replay, draw, :mu) ≈ value_at(rk, draw, :mu)[subset] atol=1e-11
    end
    bad = merge(rows_of(TABLE, subset), (; year=fill(99, length(subset))))
    # RK prepares its data-only graph when a query is requested, not while
    # the replay object is constructed. Exercise the prediction itself.
    @test_throws "group label" value_at(RKBRMI(grouped(bad), saved), zeros(n), :mu)
    position = [1, 4, 4, 7, 12, 24, 1]
    data = merge(TABLE, (; position, y=zeros(length(position))))
    rg = check_rk_source_roundtrip(RKBRMI(gathered(data)))
    sb = SBBRMI(gathered(data); mod=@__MODULE__)
    check_margins(basis(sb), (TABLE.year, TABLE.cell))
    @test size(basis(sb), 1) == length(TABLE.cell)
    @test occursin("brm_hsgp_group_projection_fit", rkppl_source(rg))
end

@testset "projection descriptions distinguish literal choices from factor names" begin
    factor_intercept = @brm begin
        mu ~ 1 + hsgp(time; k=4, orthogonal_to=intercept)
        y .~ Normal.(mu, 1)
    end
    literal_intercept = @brm begin
        mu ~ 1 + hsgp(time; k=4, orthogonal_to=:intercept)
        y .~ Normal.(mu, 1)
    end
    factor_linear = @brm begin
        mu ~ 1 + hsgp(time; k=4, orthogonal_to=linear)
        y .~ Normal.(mu, 1)
    end
    literal_linear = @brm begin
        mu ~ 1 + hsgp(time; k=4, orthogonal_to=:linear)
        y .~ Normal.(mu, 1)
    end
    data = merge(TABLE, (; intercept=TABLE.year, linear=TABLE.cell))
    for model in (factor_intercept, factor_linear)
        text = brm_description_markdown(brm_description(brm_descriptor(model, data; mod=@__MODULE__)))
        @test occursin("joint span", text)
    end
    for (model, span) in ((literal_intercept, "I-P_{1}"), (literal_linear, "I-P_{[1,x]}"))
        text = brm_description_markdown(brm_description(brm_descriptor(model, data; mod=@__MODULE__)))
        @test occursin(span, text)
        @test !occursin("joint span", text)
    end
end

@testset "native RK and Stan density and gradients" begin
    if get(ENV, "BRM_GROUP_PROJECTION_RUNTIME", "1") == "1"
        position = [1, 4, 4, 7, 12, 24, 1]
        keep = [i % 3 != 0 for i in eachindex(TABLE.year)]
        for (tag, model, data) in (("plain", grouped, TABLE),
                ("gather", gathered, merge(TABLE, (; position, y=zeros(length(position))))),
                ("masked", masked, merge(TABLE, (; keep))))
            m = model(data)
            rk, sb = RKBRMI(m), SBBRMI(m; mod=@__MODULE__)
            path = joinpath(mkpath(joinpath(tempdir(), "brm-group-projection")), tag * ".stan")
            stan = StanBlocks.stan_instantiate(sb; path)
            transport = brm_coordinate_transport(rk, sb, BS.param_unc_names(stan.model))
            problem = rk_logdensity_problem(rk; ad_backend=AutoEnzyme(; mode=Enzyme.Reverse))
            for u in (zeros(length(transport)), 0.2randn(Xoshiro(13), length(transport)))
                value, gradient = LogDensityProblems.logdensity_and_gradient(problem, u)
                @test isfinite(value) && all(isfinite, gradient)
                su = brm_rk_point_to_stan(transport, u)
                sg = similar(su)
                sv, _ = BS.log_density_gradient!(stan.model, su, sg; propto=false, jacobian=true)
                @test value ≈ brm_stan_logdensity_to_rk(transport, u, sv) atol=1e-9 rtol=1e-11
                @test gradient ≈ brm_stan_gradient_to_rk(transport, u, sg) atol=1e-9 rtol=1e-9
            end
        end
    end
end

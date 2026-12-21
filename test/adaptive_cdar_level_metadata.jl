using Test, BayesianRegressionModels, LinearAlgebra, Statistics
using StanBlocks, ReactiveKernels, ReactiveKernelsPPL

const BRM = BayesianRegressionModels
const DATA = (;
    t=[1, 1, 2, 2, 3], g=["a", "b", "a", "b", "a"],
    x=[-1.0, 2.0, 1.0, 4.0, 6.0], f=["u", "v", "u", "u", "v"],
    C=[1.0 0.4; 0.4 2.0], y=[0.1, 0.2, -0.3, 0.4, 0.1])
const BUILDER = @brm DATA begin
    mu ~ 1 + x + factor(f) + rw(t) + cdar(t; by=g, cor=C)
    y .~ Normal.(mu, 1)
end

@testset "cdar level metadata and predictor projections agree across backends" begin
    sb = SBBRMI(BUILDER; mod=@__MODULE__)
    problem = Base.invokelatest(StanBlocks.stan_instantiate, sb.model)
    snames = StanBlocks.BridgeStan.param_unc_names(problem.model)
    rk = RKBRMI(BUILDER)
    rnames = BRM._rk_layout_coordinate_names(rk)
    sterms = BRM._adaptive_cdar_level_terms(sb, snames,
        BRM._adaptive_cdar_centering_blocks(sb, snames))
    rterms = BRM._adaptive_cdar_level_terms(rk, rnames,
        BRM._rk_adaptive_cdar_blocks(rk, rnames))
    @test length(sterms) == length(rterms) == 1
    for (model, names, terms) in ((sb, snames, sterms), (rk, rnames, rterms))
        term = only(terms)
        @test term.group === :g
        @test term.row_groups == [1, 2, 1, 2, 1]
        @test term.row_steps == DATA.t
        @test term.block.factor ≈ Matrix(cholesky(Symmetric(DATA.C)).L)
        walks = BRM._adaptive_cell_walks(model, names)
        cols = only(BRM._adaptive_cdar_columns(model, names, terms, walks))
        loc = BRM._adaptive_cdar_group_means(cols.groups, cols.n_groups,
            cols.numeric, cols.categorical, cols.walks)
        population = if model isa RKBRMI
            (; pos, transforms) = BRM._rk_adaptive_layout(model, names)
            BRM._rk_adaptive_population(model, pos, transforms)
        else
            d = brm_descriptor(model)
            Dict((:mu, label) => BRM._adaptive_population_coordinate(d, :mu, label, names)
                 for label in (:Intercept, :x))
        end
        for g in 1:2
            factors = Dict(j => w for (j, w, s) in loc.factors[1, g] if s == 0)
            @test factors[population[(:mu, :Intercept)]] ≈ 1
            @test factors[population[(:mu, :x)]] ≈ mean(DATA.x[term.row_groups .== g])
            # A zero-start rw has increments z1,z2: t=1 reads neither,
            # t=2 reads z1, t=3 reads both. Projection is the mean of those
            # independent row reads, preserving the owning adaptive block.
            weights = Dict(step => weight for (_, step, weight) in loc.walks[1, g])
            @test weights[1] ≈ (g == 1 ? 2/3 : 1/2)
            @test get(weights, 2, 0.0) ≈ (g == 1 ? 1/3 : 0.0)
            @test all(owner === only(walks).block for (owner, _, _) in loc.walks[1, g])
        end
    end
    b = only(sterms).block
    @test_throws ArgumentError BRM._adaptive_cdar_level_term(b, :g, [0], [1])
    @test_throws ArgumentError BRM._adaptive_cdar_level_term(b, :g, [1], [4])
    @test_throws DimensionMismatch BRM._adaptive_cdar_level_term(b, :g, [1, 2], [1])
end

using Test, BayesianRegressionModels, WarmupHMC, LinearAlgebra, Serialization

const BRM = BayesianRegressionModels
const EXT = Base.get_extension(BRM, :BayesianRegressionModelsWarmupHMCExt)

@testset "cdar fixed-map protocol and stationary chain inputs" begin
    path = BRM._CDARAdaptiveCenteringBlock(:mu, :path, 1, 2, [3, 4],
        1, 0.0, Inf, 2, 0.0, 1.0, [1.0], nothing)
    ranef = BRM.RanefBlock(:group, :rk_ranef_scalar, :g, nothing, nothing,
        ["a", "b", "c"], 1, 3, :z, true, false)
    group = BRM.AdaptiveCenteringBlock(ranef, 0.0, reshape([5, 6, 7], 1, 3),
        Int[], [8])
    location = BRM._CDARFixedLocation([9], [0], ones(1, 1), [1], [1], ones(1, 1))
    frame = BRM._CDARFixedFrame([path], (group,), [location])
    map = EXT._BRMCDARFixedMap(frame)
    x = [0.2, 0.7, -0.3, 0.8, 0.25, -0.4, 0.5, -0.2, 0.6]
    jac, y = map(x)
    invjac, back = WarmupHMC.InverseFunctions.inverse(map)(y)
    @test back ≈ x atol=1e-14
    @test jac ≈ -invjac atol=1e-14
    @test WarmupHMC.reparam_controls(map) == WarmupHMC.reparam_controls(deepcopy(map))
    saved = WarmupHMC.reparam_controls(map)
    io = IOBuffer()
    serialize(io, saved)
    seekstart(io)
    @test isequal(deserialize(io), saved)
    snapshot = WarmupHMC.snapshot_reparametrization(map)
    saved.frame.paths[1].effects[1] = 100
    @test frame.paths[1].effects == [3, 4]
    frame.locations[1].weights[1, 1] = 2
    @test !isequal(WarmupHMC.reparam_controls(map), WarmupHMC.reparam_controls(snapshot))
    frame.locations[1].weights[1, 1] = 1
    @test isequal(WarmupHMC.reparam_controls(map), WarmupHMC.reparam_controls(snapshot))

    # Compare independently with the conditional stationary AR prior. Here
    # x[1] is log innovation SD, not log marginal SD.
    rho = 1 / (1 + exp(-x[2]))
    marginal_sd = exp(x[1]) / sqrt(1 - rho^2)
    stage = EXT._CDARLevelChainStage(frame, 1, 1)(x)
    mean_level = x[9] + exp(x[8]) * x[5] / sqrt(3)
    @test stage.offset ≈ mean_level
    @test stage.coefficient ≈ rho
    @test exp.(stage.log_scale) ≈ [marginal_sd, exp(x[1])]
    marginal = BRM._CDARMarginalCoordinates(x, frame.paths)
    @test marginal[1] ≈ log(marginal_sd)
    @test marginal[2:end] == x[2:end]
    @test length(EXT._cdar_level_chains(frame, [6, 7])) == 1
    @test_throws r"rewritten by adaptive cells" EXT._cdar_level_chains(frame, [5, 6, 7])
    @test_throws r"rewritten by adaptive cells" EXT._cdar_level_chains(frame, [9])

    # The common coordinate remains untouched while all contrast dimensions
    # remain available to native scalar adaptation.
    contrast = BRM._adaptive_cdar_contrast_block(group)
    @test contrast.effects == reshape([6, 7], 1, 2)
    @test contrast.target_c == 0
    @test contrast.ranef.n_groups == 2
    @test contrast.log_scales == group.log_scales
    @test contrast.effects !== group.effects
end

@testset "cdar native pair and chain assembly" begin
    path = BRM._CDARAdaptiveCenteringBlock(:mu, :path, 1, 2, [3, 4],
        1, 0.0, Inf, 2, 0.0, 1.0, [1.0], nothing)
    ranef = BRM.RanefBlock(:group, :rk_ranef_scalar, :g, nothing, nothing,
        ["a", "b", "c"], 1, 3, :z, true, false)
    group = BRM.AdaptiveCenteringBlock(ranef, 0.0, reshape([5, 6, 7], 1, 3),
        Int[], [8])
    location = BRM._CDARFixedLocation([9], [0], ones(1, 1), [1], [1], ones(1, 1))
    frame = BRM._CDARFixedFrame([path], (group,), [location])
    build(c) = EXT._cdar_level_reparametrizer(frame, [group],
        BRM.R2D2AdaptiveCenteringBlock[], BRM._HSGPAdaptiveCenteringBlock[],
        EXT._NO_LEVEL_BLOCKS, EXT._NO_CAR_BLOCKS, IdDict(); centeredness=c)
    x = [0.2, 0.7, -0.3, 0.8, 0.25, -0.4, 0.5, -0.2, 0.6]
    for c in (nothing, :midpoint, 0.0, 0.3, 1.0, [0.1, 0.4, 0.6, 0.9])
        state, indexed = build(c)
        @test first.(indexed.pairs) == [6, 7]
        @test all(p -> p.second.target.c == 0, indexed.pairs)
        expected_pairs = c === nothing ? [0.0, 0.0] :
            c === :midpoint ? [0.5, 0.5] : c isa Real ? fill(c, 2) : c[1:2]
        @test [p.second.source.c for p in indexed.pairs] == expected_pairs
        @test state.ranef.sources == expected_pairs
        jac, y = indexed(x)
        invjac, back = WarmupHMC.InverseFunctions.inverse(indexed)(y)
        @test back ≈ x atol=1e-13
        @test jac ≈ -invjac atol=1e-13
        @test y[[1, 2, 5, 8, 9]] == x[[1, 2, 5, 8, 9]]
        @test y[6:7] ≈ x[6:7] .* exp.(-expected_pairs .* x[8])
        # Compare with the original absolute-level recursion at all starts.
        rho = 1 / (1 + exp(-x[2]))
        m = x[9] + exp(x[8])*x[5]/sqrt(3)
        c1, c2 = c === nothing || c === :midpoint ? (1.0, 1.0) :
            c isa Real ? (c, c) : c[3:4]
        level1 = (1-c1)*m + (exp(x[1])/sqrt(1-rho^2))^(1-c1)*x[3]
        level2 = (1-c2)*(m + rho*(level1-m)) + exp((1-c2)*x[1])*x[4]
        @test y[3:4] ≈ [level1-m, level2-m]
    end

    # v1 saved the same sampler controls with the baseline in the fixed
    # stage. Check both the single and ordered layouts, including refusal
    # of a mismatched checkpoint without mutating the live map.
    _, indexed = build(0.3)
    ordered = WarmupHMC.OrderedReparametrization(
        WarmupHMC.IndexedReparametrization(indexed.pairs),
        WarmupHMC.IndexedReparametrization(indexed.pairs[1:0]; chains=indexed.chains))
    for adaptive in (indexed, ordered)
        ir = EXT._cdar_composed_reparametrizer(frame, adaptive)
        saved = WarmupHMC.reparam_controls(ir)
        stage = adaptive === indexed ? saved.indexed : last(saved.indexed.stages)
        old = (; stage.pairs, chains=[(; ch.phi, ch.c) for ch in stage.chains])
        payload = adaptive === indexed ? old :
            merge(saved.indexed, (; stages=(first(saved.indexed.stages), old)))
        legacy = merge(saved, (; indexed=payload,
            fixed=merge(saved.fixed, (; definition=:brm_cdar_levels_v1))))
        live = WarmupHMC.snapshot_reparametrization(ir)
        last(EXT._cdar_stages(live.indexed)).chains[1].phi .= 0
        before = WarmupHMC.reparam_controls(live)
        @test before != saved
        @test_throws ArgumentError WarmupHMC.restore_reparam_controls!(live,
            merge(saved, (; indexed=payload)))
        @test_throws ArgumentError WarmupHMC.restore_reparam_controls!(live,
            merge(legacy, (; layout=nothing)))
        @test before == WarmupHMC.reparam_controls(live)
        WarmupHMC.restore_reparam_controls!(live, legacy)
        @test saved == WarmupHMC.reparam_controls(live)
    end
    @test_throws DimensionMismatch build([0.0, 0.5])
    @test_throws ArgumentError build(NaN)
    @test_throws ArgumentError build(-0.1)
    @test_throws ArgumentError build(:unknown)
end

using Test, BayesianRegressionModels, LinearAlgebra, Random
using StanBlocks, ReactiveKernels, ReactiveKernelsPPL

const BRM = BayesianRegressionModels
const DATA = (;
    t=[1, 1, 2, 2, 3], g=["a", "b", "a", "b", "a"],
    x=[-1.0, 2.0, 1.0, 4.0, 6.0],
    C=[1.0 0.4; 0.4 2.0], y=[0.1, 0.2, -0.3, 0.4, 0.1])
const BUILDERS = (
    @brm(DATA, begin
        mu ~ 0 + cdar(t; by=g, cor=C)
        y .~ Normal.(mu, 1)
    end),
    @brm(DATA, begin
        mu ~ 1 + x + (1 + x | g) + rw(t) + cdar(t; by=g, cor=C)
        y .~ Normal.(mu, 1)
    end),
    @brm(DATA, begin
        mu ~ 0 + (1 | g) + cdar(t; by=g)
        log(sigma) ~ 1 + (1 | g)
        y .~ Normal.(mu, sigma)
    end))

@testset "descriptor-built cdar frames retain model coordinates" begin
    rng = Xoshiro(894)
    for (case, builder) in enumerate(BUILDERS), backend in (:sb, :rk)
        model, names = if backend === :sb
            sb = SBBRMI(builder; mod=@__MODULE__)
            target = Base.invokelatest(StanBlocks.stan_instantiate, sb.model)
            sb, StanBlocks.BridgeStan.param_unc_names(target.model)
        else
            rk = RKBRMI(builder)
            rk, BRM._rk_layout_coordinate_names(rk)
        end
        paths = BRM._adaptive_cell_cdar_blocks(model, names, true)
        blocks = adaptive_centering_blocks(model, names)
        walks = BRM._adaptive_cell_walks(model, names)
        frame = BRM._adaptive_cdar_fixed_frame(model, names, paths, blocks; walks)
        describe(; kw...) = backend === :sb ?
            adaptive_centering_frame(model, names; kw...) :
            adaptive_centering_frame(model; fields=true, kw...)
        desc = describe()
        # The grouping of `sigma` in the third model gets a separate mean. The walks'
        # map is then inside the means' map, and is the one without separate means.
        has_means = case == 3
        @test haskey(desc.fixed, :means) == has_means
        fixed = has_means ? desc.fixed.inner : desc.fixed
        @test fixed == describe(; block_means=false).fixed
        @test only(fixed.paths).effects == only(paths).effects
        @test length(desc.chains) == 6
        @test desc.stages == (case == 1 ? (:chains, :fixed) :
            case == 2 ? (:pairs, :chains, :fixed) : (:chains, :pairs, :fixed))
        @test isempty(desc.cells) == (case == 1)
        @test length(frame.paths) == 1
        @test length(frame.commons) == (case == 1 ? 0 : 1)
        @test sum(b.ranef.n_terms for b in frame.commons; init=0) ==
            (case == 1 ? 0 : case == 2 ? 2 : 1)
        location = only(frame.locations)
        if case == 1
            @test isempty(location.coordinates)
            @test isempty(location.common_blocks)
        else
            @test location.common_blocks == [1]
            @test location.common_terms == [1]
        end
        if case == 2
            # The fixed level absorbs the same projected rw contribution
            # as the existing predictor projector, in the spatial basis.
            walk = only(walks).block
            original_weights = only(paths).factor * location.weights
            for (step, want) in enumerate(([2/3, 1/2], [1/3, 0.0]))
                j = findfirst(==(walk.effects[1, step]), location.coordinates)
                @test j !== nothing
                @test location.scales[j] == only(walk.log_scales)
                @test original_weights[:, j] ≈ want
            end
        end
        x = 0.2 .* randn(rng, length(names))
        sampled, recovered = copy(x), copy(x)
        forward = BRM._adaptive_cdar_fixed_from_model!(sampled, x, frame)
        backward = BRM._adaptive_cdar_fixed_to_model!(recovered, sampled, frame)
        @test recovered ≈ x atol=1e-13
        @test forward ≈ -backward atol=1e-13
        written = vcat(only(paths).effects, [only(paths).sigma],
            [j for b in frame.commons for j in b.effects])
        untouched = setdiff(eachindex(x), written)
        @test sampled[untouched] == x[untouched]
    end
end

@brm function member_shift(config)
    mu ~ 1 + (1 | q | config.unit)
    return sum(mu)
end

@testset "a record member's mu is separate from the shared cdar path" begin
    mixed = @brm begin
        for e in records
            curves[e.id] ~ member_shift(e)
        end
        mu ~ 1 + (1 | g) + cdar(t; by=world)
        y .~ Normal.(mu, 1)
        w .~ Normal.(curves, 1)
    end
    records = [(; id=:a, unit=["u1", "u2", "u3", "u1"]),
               (; id=:b, unit=["u1", "u2", "u1", "u2"])]
    rk = RKBRMI(mixed((; records, w=[0.1, -0.2], t=DATA.t, g=DATA.g,
                       world=ones(Int, length(DATA.t)), y=DATA.y)))
    names = BRM._rk_layout_coordinate_names(rk)
    layout = BRM._rk_adaptive_layout(rk, names)
    paths = BRM._adaptive_cell_cdar_blocks(rk, layout, true)
    blocks = adaptive_centering_blocks(rk, layout)
    @test length(blocks) == 3
    frame = BRM._adaptive_cdar_fixed_frame(rk, layout, paths, blocks)
    @test only(frame.commons).ranef.group == :g
    @test only(frame.locations).common_blocks == [1]
    desc = adaptive_centering_frame(rk; fields=true)
    @test only(desc.fixed.commons).group == :g
    @test count(c -> c.level isa Tuple && first(c.level) === :contrast, desc.cells) == 1
    @test length(desc.cells) == 6
    rows = adaptive_centering_cells(rk; fields=true, cdar_coordinates=:innovations)
    @test count(c -> c.family === :ranef, rows.cells) == 7
    @test count(c -> c.family === :cdar, rows.cells) == 3
    x = randn(Xoshiro(47), length(names))
    sampled = copy(x)
    BRM._adaptive_cdar_fixed_from_model!(sampled, x, frame)
    for member in layout.members
        idx = collect(values(member.pos))
        @test !isempty(idx)
        @test sampled[idx] == x[idx]
    end
end

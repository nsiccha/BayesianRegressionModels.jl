using Test, BayesianRegressionModels, WarmupHMC, LinearAlgebra, Random
using StanBlocks, ReactiveKernels, ReactiveKernelsPPL
import DifferentiationInterface as DI
import Enzyme
import LogDensityProblems as LDP

const BRM = BayesianRegressionModels
const EXT = Base.get_extension(BRM, :BayesianRegressionModelsWarmupHMCExt)
const DATA = (;
    t=[1, 1, 2, 2, 3], t2=[1, 2, 2, 3, 3], world=ones(Int, 5),
    g=["a", "b", "a", "b", "a"], x=[-1.0, 2.0, 1.0, 4.0, 6.0],
    C=[1.0 0.4; 0.4 2.0], y=[0.1, 0.2, -0.3, 0.4, 0.1])
const BUILDERS = (
    @brm(DATA, begin
        mu ~ 0 + cdar(t; by=g, cor=C)
        y .~ Normal.(mu, 1)
    end),
    @brm(DATA, begin
        mu ~ 1 + x + (1 + x | g) + cdar(t; by=g, cor=C)
        y .~ Normal.(mu, 1)
    end),
    @brm(DATA, begin
        mu ~ 0 + (1 | g) + cdar(t; by=g)
        log(sigma) ~ 1 + (1 | g)
        y .~ Normal.(mu, sigma)
    end),
    @brm(DATA, begin
        mu ~ 1 + (1 | g) + cdar(t; by=g, cor=C) + cdar(t2; by=world)
        y .~ Normal.(mu, 1)
    end))

function build_problem(builder, backend)
    model, target, names = if backend === :sb
        sb = SBBRMI(builder; mod=@__MODULE__)
        problem = Base.invokelatest(StanBlocks.stan_instantiate, sb.model)
        sb, problem, StanBlocks.BridgeStan.param_unc_names(problem.model)
    else
        rk = RKBRMI(builder)
        rk, rk_logdensity_problem(rk; ad_backend=DI.AutoEnzyme()),
            BRM._rk_layout_coordinate_names(rk)
    end
    model, target, names
end

function wrap_problem(model, target, names, c)
    blocks, locations = BRM._adaptive_cell_blocks(model, names)
    ordinary = BRM.AdaptiveCenteringBlock[b for b in blocks if b isa BRM.AdaptiveCenteringBlock]
    derived = BRM.R2D2AdaptiveCenteringBlock[b for b in blocks if b isa BRM.R2D2AdaptiveCenteringBlock]
    paths = BRM._adaptive_cell_cdar_blocks(model, names, true)
    EXT._cdar_level_centering_problem(model, target, DI.AutoEnzyme(), names,
        ordinary, derived, BRM._adaptive_cell_hsgp_blocks(model, names, true),
        BRM._adaptive_cell_hsgp_level_blocks(model, names, false), paths,
        BRM._adaptive_cell_car_blocks(model, names, true), locations;
        walks=BRM._adaptive_cell_walks(model, names), centeredness=c)
end

function finite_jacobian(f, x; h=1e-5)
    reduce(hcat, map(eachindex(x)) do j
        a, b = copy(x), copy(x)
        a[j] += h
        b[j] -= h
        (f(a) - f(b)) / (2h)
    end)
end

@testset "compiled cdar composition preserves original density and coordinates" begin
    rng = Xoshiro(493)
    for (case, builder) in enumerate(BUILDERS), backend in (:sb, :rk)
        model, target, names = build_problem(builder, backend)
        for c in (0.0, 0.35, 1.0)
            @testset "$backend case $case start $c" begin
                wrapped = wrap_problem(model, target, names, c)
                map = WarmupHMC.reparametrizer(wrapped)
                x = 0.1 .* randn(rng, length(names))
                invjac, source = WarmupHMC.InverseFunctions.inverse(map)(x)
                jac, recovered = map(source)
                @test recovered ≈ x atol=2e-13
                @test jac ≈ -invjac atol=2e-13
                @test first(logabsdet(finite_jacobian(a -> last(map(a)), source))) ≈
                    jac atol=3e-7
                original = Base.invokelatest(LDP.logdensity, target, x)
                transformed = Base.invokelatest(LDP.logdensity, wrapped, source)
                @test isfinite(original)
                @test transformed ≈ original + jac atol=2e-10
                @test WarmupHMC.reparam_controls(map) ==
                    WarmupHMC.reparam_controls(WarmupHMC.snapshot_reparametrization(map))
            end
        end
    end
end

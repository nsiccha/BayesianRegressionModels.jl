using Test, BayesianRegressionModels, WarmupHMC, LinearAlgebra, Random
import DifferentiationInterface as DI
import Enzyme
import LogDensityProblems as LDP

const BRM = BayesianRegressionModels
const EXT = Base.get_extension(BRM, :BayesianRegressionModelsWarmupHMCExt)

# An analytic inner target isolates differentiation of the complete map.
# No derivative of the BRM map or its accessors is supplied by the consumer.
struct CompiledNormal
    n::Int
end
LDP.dimension(p::CompiledNormal) = p.n
LDP.capabilities(::Type{CompiledNormal}) = LDP.LogDensityOrder{1}()
LDP.logdensity(::CompiledNormal, x) = -sum(abs2, x)/2
LDP.logdensity_and_gradient(p::CompiledNormal, x) = (LDP.logdensity(p, x), -x)

function finite_gradient(f, x; h=1e-5)
    [begin
        a, b = copy(x), copy(x)
        a[j] += h
        b[j] -= h
        (f(a) - f(b)) / (2h)
    end for j in eachindex(x)]
end

@testset "native composed cdar gradient with shared scale dependencies" begin
    rng = Xoshiro(322)
    P, W, G = 2, 4, 3
    C = [1.0 0.3; 0.3 1.4]
    L = Matrix(cholesky(Symmetric(C)).L)
    path = BRM._CDARAdaptiveCenteringBlock(:mu, :path, P, W, collect(3:10),
        1, 0.0, Inf, 2, 0.0, 1.0, diag(C), L)
    for centered in (0.0, 1.0)
        rb = BRM.RanefBlock(:groups, :rk_ranef_scalar, :g, nothing, nothing,
            collect(1:G), 1, G, :z, centered == 0, false)
        group = BRM.AdaptiveCenteringBlock(rb, centered,
            reshape(collect(11:13), 1, G), Int[], [1])
        weights = L \ ones(P, 1)
        location = BRM._CDARFixedLocation([14], [0], weights, [1], [1], weights)
        frame = BRM._CDARFixedFrame([path], (group,), [location])
        _, indexed = EXT._cdar_level_reparametrizer(frame, [group],
            BRM.R2D2AdaptiveCenteringBlock[], BRM._HSGPAdaptiveCenteringBlock[],
            EXT._NO_LEVEL_BLOCKS, EXT._NO_CAR_BLOCKS, IdDict(); centeredness=0.35)
        map = EXT._cdar_composed_reparametrizer(frame, indexed)
        target = CompiledNormal(14)
        wrapped = WarmupHMC.ReparametrizedProblem(map, target, DI.AutoEnzyme())
        model_position = 0.2 .* randn(rng, 14)
        _, source = WarmupHMC.InverseFunctions.inverse(map)(model_position)
        controls = WarmupHMC.reparam_controls(map)
        density, gradient = LDP.logdensity_and_gradient(wrapped, source)
        @test isfinite(density)
        @test all(isfinite, gradient)
        @test density ≈ LDP.logdensity(wrapped, source) atol=1e-12
        @test gradient ≈
            finite_gradient(x -> LDP.logdensity(wrapped, x), source) atol=2e-7 rtol=2e-7
        @test controls == WarmupHMC.reparam_controls(map)
    end
end

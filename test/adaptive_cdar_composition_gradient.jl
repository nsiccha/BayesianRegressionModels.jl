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

@testset "cdar innovations survive a baseline much larger than the walk" begin
    path = BRM._CDARAdaptiveCenteringBlock(:mu, :path, 1, 3, [3, 4, 5],
        1, 0.0, Inf, 2, 0.0, 1.0, [1.0], nothing)
    location = BRM._CDARFixedLocation([6], [0], ones(1, 1), Int[], Int[], zeros(1, 0))
    frame = BRM._CDARFixedFrame([path], (), [location])
    chains = EXT._cdar_level_chains(frame; centeredness=zeros(3))
    indexed = WarmupHMC.IndexedReparametrization(Pair{Int,Any}[]; chains)
    map = EXT._cdar_composed_reparametrizer(frame, indexed)
    target = CompiledNormal(6)
    wrapped = WarmupHMC.ReparametrizedProblem(map, target, DI.AutoEnzyme())
    for logq in (-1.0, -49.0, -100.0)
        # At (phi, c) = (1, 0) the only change of coordinates is the shift
        # from log innovation SD to log marginal SD. Its determinant is one.
        x = [logq, 0.0, -1.0, 0.5, 1.0, 0.7]
        rho = 0.5
        expected = copy(x)
        expected[1] -= log1p(-rho^2) / 2
        jac, y = map(x)
        @test y ≈ expected atol=1e-12 rtol=0
        @test jac ≈ 0 atol=1e-12
        invjac, back = WarmupHMC.InverseFunctions.inverse(map)(expected)
        @test back ≈ x atol=1e-12 rtol=0
        @test invjac ≈ 0 atol=1e-12
        value, gradient = LDP.logdensity_and_gradient(wrapped, x)
        @test value ≈ LDP.logdensity(target, expected) atol=1e-11 rtol=0
        expected_gradient = -expected
        expected_gradient[2] -= expected[1] * rho^2 / (1 + rho)
        @test gradient ≈ expected_gradient atol=1e-11 rtol=0
    end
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

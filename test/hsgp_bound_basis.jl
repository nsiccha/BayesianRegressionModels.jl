# Binding a linear Gaussian model must preserve the basis action. Guard the
# public product against elementwise reads in both binding and sampler setup.
using Test, LinearAlgebra, BayesianRegressionModels, ReactiveKernels, ReactiveKernelsPPL
using Distributions, Enzyme, LogDensityProblems
using DifferentiationInterface: AutoEnzyme

struct ProductOnly{T<:AbstractMatrix{Float64}} <: AbstractMatrix{Float64}
    basis::T
end
Base.size(A::ProductOnly) = size(A.basis)
Base.getindex(::ProductOnly, ::Int, ::Int) = error("elementwise read of a lazy HSGP basis")
Base.:*(A::ProductOnly, v::AbstractVector) = A.basis * v
LinearAlgebra.mul!(y::AbstractVector, A::ProductOnly, v::AbstractVector) = mul!(y, A.basis, v)

const linear_field = @rkppl begin
    beta[1:m] .~ Normal.(0.0, 1.0)
    f = A * beta
    y .~ Normal.(f, 1.0)
end

@testset "a bound HSGP design keeps its product through sampler preparation" begin
    x = collect(range(-1.0, 1.0; length=24))
    # A grid this small would store its entries: ask for the transform.
    phi = BayesianRegressionModels.StatisticalPreparation._hsgp_sine_axis_on(true,
        BayesianRegressionModels.brm_hsgp_uniform_grid(x), x, 6, 0.0, 1.5)
    y = sin.(x)
    u = collect(range(-0.2, 0.3; length=size(phi, 2)))
    dense = Matrix(phi)
    residual = y - dense * u
    lp = -0.5 * (sum(abs2, residual) + sum(abs2, u) + (length(y) + length(u)) * log(2pi))
    gradient = dense' * residual - u
    backend = AutoEnzyme(; mode=Enzyme.Reverse)
    for A in (phi, ProductOnly(phi))
        plan = linear_field(; A, m=length(u)) | (; y)
        sampler = prepare_sampler(build_kernel(plan), plan, u; backend)
        value, g = LogDensityProblems.logdensity_and_gradient(sampler, u)
        @test value ≈ lp rtol=1e-11 atol=1e-11
        @test g ≈ gradient rtol=1e-11 atol=1e-11
    end
end

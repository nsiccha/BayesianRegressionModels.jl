# Run: julia --startup-file=no --project=test test/description_cell_functions.jl
#
# Elementary functions a `@plate for` cell's statements use are described,
# not coverage gaps (snag brm-description-256b3b35, co-report from a zone
# model whose cell sums lognormal moments): `log1p` and `expm1` by their
# standard names, elementwise when broadcast, and StanBlocks'
# `reshape(v, m, n)` as the column-major fill `to_matrix` also describes.
using Test, BayesianRegressionModels, Distributions
using StanBlocks

const DATA = (; x=[[0.1, 0.4, 0.2, 0.3], [0.5, 0.2, 0.1, 0.6]], total=[3.0, 2.5])

@testset "a cell's log1p, expm1 and reshape are described" begin
    model = @brm DATA begin
        sigma ~ Exponential(1)
        @plate for i in eachindex(total)
            M = reshape(x[i], 2, 2)
            v = log1p.(x[i]) .+ expm1.(x[i])
            total[i] ~ Normal(sum(v) + sum(M), sigma)
        end
    end
    r = brm_description(SBBRMI(model))
    @test r.complete
    @test isempty(r.diagnostics)
    @test any(e -> occursin("\\operatorname{log1p}\\left(", e), r.equations)
    @test any(e -> occursin("\\operatorname{expm1}\\left(", e), r.equations)
    @test any(e -> occursin("\\operatorname{reshape}_{2\\times 2,\\mathrm{col}}\\left(", e), r.equations)
    @test any(p -> startswith(p, "Reshaping fills a matrix"), r.prose)
    # Broadcasting is elementwise application, not a keyword of the function.
    @test !any(e -> occursin("broadcast=true", e), r.equations)
    german = brm_description(SBBRMI(model); texts=description_texts(:de))
    @test german.complete
    @test any(p -> startswith(p, "Die Umformung füllt eine Matrix"), german.prose)
end

# The standard normal CDF and its inverse by their StatsFuns names (snag
# normcdf-in-a-pla-f14c8c6e): Phi and its inverse, scalar and dotted.
using StatsFuns: normcdf, norminvcdf

@testset "a cell's normcdf and norminvcdf are described as Phi" begin
    model = @brm DATA begin
        sigma ~ Exponential(1)
        mu ~ Normal(0, 1)
        @plate for i in eachindex(total)
            share = normcdf.(x[i] .- mu) .- normcdf(-mu)
            total[i] ~ Normal(sum(share) + norminvcdf(0.25), sigma)
        end
    end
    r = brm_description(SBBRMI(model))
    @test r.complete
    @test isempty(r.diagnostics)
    @test any(e -> occursin("\\Phi\\left(", e), r.equations)
    @test any(e -> occursin("\\Phi^{-1}\\left(", e), r.equations)
    @test !any(e -> occursin("normcdf", e) || occursin("norminvcdf", e), r.equations)
end

# StatsFuns' location-scale forms (todo `0bsquen`): `normcdf(mu, sigma, x)` is
# Phi of the standardized value and `norminvcdf(mu, sigma, p)` is
# mu + sigma Phi^{-1}(p), scalar and dotted.
@testset "a cell's location-scale normcdf and norminvcdf are described" begin
    model = @brm DATA begin
        sigma ~ Exponential(1)
        mu ~ Normal(0, 1)
        @plate for i in eachindex(total)
            share = normcdf.(mu, 0.5, x[i]) .- normcdf(mu, 0.5, 0.0)
            total[i] ~ Normal(sum(share) + norminvcdf(mu, 0.5, 0.25), sigma)
        end
    end
    r = brm_description(SBBRMI(model))
    @test r.complete
    @test isempty(r.diagnostics)
    @test any(e -> occursin("\\Phi\\left(\\frac{", e), r.equations)
    @test any(e -> occursin("\\,\\Phi^{-1}\\left(", e), r.equations)
    @test !any(e -> occursin("normcdf", e) || occursin("norminvcdf", e), r.equations)
end

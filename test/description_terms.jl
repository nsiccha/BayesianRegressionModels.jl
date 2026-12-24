# What a model description says about its structured terms: the fitted range and
# options of `hsgp`, a `gmrf` field in the predictor equation, and the level an
# interaction's factor column marks. The reports are read, nothing is fitted.
#
# Run: julia --project=test test/run.jl description_terms
using Test, BayesianRegressionModels, Distributions
using ReactiveKernels, ReactiveKernelsPPL
using StanBlocks

const TERM_DATA = (; x=collect(range(0.0, 6.0; length=14)), w=collect(range(-1.0, 1.0; length=14)),
    y=sin.(range(0.0, 6.0; length=14)), g=repeat(["a", "b", "c", "b", "a", "c", "a"], 2),
    year=collect(2000.0:2013.0), kernel=3, used=[i > 4 for i in 1:14], dose=fill(2.0, 14))

stan_report(brmi; kwargs...) =
    brm_description(SBBRMI(brmi; mod=@__MODULE__, total_groups=()); kwargs...)
rk_report(brmi; kwargs...) = brm_description(RKBRMI(brmi); kwargs...)
# The part of one term of the predictor, by a text its prose holds.
sentence(report, text) = filter(p -> occursin(text, p), collect(report.prose))
predictor_equation(report, name="mu") =
    only(filter(e -> startswith(e, "\\mathrm{$name}") || startswith(e, "$name") ||
                     occursin(Regex("^[^=]*$name[^=]*="), e), collect(report.equations)))

@testset "an hsgp's fitted range and basis size" begin
    one = @brm TERM_DATA begin
        mu ~ 1 + hsgp(x; k=7, c=1.5)
        y .~ Normal.(mu, 1.0)
    end
    two = @brm TERM_DATA begin
        mu ~ 1 + hsgp(x, w; k=(4, 3), c=1.5)
        y .~ Normal.(mu, 1.0)
    end
    late = @brm TERM_DATA begin
        mu ~ 1 + hsgp(year; k=4, c=1.5)
        y .~ Normal.(mu, 1.0)
    end
    for report in (stan_report, rk_report)
        # Far from 0 a center keeps the digits its half-width has.
        @test occursin("c = 2006.5 and half-width L = 9.75",
            only(sentence(report(late), "approximation domain has center")))
        # x runs from 0 to 6: center 3, half-width 1.5 * 3.
        r = report(one)
        @test r.complete
        text = only(sentence(r, "approximation domain has center"))
        @test occursin("center c = 3 and half-width L = 4.5, with 7 sine functions", text)
        @test occursin("mit 7 Sinusfunktionen",
            only(sentence(report(one; texts=description_texts(:de)), "das Zentrum c = 3")))
        r = report(two)
        @test length(sentence(r, "approximation domain has center")) == 2
        @test only(sentence(r, "center c = 0")) |> t -> occursin("L = 1.5, with 3 sine", t)
        @test occursin("M = 12 functions", only(sentence(r, "The basis has M")))
    end
    # Two terms over one axis each keep their own basis.
    both = @brm TERM_DATA begin
        mu ~ 1 + hsgp(x; k=7, c=1.5)
        log(sigma) ~ 1 + hsgp(x; k=5, c=2.0)
        y .~ Normal.(mu, sigma)
    end
    for report in (stan_report, rk_report)
        texts = sentence(report(both), "approximation domain has center")
        @test length(texts) == 2
        @test count(t -> occursin("L = 4.5, with 7", t), texts) == 1
        @test count(t -> occursin("L = 6, with 5", t), texts) == 1
    end
end

@testset "a data-chosen kernel is described by the kernel its code selects" begin
    chosen = @brm TERM_DATA begin
        mu ~ 1 + hsgp(x; k=7, period=6.0, cov=cov_by(kernel, :exp_quad, :periodic, :matern32))
        y .~ Normal.(mu, 1.0)
    end
    literal = @brm TERM_DATA begin
        mu ~ 1 + hsgp(x; k=7, cov=:matern32)
        y .~ Normal.(mu, 1.0)
    end
    for report in (stan_report, rk_report)
        r, l = report(chosen), report(literal)
        @test r.complete
        spectrum = filter(e -> startswith(e, "q_k="), collect(l.equations))
        @test occursin("\\nu=3/2", only(spectrum))
        @test filter(e -> startswith(e, "q_k="), collect(r.equations)) == spectrum
        @test sentence(r, "approximation domain has center") ==
              sentence(l, "approximation domain has center")
        @test length(sentence(r, "that the data value `kernel` selects")) == 1
    end
end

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
    log_dose=collect(range(-5.29831, -4.30133; length=14)),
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
    # The axis from -5.29831 to -4.30133: center -4.79982, half-width 0.747735.
    narrow = @brm TERM_DATA begin
        mu ~ 1 + hsgp(log_dose; k=5, c=1.5)
        y .~ Normal.(mu, 1.0)
    end
    for report in (stan_report, rk_report)
        # Far from 0 a center keeps the digits its half-width has, and says so.
        domain(model; kwargs...) = only(sentence(report(model; kwargs...), "approximation domain has center"))
        same_place = "The center is rounded to the same decimal place as the half-width."
        @test occursin("c = 2006.5 and half-width L = 9.75", domain(late))
        @test endswith(domain(late), same_place)
        # `digits` counts the half-width's digits and sets the center's place.
        @test occursin("c = -4.7998 and half-width L = 0.7477, with 5", domain(narrow))
        @test endswith(domain(narrow), same_place)
        @test occursin("c = -4.79982 and half-width L = 0.747735, with 5", domain(narrow; digits=6))
        # -4.8 is the center to two significant digits as well.
        @test occursin("c = -4.8 and half-width L = 0.75, with 5", domain(narrow; digits=2))
        @test !occursin("rounded", domain(narrow; digits=2))
        @test !occursin("rounded", domain(narrow; digits=nothing))
        # Digits before the decimal point are all kept.
        @test occursin("c = 2006 and half-width L = 10, with 4", domain(late; digits=1))
        @test endswith(only(sentence(report(narrow; texts=description_texts(:de)), "das Zentrum c = -4.7998")),
            "Das Zentrum ist auf dieselbe Dezimalstelle gerundet wie die halbe Breite.")
        # x runs from 0 to 6: center 3, half-width 1.5 * 3.
        r = report(one)
        @test r.complete
        text = only(sentence(r, "approximation domain has center"))
        @test occursin("center c = 3 and half-width L = 4.5, with 7 sine functions", text)
        @test !occursin("rounded", text)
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

@testset "hsgp options that change the function are named" begin
    sites = (; x=[0.0, 1.0, 2.5, 4.0], site=[1, 2, 3, 4, 2, 1], dose=[1.0, 2.0, 1.5, 0.5, 1.0, 2.0],
        y=[0.1, 0.4, 0.2, -0.3, 0.5, 0.0])
    gathered = @brm sites begin
        mu ~ 0 + hsgp(x; k=4, at=site, multiply=dose)
        y .~ Normal.(mu, 1.0)
    end
    masked = @brm TERM_DATA begin
        mu ~ 1 + hsgp(x; k=4, rows=used, anchor=3.5, extrapolate=:clamp)
        y .~ Normal.(mu, 1.0)
    end
    plain = @brm TERM_DATA begin
        mu ~ 1 + hsgp(x; k=4)
        y .~ Normal.(mu, 1.0)
    end
    en = ("whose position", "multiplied by", "marks carry this term", "x₀ = \$3.5\$",
        "nearest end of that range")
    for report in (stan_report, rk_report)
        r = report(gathered)
        @test [length(sentence(r, t)) for t in en] == [1, 1, 0, 0, 0]
        @test occursin("site", only(sentence(r, en[1]))) && occursin("dose", only(sentence(r, en[2])))
        r = report(masked)
        @test [length(sentence(r, t)) for t in en] == [0, 0, 1, 1, 1]
        @test occursin("used", only(sentence(r, en[3])))
        @test all(t -> isempty(sentence(report(plain), t)), en)
    end
end

@testset "a space-by-period hsgp has its own definition" begin
    data = (; east=[-0.8, 0.1, 0.9], north=[0.2, -0.6, 0.7], month=[1.0, 2.0, 4.0, 6.0, 8.0, 10.0],
        cell=[1, 2, 3, 1, 2, 3], y=zeros(6))
    model = @brm data begin
        mu ~ 0 + hsgp(east, north, month; periodic=:month, period=12.0, k=(2, 3, 4),
                      domain=((-2.0, 2.0), (-2.0, 2.0)), orthogonal_to=:intercept, at=cell)
        y .~ Normal.(mu, 1.0)
    end
    for texts in (description_texts(:en), description_texts(:de))
        r = stan_report(model; texts)
        @test r.complete
        @test occursin(raw"\mathrm{orthogonal\_to}=\mathrm{intercept}", predictor_equation(r))
        @test any(e -> startswith(e, "r_h=") && occursin("I_h(a)", e), r.equations)
        # The squared-exponential part runs over the spatial axes alone.
        @test count(e -> startswith(e, "q_k="), r.equations) == 1
        @test occursin("\\ell_1", only(filter(e -> startswith(e, "q_k="), collect(r.equations))))
    end
    r = stan_report(model)
    @test length(sentence(r, "approximation domain has center")) == 2
    @test occursin("M = 6 functions", only(sentence(r, "The basis has M")))
    @test length(sentence(r, "H = 4 harmonics")) == 1
    @test length(sentence(r, "whose position")) == 1
end

@testset "a gmrf field enters the predictor without a coefficient" begin
    data = (; east=[0.1, 0.4, 0.8, 0.3, 0.9, 0.6], north=[0.2, 0.7, 0.1, 0.9, 0.5, 0.4],
        x=[0.0, 1.0, 2.0, 0.5, 1.5, 2.5], y=zeros(6))
    alone = @brm data begin
        mu ~ 0 + gmrf((east, north); neighbors=2)
        y .~ Normal.(mu, 1.0)
    end
    added = @brm data begin
        mu ~ 1 + x + gmrf((east, north); neighbors=2)
        y .~ Normal.(mu, 1.0)
    end
    for model in (alone, added)
        equation = predictor_equation(stan_report(model))
        @test occursin("gmrf", equation)
        @test !occursin(r"\\beta_\{[^}]*gmrf", equation)
    end
    @test occursin("Intercept", predictor_equation(stan_report(added)))
end

@testset "factor sums list the fitted levels in coefficient order" begin
    data = (; month=collect(1:12), x=collect(1.0:12.0), y=zeros(12),
        g=repeat(["b", "c", "a"], 4),
        shade=repeat(["red", "green", "white", "a_b", "blue", "rose"], 2))
    mixed = @brm data begin
        mu ~ 1 + factor(month) + factor(g)
        y .~ Normal.(mu, 1.0)
    end
    reference = @brm data begin
        mu ~ 1 + factor(shade; ref="green")
        y .~ Normal.(mu, 1.0)
    end
    cells = @brm data begin
        mu ~ 0 + shade
        y .~ Normal.(mu, 1.0)
    end
    treatment = @brm data begin
        mu ~ 1 + shade
        y .~ Normal.(mu, 1.0)
    end
    interaction = @brm data begin
        mu ~ 1 + x & factor(month)
        y .~ Normal.(mu, 1.0)
    end
    repeated = @brm data begin
        mu ~ 1 + factor(month) + factor(month; ref=3)
        y .~ Normal.(mu, 1.0)
    end
    bare_and_explicit = @brm data begin
        mu ~ 1 + shade + factor(shade; ref="green")
        y .~ Normal.(mu, 1.0)
    end
    for (model, name, levels, ref) in (
            (mixed, :month, 2:12, 1),
            (reference, :shade, ["blue", "a_b", "red", "rose", "white"], "green"),
            (treatment, :shade, ["blue", "green", "red", "rose", "white"], "a_b"),
            (cells, :shade, ["a_b", "blue", "green", "red", "rose", "white"], nothing))
        for backend in (SBBRMI(model; mod=@__MODULE__, total_groups=()), RKBRMI(model))
            for locale in (:en, :de)
                r = brm_description(backend; texts=description_texts(locale))
                @test r.complete
                equation = predictor_equation(r)
                @test occursin("\\sum_{\\ell}\\beta_{mu,$name=\\ell}\\,\\mathbf 1\\{\\mathrm{$name}=\\ell\\}", equation)
                @test count(raw"\sum", equation) == 1
                @test maximum(length, split(equation, '\n')) <= 160
                section = only(s for s in r.sections if equation in s.equations)
                listed = join(("`$level`" for level in levels), ", ")
                prefix = locale === :en ? "The sum for `$name`" : "Die Summe für `$name`"
                note = only(p for p in section.prose if startswith(p, prefix))
                @test occursin(listed, note)
                if isnothing(ref)
                    @test endswith(note, listed * ".")
                    @test !occursin("Intercept", equation)
                else
                    @test endswith(note, locale === :en ? "The reference level is `$ref`." :
                        "Die Referenzstufe ist `$ref`.")
                end
                if backend isa SBBRMI && (model === cells || model === treatment)
                    # The bare string column's design coefficients keep their addresses.
                    ids = [p.id for p in r.priors]
                    positions = isnothing(ref) ? (1:6) : (2:6)
                    @test all(i -> (:population, :mu, Symbol("shade_lvl_", i)) in ids, positions)
                else
                    priors = [p for p in r.priors if get(p.source, :predictor, nothing) === name]
                    @test [p.source.level for p in priors] == collect(levels)
                    @test all(p -> p.source.reference == ref, priors)
                end
                @test occursin(note * "\n\n\$\$\n" * equation, brm_description_markdown(r))
                if name === :month
                    @test occursin(raw"\beta_{mu,g=b}\,\mathbf 1\{\mathrm{g}=\text{b}\} + \beta_{mu,g=c}\,\mathbf 1\{\mathrm{g}=\text{c}\}", equation)
                end
            end
        end
    end
    for describe in (stan_report, rk_report)
        r = describe(interaction)
        rows = split(predictor_equation(r), '\n')
        @test length(rows) == 13
        @test all(row -> count(raw"\mathbf1", row) == 1, rows[2:end])
        @test isempty(sentence(r, "The sum for"))

        r = describe(repeated)
        eq = predictor_equation(r)
        @test occursin(raw"\sum_{\ell}\beta_{mu,month=\ell}", eq)
        @test occursin(raw"\sum_{\ell}\beta_{mu,month\_\_ref\_3=\ell}", eq)
        @test count(raw"\mathrm{month}=\ell", eq) == 2
        notes = sentence(r, "The sum for")
        @test length(notes) == 2
        @test startswith(notes[1], "The sum for `month` runs over levels `2`, `3`, `4`")
        @test endswith(notes[1], "The reference level is `1`.")
        @test startswith(notes[2], "The sum for `month__ref_3` runs over levels `2`, `1`, `4`")
        @test endswith(notes[2], "The reference level is `3`.")

        r = describe(bare_and_explicit)
        @test count(raw"\sum", predictor_equation(r)) == 2
        @test length(sentence(r, "The sum for `shade`")) == 1
        @test endswith(only(sentence(r, "The sum for `shade__ref_green`")), "The reference level is `green`.")
    end
end

@testset "an interaction names the level its column marks" begin
    # `ref="b"` moves b to the front, so beside x the remaining columns mark a and
    # c. Without x every level has a slope.
    beside = @brm TERM_DATA begin
        mu ~ 1 + x + x & factor(g; ref="b")
        y .~ Normal.(mu, 1.0)
    end
    alone = @brm TERM_DATA begin
        mu ~ 1 + x & factor(g; ref="b")
        y .~ Normal.(mu, 1.0)
    end
    marked(model) = Set(m.captures[1] for e in stan_report(model).equations
                        for m in eachmatch(r"mathbf1\\\{[^=]*=\\text\{([abc])\}", e))
    @test marked(beside) == Set(["a", "c"])
    @test marked(alone) == Set(["a", "b", "c"])
end

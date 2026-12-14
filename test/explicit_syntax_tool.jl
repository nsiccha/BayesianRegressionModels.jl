using Test
include(joinpath(@__DIR__, "..", "tools", "explicit_syntax.jl"))

@testset "rewrite the reported laws without changing their arguments" begin
    examples = [
        ("y ~ Arcsine()", "y .~ Arcsine()"),
        ("y ~ Ordinal(Cumulative(), ProbitLink(), eta; discrimination=disc)",
            "y .~ Ordinal.(Cumulative(), ProbitLink(), eta, nothing, disc)"),
        ("y ~ Ordinal(Cumulative(), ProbitLink(), eta, cuts; discrimination=d)",
            "y .~ Ordinal.(Cumulative(), ProbitLink(), eta, Ref(cuts), d)"),
        ("y ~ Ordinal(StoppingRatio(), LogitLink(), eta; discrimination=disc, per_threshold=(x,))",
            "y .~ Ordinal.(StoppingRatio(), LogitLink(), eta, nothing, disc; per_threshold=(x,))"),
        ("y .~ Ordinal.(StoppingRatio(), LogitLink(), eta; per_threshold=(x, z), discrimination=d)",
            "y .~ Ordinal.(StoppingRatio(), LogitLink(), eta, nothing, d; per_threshold=(x, z))"),
        ("y ~ coarsened(Ordinal(Cumulative(), ProbitLink(), eta; discrimination=d); upper=hi)",
            "y .~ coarsened.(Ordinal.(Cumulative(), ProbitLink(), eta, nothing, d), hi)"),
        ("y .~ LocationScale.(mu, s, TDist(nu))", "y .~ LocationScale.(mu, s, TDist.(nu))"),
        ("y ~ family_by(code, Normal(mu, s), LocationScale(x, s, TDist(4)))",
            "y .~ family_by.(code, Normal.(mu, s), LocationScale.(x, s, TDist(4)))"),
        ("y ~ MixtureModel((Normal(0,1), Normal(2,1)), (1 .- w, w))",
            "y .~ MixtureModel.(Ref([Normal(0,1), Normal(2,1)]), vcat.(1 .- w, w))"),
        ("y ~ MixtureModel([Normal(mu,s), Normal(x,s)], (0.25, 0.75))",
            "y .~ MixtureModel.(vcat.(Normal.(mu,s), Normal.(x,s)), Ref([0.25, 0.75]))"),
        ("y ~ MixtureModel([Normal(mu,s), Normal(x,s)], [1 .- w, w])",
            "y .~ MixtureModel.(vcat.(Normal.(mu,s), Normal.(x,s)), vcat.(1 .- w, w))"),
        ("y ~ MixtureModel([Normal(-1,s), Normal(0,s), Normal(1,s)], [(1 - w)/2, (1 - w)/2, w])",
            "y .~ MixtureModel.(Ref([Normal(-1,s), Normal(0,s), Normal(1,s)]), vcat.((1 .- w)/2, (1 .- w)/2, w))"),
        ("delay ~ primary_censored(LogNormal(mu, sigma), Uniform(0, pwindow))",
            "delay .~ primary_censored.(LogNormal.(mu, sigma), Uniform.(0, pwindow))"),
        ("delay ~ weighted(double_interval_censored(LogNormal(mu, sigma); primary_event=Uniform(0, pwindow), upper=obs_time, interval=1.0), fweights(n))",
            "delay .~ weighted.(double_interval_censored.(LogNormal(mu, sigma), Uniform.(0, pwindow), nothing, obs_time; interval=1.0), fweights(n))"),
        ("delay ~ weighted(double_interval_censored(LogNormal(mu, sigma); primary_event=Uniform(0, pwindow), upper=obs_time, interval=swindow), fweights(n))",
            "delay .~ weighted.(double_interval_censored.(LogNormal.(mu, sigma), Uniform.(0, pwindow), nothing, obs_time, swindow), fweights(n))"),
        ("delay ~ double_interval_censored(LogNormal(mu, sigma); primary_event=Uniform(0, pwindow), upper=20.0, interval=1.0)",
            "delay .~ double_interval_censored.(LogNormal(mu, sigma), Uniform.(0, pwindow); upper=20.0, interval=1.0)"),
        ("delay ~ double_interval_censored(LogNormal(mu, sigma); upper=obs_time, interval=1.0)",
            "delay .~ double_interval_censored.(LogNormal(mu, sigma), nothing, nothing, obs_time; interval=1.0)"),
    ]
    mktempdir() do dir
        source = joinpath(dir, "models.jl")
        report = joinpath(dir, "report.tsv")
        write(source, join(first.(examples), '\n'))
        open(report, "w") do io
            for (i, (before, after)) in enumerate(examples)
                key = first(split(before))
                println(io, join(("law", source, i, key, before, after, "law per entry"), '\t'))
            end
            # One report row for a value that occurs twice in the last mixture law.
            mix_row = findfirst(pair -> occursin("1 - w", first(pair)), examples)
            println(io, join(("refused", source, mix_row, "y", "1 - w", "1 .- w",
                "subtract a vector"), '\t'))
        end
        result = ExplicitSyntax.migrate(report; io=devnull)
        @test result.unplaced == 0
        @test readlines(source) == last.(examples)
    end
end

@testset "a value call never rewrites the same call in a predictor" begin
    mktempdir() do dir
        path = joinpath(dir, "nested.jl")
        report = joinpath(dir, "report.tsv")
        law = "y ~ Normal(@brm(1 + log(x)), log(x))"
        dotted = "y .~ Normal.(@brm(1 + log(x)), log.(x))"
        qualified = "z ~ Normal(BRM.@brm(1 + log(x)), log(x))"
        original = "builder = @brm begin\n    $law\n    $qualified\nend\n"
        write(path, original)
        write(report,
            "refused\tnested.jl\t2\ty\tlog(x)\tlog.(x)\tvector\n" *
            "law\tnested.jl\t2\ty\t$law\t$dotted\tlaw per entry\n" *
            "refused\tnested.jl\t3\tz\tlog(x)\tlog.(x)\tvector\n")
        trial = ExplicitSyntax.migrate(report; root=dir, dry_run=true, io=devnull)
        @test trial == (; changed=1, unplaced=0, issues=3)
        @test read(path, String) == original
        @test ExplicitSyntax.migrate(report; root=dir, io=devnull) == trial
        @test read(path, String) == replace(original, law => dotted,
            qualified => "z ~ Normal(BRM.@brm(1 + log(x)), log.(x))")

        # A report from the live builder expands the marker to a named predictor.
        write(path, original)
        write(report,
            "refused\tnested.jl\t2\ty\tlog(x)\tlog.(x)\tvector\n" *
            "law\tnested.jl\t2\ty\ty ~ Normal(y_nested_arg1, log(x))\t" *
            "y .~ Normal.(y_nested_arg1, log.(x))\tlaw per entry\n")
        result = ExplicitSyntax.migrate(report; root=dir, io=devnull)
        @test result == (; changed=1, unplaced=0, issues=2)
        @test read(path, String) == replace(original, law => dotted)
    end
end

@testset "a stale report leaves unrelated source alone" begin
    mktempdir() do dir
        path = joinpath(dir, "model.jl")
        report = joinpath(dir, "report.tsv")
        original = """
        mu ~ 1 + x * z + (1 | g)
        y ~ Normal(b, 1)
        mu ~ Normal(a, 1)
        z ~ Normal(@brm(1 + log(x)), 1)
        eta ~ 1 + log(x)
        """
        write(path, original)
        write(report,
            "law\tmodel.jl\t1\tmu\tmu ~ Normal(a, 1)\tmu .~ Normal.(a, 1)\tstale\n" *
            "law\tmodel.jl\t2\ty\ty ~ Normal(a, 1)\ty .~ Normal.(a, 1)\tstale\n" *
            "law\tmodel.jl\t4\tz\tz ~ Normal(z_nested_arg2, 1)\tz .~ Normal.(z_nested_arg2, 1)\tstale\n" *
            "refused\tmodel.jl\t4\tz\tlog(x)\tlog.(x)\tstale\n" *
            "refused\tmodel.jl\t5\teta\tlog(x)\tlog.(x)\tstale\n")
        result = ExplicitSyntax.migrate(report; root=dir, io=devnull)
        @test result == (; changed=0, unplaced=5, issues=5)
        @test read(path, String) == original
    end
end

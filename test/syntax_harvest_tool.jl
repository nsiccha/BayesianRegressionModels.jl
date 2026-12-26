# tools/syntax_harvest.jl reads only the models its files build, so it names the
# ones they write and never build.
# RUN: julia --project=test test/syntax_harvest_tool.jl
using Test

@testset "a syntax report looks up its caller only once, and only if needed" begin
    # Replace the same hook as the harvest tool in a separate process. Give
    # each lookup a distinct line so a repeated stack walk is observable.
    script = raw"""
        import BayesianRegressionModels as BRM
        @eval BRM begin
            const lookups = Ref(0)
            _brm_julia_caller() = ("driver.jl", lookups[] += 1)
        end
        issues = [BRM._BRMSyntaxIssue(:unread, key, "", "f(x)", "", "") for key in (:a, :b, :c)]
        BRM._brm_julia_report(issues[1:1], ((:a, "model.jl", 7),))
        BRM._brm_julia_report(issues, ())
        BRM._brm_julia_report(issues[2:2], ())
    """
    mktempdir() do dir
        report = joinpath(dir, "issues.tsv")
        cmd = `$(Base.julia_cmd()) --startup-file=no --project=$(Base.active_project()) -e $script`
        run(addenv(cmd, "BRM_SYNTAX_REPORT" => report))
        @test [split(row, '\t')[2:4] for row in readlines(report)] ==
            [["model.jl", "7", "a"], ["driver.jl", "1", "b"], ["driver.jl", "1", "c"],
             ["driver.jl", "2", "b"]]
    end
end

@testset "the harvest names the models no file builds" begin
    mktempdir() do dir
        models = joinpath(dir, "models.jl")
        write(models, """
            using BayesianRegressionModels
            data = (; x=[1.0, 2.0, 3.0], y=[1.0, 2.0, 3.0])
            called(d) = @brm d begin
                mu ~ 1 + x
                y ~ Normal(mu, 1)
            end
            uncalled(d) = @brm d begin
                mu ~ 1 + x
                y ~ Normal(mu, 2)
            end
            """)
        # The file that calls the first model only, as a migration would.
        driver = joinpath(dir, "driver.jl")
        write(driver, "include(\"models.jl\")\ncalled(data)\n")
        function harvest(file)
            report = tempname(dir)
            tool = joinpath(@__DIR__, "..", "tools", "syntax_harvest.jl")
            command = addenv(`$(Base.julia_cmd()) --startup-file=no --project=$(Base.active_project()) $tool $file`,
                "BRM_SYNTAX_REPORT" => report)
            output = read(command, String)
            (; output, report=isfile(report) ? read(report, String) : "")
        end

        unread = harvest(models)
        @test occursin("0 of 2 written `@brm` blocks built; not built, so not read:", unread.output)
        @test occursin("models.jl:3\n", unread.output) && occursin("models.jl:7\n", unread.output)
        @test isempty(unread.report)

        partly = harvest(driver)
        # The harvest replaces a BRM method; one that no longer fits what BRM
        # calls fails every build here (snag followed-brm-use-df0a58ec).
        @test occursin(r"DONE driver\.jl .* errors=0\n", partly.output)
        @test occursin("1 of 2 written `@brm` blocks built; not built, so not read:", partly.output)
        @test !occursin("models.jl:3\n", partly.output) && occursin("models.jl:7\n", partly.output)
        @test occursin("y .~ Normal.(mu, 1)", partly.report)
        @test !occursin("Normal.(mu, 2)", partly.report)
    end
end

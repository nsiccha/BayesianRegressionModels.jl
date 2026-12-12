# Loader-state regression for src/fitting_extensions.jl, using tiny packages
# in an isolated process. This tests the real fallback without installing the
# numerical fitting stack; lazy_dependencies.jl also checks real extensions.
# Run: julia --startup-file=no --project=@stdlib test/fitting_dependency_diagnostics.jl
using Test

const FITTING_SOURCE = joinpath(@__DIR__, "..", "src", "fitting_extensions.jl")

@testset "loaded fitting packages with inactive extensions" begin
    mktempdir() do packages
        script = """
            using Test
            module DiagnosticFixture
                include($(repr(FITTING_SOURCE)))
            end
            const BRM = DiagnosticFixture
            const names = keys(BRM._BRM_FITTING_EXTENSIONS)
            # An implicit package environment registers real loaded modules,
            # without loading BRM's extensions or any numerical dependencies.
            pushfirst!(LOAD_PATH, $(repr(packages)))
            for name in names
                write(joinpath($(repr(packages)), string(name, ".jl")),
                    "__precompile__(false)\\nmodule \$name\\nend\\n")
            end
            function diagnostic(name)
                f = getfield(BRM, first(BRM._BRM_FITTING_FUNCTIONS[name]))
                try
                    Base.invokelatest(f, nothing)
                    error("expected the missing-extension fallback")
                catch err
                    @test err isa ErrorException
                    sprint(showerror, err)
                end
            end
            imports(message) = [m.captures[1] for m in eachmatch(r"`import ([^`]+)`", message)
                if !startswith(m.captures[1], "Pkg;")]

            @testset "unloaded package" begin
                message = diagnostic(:SelectedInversion)
                @test occursin("needs `SelectedInversion`", message)
                @test occursin("`import SelectedInversion`", message)
                @test !occursin("Pkg.resolve()", message)
            end

            Base.require(Main, :SelectedInversion)
            @test Base.get_extension(BRM, :BayesianRegressionModelsSelectedInversionExt) === nothing
            @testset "loaded package and mixed state" begin
                for name in (:SelectedInversion, :KLU)
                    message = diagnostic(name)
                    @test occursin("Loaded packages with inactive BRM extensions: SelectedInversion.", message)
                    @test occursin("Pkg.resolve()", message)
                    @test occursin("julia --project=test test/setup_env.jl", message)
                    @test occursin("restart Julia", message)
                    @test occursin("check earlier extension-loading errors", message)
                    @test all(line -> !occursin("SelectedInversion", line), imports(message))
                    @test any(line -> occursin("KLU", line), imports(message))
                end
                message = diagnostic(:SelectedInversion)
                @test occursin("`SelectedInversion` is loaded", message)
                @test occursin("`BayesianRegressionModelsSelectedInversionExt` is not active", message)
            end

            for name in names
                Base.require(Main, name)
            end
            @testset "all packages loaded" begin
                for name in names
                    message = diagnostic(name)
                    @test occursin("`\$name` is loaded", message)
                    @test occursin("Pkg.resolve()", message)
                    @test isempty(imports(message))
                end
            end
            """
        cmd = `$(Base.julia_cmd()) --startup-file=no --project=@stdlib -e $script`
        @test success(pipeline(cmd; stdout=stdout, stderr=stderr))
    end
end

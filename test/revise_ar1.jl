# Run in a fresh process so Revise tracks BRM from its initial load:
# julia --startup-file=no --project=test test/revise_ar1.jl
using Revise
using BayesianRegressionModels, StanBlocks, Test
println("Revise loaded ", Base.pkgversion(Revise), " from ", pathof(Revise))

const BRM = BayesianRegressionModels
# Julia methods and SLIC values the Stan extension defines for its own use.
const SBExt = Base.get_extension(BayesianRegressionModels, :BayesianRegressionModelsStanBlocksExt)

@testset "AR1 submodel values survive package rescans" begin
    models = copy(SBExt._sb_ar1_normal_models)
    @test length(models) == 16
    for (key, model) in models
        # The previous registration evaluated this anonymous macro. Direct
        # construction must preserve its entire value, including its scope.
        body = BRM._sb_ar1_normal_body(key...)
        @test model.mod === SBExt
        reference = Core.eval(SBExt, :(StanBlocks.@slic $body))
        @test all(name -> isequal(getfield(model, name), getfield(reference, name)),
            fieldnames(StanBlocks.SlicModel))
    end
    for _ in 1:2
        Revise.revise(BRM; force=false)
        Revise.revise(SBExt; force=false)
        @test isempty(Revise.queue_errors)
        @test keys(SBExt._sb_ar1_normal_models) == keys(models)
        @test all(key -> SBExt._sb_ar1_normal_models[key] === models[key], keys(models))
    end
end

@testset "Cell source edits remain visible after AR1 registration" begin
    # Only the two registration helpers are shared. In particular, the
    # fixture must define its own generic for the method we edit.
    live = SBExt._sb_ar1_normal_models
    registered = copy(live)
    method = which(BRM._sb_plan_ar1_normal_call, (Nothing,))
    fixture = Module(gensym(:AR1ReviseFixture))
    Core.eval(fixture, quote
        using StanBlocks
        const _sb_ar1_normal_body = $(BRM._sb_ar1_normal_body)
        const _sb_slic = $(SBExt._sb_slic)
    end)
    source = read(joinpath(dirname(pathof(SBExt)), "sb_cell_julia.jl"), String)
    original = "_sb_plan_ar1_normal_call(x) = "
    edited = original * "x === nothing || "
    @test count(original, source) == 1
    mktempdir() do dir
        path = joinpath(dir, "sb_cell_julia.jl")
        write(path, source)
        Revise.includet(fixture, path)
        probe = fixture._sb_plan_ar1_normal_call
        @test probe !== BRM._sb_plan_ar1_normal_call
        @test Base.invokelatest(probe, nothing) === false
        models = copy(fixture._sb_ar1_normal_models)
        @test length(models) == 16
        @test keys(models) == keys(registered)
        @test all(model -> model.mod === fixture, values(models))
        for (text, expected) in ((replace(source, original => edited), true), (source, false))
            replacement = path * ".new"
            write(replacement, text)
            mv(replacement, path; force=true)
            Revise.revise(fixture; force=false)
            @test isempty(Revise.queue_errors)
            @test Base.invokelatest(probe, nothing) === expected
            @test keys(fixture._sb_ar1_normal_models) == keys(models)
            @test all(key -> fixture._sb_ar1_normal_models[key] === models[key], keys(models))

            @test which(BRM._sb_plan_ar1_normal_call, (Nothing,)) === method
            @test Base.invokelatest(BRM._sb_plan_ar1_normal_call, nothing) === false
            @test SBExt._sb_ar1_normal_models === live
            @test keys(live) == keys(registered)
            @test all(key -> live[key] === registered[key], keys(registered))
        end
    end
end

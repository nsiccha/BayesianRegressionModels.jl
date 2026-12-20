# Read every catalogue body in a single call, starting from an empty cache.
# RUN: julia --project=test test/rk_statistical_first_call.jl
#
# In a fresh process, constructing the first body must leave the other
# bodies lazy and must install no methods or globals. A latest-world read
# could hide a new binding on Julia 1.12, so check the world counter too.
using Test, BayesianRegressionModels
const BRM = BayesianRegressionModels

const NAMES = String.(collect(keys(BRM._BRM_STATISTICAL_MODELS)))

function fresh_session(script)
    cmd = `$(Base.julia_cmd()) --startup-file=no --project=$(Base.active_project()) -e $script`
    out, err = IOBuffer(), IOBuffer()
    process = run(pipeline(ignorestatus(cmd); stdout=out, stderr=err))
    (; exitcode=process.exitcode, out=String(take!(out)), err=String(take!(err)))
end

@testset "lazy rkppl_model lookups in the caller's world" begin
    session = fresh_session("""
        using BayesianRegressionModels, ReactiveKernels, ReactiveKernelsPPL
        const BRM = BayesianRegressionModels
        const Ext = Base.get_extension(BRM, :BayesianRegressionModelsReactiveKernelsExt)
        function catalogue(names)
            slots = Ext._RK_STATISTICAL_MODELS
            @assert all(slot -> slot.value === nothing, slots)
            world = Base.get_world_counter()
            first_body = BRM.rkppl_model(first(names))
            @assert count(slot -> slot.value !== nothing, slots) == 1
            bodies = [name => BRM.rkppl_model(name) for name in names]
            @assert last(first(bodies)) === first_body
            @assert Base.get_world_counter() == world
            bodies
        end
        bodies = catalogue(keys(BRM._BRM_STATISTICAL_MODELS))
        for (name, body) in bodies
            println("BODY ", name, " ", BRM.rkppl_model(name) === body)
        end
        try
            BRM.rkppl_model(:unknown)
            error("unknown catalogue name accepted")
        catch err
            err isa ArgumentError || rethrow()
        end
        """)
    session.exitcode == 0 || print(stderr, session.err)
    @test session.exitcode == 0
    @test !occursin("prior to its definition world", session.err)
    lines = [split(line) for line in split(session.out, '\n') if startswith(line, "BODY ")]
    @test !isempty(NAMES)
    @test [String(line[2]) for line in lines] == NAMES
    # A later call returns the object the first call returned.
    @test all(line -> line[3] == "true", lines)
end

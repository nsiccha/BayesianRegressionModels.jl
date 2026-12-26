# Run in a fresh process so Profile reaches the diagnostic loader first:
# julia --startup-file=no --project=test test/image_programs.jl
using Test, Logging, BayesianRegressionModels

const BRM = BayesianRegressionModels

@testset "image registration around stdlib loading" begin
    profile_id = Base.PkgId(Base.UUID("9abbd945-dff8-562f-b5e8-e1ebf5ef1b79"), "Profile")
    @test Base.maybe_root_module(profile_id) === nothing
    # Newer Julia versions use this loader for SIGUSR1 profiling. It can
    # load a private copy, absent from the root-module map.
    if isdefined(Base, :require_stdlib)
        profile = @test_logs min_level=Logging.Error Base.require_stdlib(profile_id)
        @test profile isa Module
        @test nameof(profile) === :Profile
    end
    @test BRM._brm_register_image(profile_id) === nothing

    # Ordinary loading must still work after the internal copy was loaded.
    public_profile = @test_logs min_level=Logging.Error Base.require(Main, :Profile)
    @test Base.root_module(profile_id) === public_profile
    @test BRM._brm_register_image(profile_id) === nothing
end

@testset "package callbacks discover workload image entries" begin
    mktempdir() do directory
        symlink(pkgdir(BRM), joinpath(directory, "BayesianRegressionModels"); dir_target=true)
        name = "BRMImageCallbackFixture"
        package = joinpath(directory, name)
        mkpath(joinpath(package, "src"))
        write(joinpath(package, "Project.toml"), """
            name = "$name"
            uuid = "7cd9d6fc-05d4-4660-ac98-f95e26898287"
            version = "0.1.0"
            [deps]
            BayesianRegressionModels = "cdd3e328-398d-47a6-a87b-6047aaf4b4bc"
            """)
        write(joinpath(package, "src", "$name.jl"), """
            module $name
            using BayesianRegressionModels
            # One call records them all. Its first record makes the table, which
            # Julia 1.12 and later need not show to the call still running.
            workload() = [brm("mu ~ 1 + \$x; y .~ Normal.(mu, 1)"; mod=@__MODULE__)
                          for x in ("x", "z", "w")]
            const templates = workload()
            end
            """)
        pushfirst!(LOAD_PATH, directory)
        try
            workload = Base.require(Main, Symbol(name))
            table = BRM._brm_image_table(workload)
            @test table isa BRM._BRMImagePrograms
            @test length(table.builders) == 3
            entry = first(table.builders)
            @test BRM._brm_image_find(:builders, entry.source) === entry
            @test count(t -> t === table, BRM._BRM_LOADED_PROGRAMS) == 1
            @test BRM._brm_register_image(Base.PkgId(workload)) === nothing
            @test count(t -> t === table, BRM._BRM_LOADED_PROGRAMS) == 1
            # A callback need not denote an ordinary root module at all.
            missing_id = Base.PkgId(Base.UUID("12b693d1-1ec0-45e8-bdce-6a6b93606e73"), "UnloadedImage")
            @test BRM._brm_register_image(missing_id) === nothing
            @test BRM._brm_image_find(:builders, entry.source) === entry
        finally
            popfirst!(LOAD_PATH)
        end
    end
end

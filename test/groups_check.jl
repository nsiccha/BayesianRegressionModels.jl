# Run with julia --startup-file=no --project=@stdlib test/groups_check.jl
using Test
include("groups.jl")

@testset "every test script has exactly one assignment" begin
    config = TestGroups.read_groups()
    groups = config["groups"]
    all_names = TestGroups.select(config, "all")
    @test sort(all_names) == sort(collect(keys(groups)))
    @test length(all_names) <= 256  # Actions matrix limit
    @test TestGroups.select(config, "cpp+runner") == ["cpp", "runner"]
    @test TestGroups.matrix(config, "runner") ==
        """{"include":[{"group":"runner","profile":"stdlib","threads":1}]}"""
    for bad in ("", "all+cpp", "runner+unknown", "runner+", "cpp+cpp", "../run")
        @test_throws ErrorException TestGroups.matrix(config, bad)
    end

    files = filter(endswith(".jl"), readdir(@__DIR__))
    @test_throws ErrorException TestGroups.validate(config, [files; "new_test.jl"])
    @test_throws ErrorException TestGroups.validate(config, setdiff(files, ["run_check.jl"]))
    for (group, entries) in ("cpp" => ["groups_check.jl"], "empty" => String[],
                             "dupe" => ["run.jl"], "all" => ["run.jl"])
        changed = deepcopy(config)
        changed["groups"][group] = entries
        @test_throws ErrorException TestGroups.validate(changed, files)
    end
    changed = deepcopy(config)
    changed["threads"]["undefined"] = 2
    @test_throws ErrorException TestGroups.validate(changed, files)
    changed = deepcopy(config)
    changed["environment"]["jax"] = "typo"
    @test_throws ErrorException TestGroups.validate(changed, files)

    # A test set may live in a helper when the parent supplies its imports,
    # arguments or setup. Keep standalone suites out of that list.
    fragments = ["gmrf_multiresolution_checks.jl", "gmrf_multiresolution_reads.jl",
        "rk_fitted_image_checks.jl", "svi_device_fields.jl", "testset_filter.jl",
        "threaded_gradient_stress.jl"]
    hidden = filter(config["support"]["files"]) do file
        !endswith(file, "_process.jl") && !(file in fragments) &&
            occursin(r"^\s*@s?testset\b"m, read(joinpath(@__DIR__, file), String))
    end
    @test isempty(hidden)
end

@testset "group prerequisites" begin
    config = TestGroups.read_groups()
    groups = config["groups"]
    group_for = Dict(file => name for (name, files) in groups for file in files)
    profile(file) = TestGroups.environment(config, group_for[file])
    count_for(file) = TestGroups.threads(config, group_for[file])
    alone(file) = only(groups[group_for[file]]) == file

    @test all(alone, ["lazy_dependencies.jl", "laplace_start_imports.jl",
        "summary_loading.jl", "rk_reporting.jl", "revise_ar1.jl", "adaptive_centering_threads.jl"])
    @test count_for("adaptive_centering_threads.jl") > 1
    @test all(file -> count_for(file) >= 4, ["nlme_threads.jl", "nlme_svi_threads.jl"])
    @test all(file -> count_for(file) >= 2,
        ["smc_laplace.jl", "nlme_svi_weighted_resume.jl", "nlme_svi_field_units.jl"])
    @test profile("rk_jax_inference.jl") == "inference"
    @test profile("scatter_display.jl") == "plots"
    @test groups["runner"] == ["groups_check.jl", "run_check.jl", "testset_filter_check.jl"]
    @test [name for name in keys(groups) if TestGroups.environment(config, name) == "stdlib"] == ["runner"]
    @test issubset(["family_by_exports.jl", "rk_rw_cpp.jl", "rk_hsgp_cpp.jl"],
        reduce(vcat, values(config["host"])))

    for file in keys(group_for)
        text = read(joinpath(@__DIR__, file), String)
        if occursin(r"(?m)^\s*(using|import) .*\bNLMEEstimation\b", text)
            @test profile(file) == "estimators"
        end
        if occursin(r"(?m)^\s*include\(.*\"(jax_module_driver|rk_jax_parity|svi_device_reader)\.jl\"", text)
            @test profile(file) in ("jax", "inference")
        end
    end
end

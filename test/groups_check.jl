# Run with julia --startup-file=no --project=@stdlib test/groups_check.jl
using Test
include("groups.jl")

@testset "every test script has exactly one assignment" begin
    config = TestGroups.read_groups()
    groups = config["groups"]
    jobs = TestGroups.plan(config, "all")
    owner = TestGroups.owners(config)
    planned = String[]
    @test length(jobs) < length(groups)
    @test length(jobs) <= 256  # Actions matrix limit
    for job in jobs
        seconds = 0.0
        for batch in job.batches
            members = TestGroups.select(config, batch, owner)
            append!(planned, members)
            group = owner[first(members)]
            @test members == intersect(groups[group], members)
            @test TestGroups.requirements(config, group) == (job.profile, job.threads)
            seconds += sum(f -> TestGroups.allowance(config, f), members)
        end
        @test length(job.batches) == 1 || seconds <= TestGroups.TARGET_SECONDS
    end
    @test allunique(planned)
    # Follow the actual plan from its starting files. Every omitted file
    # must still be reached, including through chains of includes.
    reached = Set(planned)
    pending = copy(planned)
    while !isempty(pending)
        file = pop!(pending)
        for child in TestGroups.whole_includes(read(joinpath(@__DIR__, file), String))
            haskey(owner, child) || continue
            TestGroups.requirements(config, owner[file]) ==
                TestGroups.requirements(config, owner[child]) || continue
            @test child ∉ planned
            child in reached && continue
            push!(reached, child)
            push!(pending, child)
        end
    end
    @test reached == keys(owner)
    @test "adaptive_centering_bridgestan.jl" in planned
    @test "adaptive_centering_warmuphmc.jl" ∉ planned
    @test "adaptive_centering.jl" ∉ planned
    @test config["selection"] == Dict("files" => true, "require_explicit_all" => true)
    @test TestGroups.select(config, "cpp+runner") == [groups["cpp"]; groups["runner"]]
    @test TestGroups.matrix(config, "runner") ==
        """{"include":[{"group":"runner","profile":"stdlib","threads":1,"batches":"runner"}]}"""
    for bad in ("", " ", "all+cpp", "runner+unknown", "runner+", "cpp+cpp", "../run",
                "cpp+rk_cpp_cells.jl", "unknown.jl", "test/run_check.jl", "run_check.jl:foo",
                "run_check.jl+run_check.jl", "runner++cpp", "run_check.jl\n", "rest")
        @test_throws ErrorException TestGroups.matrix(config, bad)
    end
    @test_throws "needs LLVMEnzyme for clang and opt" TestGroups.plan(config, "cpp+family_by_exports.jl")
    @test_throws "support file" TestGroups.plan(config, "run.jl")
    @test_throws "explicitly request all" TestGroups.plan(config, "")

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
    changed = deepcopy(config)
    changed["seconds"]["run.jl"] = 1
    @test_throws ErrorException TestGroups.validate(changed, files)
    changed = deepcopy(config)
    changed["seconds"]["run_check.jl"] = Inf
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

@testset "the full plan omits only unconditional whole-file includes" begin
    config = TestGroups.read_groups()
    for file in ("adaptive_centering.jl", "adaptive_centering_warmuphmc.jl")
        @test only(TestGroups.plan(config, file)).batches == [file]
    end
    mktempdir() do dir
        scripts = Dict(
            "parent.jl" => """
                include(joinpath(@__DIR__, "child.jl"))
                if flag
                    include("conditional.jl")
                end
                flag && include("conditional.jl")
                include(transform, "partial.jl")
                include(joinpath(@__DIR__, "..", "src", "other.jl"))
                include("helper.jl")
                include("threaded.jl")
                """,
            "child.jl" => "include(\"leaf.jl\")",
            "leaf.jl" => "error(\"planning must never execute a test\")",
            "conditional.jl" => "", "partial.jl" => "", "other.jl" => "",
            "filtered.jl" => "push!(ARGS, \"one\")\ninclude(\"partial.jl\")",
            "threaded.jl" => "",
        )
        for (file, source) in scripts
            write(joinpath(dir, file), source)
        end
        plain = setdiff(collect(keys(scripts)), ["threaded.jl"])
        config["groups"] = Dict("plain" => plain, "parallel" => ["threaded.jl"])
        config["threads"]["parallel"] = 4
        @test TestGroups.entrypoints(config, dir) == setdiff(keys(scripts), ["child.jl", "leaf.jl"])
        write(joinpath(dir, "leaf.jl"), "include(\"child.jl\")")
        @test_throws "Circular test include" TestGroups.entrypoints(config, dir)
    end
end

@testset "only the requested files run, with their own prerequisites" begin
    config = TestGroups.read_groups()
    owner = TestGroups.owners(config)
    example = "cpp+adaptive_centering.jl+rk_fitted_state.jl"
    job = only(TestGroups.plan(config, example))
    @test job.profile == "models" && job.threads == 1
    @test sort(job.batches) == sort(["cpp", "adaptive_centering.jl", "rk_fitted_state.jl"])
    # A partial group retains its listed order.
    part = only(TestGroups.plan(config, "rk_cpp_data.jl+rk_cpp_cells.jl"))
    @test part.batches == ["rk_cpp_cells.jl+rk_cpp_data.jl"]
    mixed = TestGroups.plan(config, "summary_loading.jl+cpp+rk-reporting+smc_laplace.jl+rk_jax.jl")
    @test length(mixed) == 3
    plain = only(filter(j -> j.profile == "models" && j.threads == 1, mixed))
    @test sort(plain.batches) == ["cpp", "rk-reporting", "summary-loading"]

    # Explicit selections keep every named entry point, including scripts
    # that another file also runs. Long requests may need more than ten jobs.
    for files in (sort!(collect(keys(owner))),
                  sort!([f for (f, g) in owner if TestGroups.requirements(config, g) == ("models", 1)]))
        jobs = TestGroups.plan(config, join(files, '+'))
        @test length(jobs) > 10
        @test allunique(j.group for j in jobs)
        planned = String[]
        for j in jobs
            seconds = 0.0
            for batch in j.batches
                members = TestGroups.select(config, batch, owner)
                append!(planned, members)
                @test all(f -> TestGroups.requirements(config, owner[f]) == (j.profile, j.threads), members)
                @test members == config["groups"][owner[first(members)]]
                seconds += sum(f -> TestGroups.allowance(config, f), members)
            end
            @test length(j.batches) == 1 || seconds <= TestGroups.TARGET_SECONDS
        end
        @test sort!(planned) == files
    end
end

@testset "group prerequisites" begin
    config = TestGroups.read_groups()
    groups = config["groups"]
    group_for = Dict(file => name for (name, files) in groups for file in files)
    profile(file) = TestGroups.environment(config, group_for[file])
    count_for(file) = TestGroups.threads(config, group_for[file])
    alone(file) = only(groups[group_for[file]]) == file

    @test all(alone, ["lazy_dependencies.jl", "laplace_start_imports.jl", "image_programs.jl",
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

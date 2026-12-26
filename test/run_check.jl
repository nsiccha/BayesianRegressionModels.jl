# Self-check for test/run.jl on toy files (stdlib only; a few short `julia`
# processes):
#
#     julia --project=test test/run_check.jl
using Test

const TOYS = Dict(
    # Two sets a filter can choose between.
    "fruit.jl" => """
        using Test, ToyShared
        include($(repr(joinpath(@__DIR__, "testset_filter.jl"))))
        @stestset "apple" begin println("ran apple"); @test true end
        @stestset "orange" begin println("ran orange"); @test true end
        """,
    "vegetable.jl" => """
        using Test, ToyShared
        include($(repr(joinpath(@__DIR__, "testset_filter.jl"))))
        @stestset "leek" begin println("ran leek"); @test true end
        print("a line without its end")
        """,
    # Its failed sets do not keep the later ones from running, up to the third.
    "bruised.jl" => """
        using Test, ToyShared
        include($(repr(joinpath(@__DIR__, "testset_filter.jl"))))
        @stestset "plum" begin println("ran plum"); @test 1 == 2; println("ended plum") end
        @stestset "pear" begin println("ran pear"); @test true end
        @stestset "fig" begin error("toy fig") end
        @stestset "date" begin println("ran date"); @test 1 == 2 end
        @stestset "lime" begin println("ran lime"); @test true end
        """,
    "red.jl" => """
        using Test, ToyShared
        @testset "red" begin @test 1 == 2 end
        """,
    "throws.jl" => """
        using Test, ToyShared
        error("toy failure")
        """,
    "early.jl" => """
        using Test, ToyShared
        error("before filter setup")
        include($(repr(joinpath(@__DIR__, "testset_filter.jl"))))
        @stestset "late" begin @test true end
        """,
    "plain.jl" => """
        using Test, ToyShared
        @test isempty(ARGS)
        """,
    "nested.jl" => """
        module Inner
        using Test
        include($(repr(joinpath(@__DIR__, "testset_filter.jl"))))
        @stestset "bad" begin @test false end
        @stestset "good" begin println("ran good"); @test true end
        end
        """,
    "siblings.jl" => """
        module First
        using Test
        include($(repr(joinpath(@__DIR__, "testset_filter.jl"))))
        @stestset "first" begin @test false end
        end
        module Second
        using Test
        include($(repr(joinpath(@__DIR__, "testset_filter.jl"))))
        @stestset "second" begin println("ran second"); @test true end
        end
        """,
    # A stale helper that does not register with the runner.
    "testset_filter.jl" => "const _stestset_count = Ref(0)",
    "unreported.jl" => """
        module Stale
        include("testset_filter.jl")
        end
        """,
    # Checks that a package is absent, and imports it afterwards.
    "absent.jl" => """
        using Test
        @test !any(key -> key.name == "ToyShared", keys(Base.loaded_modules))
        using ToyShared
        @test ToyShared.loaded
        """,
    "ToyShared.jl" => """
        __precompile__(false)
        module ToyShared
        const loaded = true
        __init__() = println("loaded ToyShared")
        end
        """)

function run_toys(files...; filter="", failfast=false)
    mktempdir() do dir
        foreach(((name, text),) -> write(joinpath(dir, name), text), pairs(TOYS))
        args = [joinpath(dir, file) for file in files]
        out = IOBuffer()
        command = addenv(`$(Base.julia_cmd()) --startup-file=no $(joinpath(@__DIR__, "run.jl")) $args`,
            "JULIA_LOAD_PATH" => join([dir, "@stdlib"], Sys.iswindows() ? ';' : ':'),
            "BRM_TEST_FILTER" => filter, "JULIA_TEST_FAILFAST" => failfast)
        process = run(pipeline(ignorestatus(command); stdout=out, stderr=out))
        ok = success(process)
        text = String(take!(out))
        output = split(text, '\n')
        scopes = String[]
        for (i, line) in pairs(output)
            startswith(line, "TEST_FILE scope ") || continue
            _, _, path, scope = split(line)
            push!(scopes, "$(basename(path)) $scope")
            # Nothing may separate the marker from its own timed result.
            @test startswith(output[i+1], "TEST_FILE passed $path ") ||
                startswith(output[i+1], "TEST_FILE failed $path ")
            @test occursin(r" \d+\.\d s$", output[i+1])
        end
        # Each state line without its directory and its seconds.
        lines = [replace(line, r"^TEST_FILE (\w+) \S*/(\w+)\.jl( \d+\.\d s)?$" =>
                s"\1 \2") => endswith(line, " s")
            for line in output if startswith(line, "TEST_FILE ") && !startswith(line, "TEST_FILE scope ")]
        (; ok, code=process.exitcode, text, scopes, states=first.(lines),
            timed=first.(Base.filter(last, lines)))
    end
end

@testset "a new file in test/ must be listed before any files run" begin
    mktempdir() do dir
        for name in ("run.jl", "groups.jl", "groups.toml")
            cp(joinpath(@__DIR__, name), joinpath(dir, name))
        end
        first_file = joinpath(dir, "run_check.jl")
        new_file = joinpath(dir, "new_test.jl")
        write(first_file, "println(\"ran first\")")
        write(new_file, "println(\"ran new\")")
        cmd = `$(Base.julia_cmd()) --startup-file=no $(joinpath(dir, "run.jl"))`
        out = IOBuffer()
        @test !success(pipeline(`$cmd $first_file $new_file`; stdout=out, stderr=out))
        text = String(take!(out))
        @test !occursin("TEST_FILE", text)
        @test occursin("test-new-test = [\"new_test.jl\"]", text)
        @test occursin("ran first", read(`$cmd $first_file`, String))
    end
end

@testset "each file's state goes out as it happens" begin
    run = run_toys("vegetable.jl", "red.jl", "throws.jl", "fruit.jl")
    @test !run.ok
    @test run.states == ["queued vegetable", "queued red", "queued throws", "queued fruit",
        "start vegetable", "passed vegetable", "start red", "failed red",
        "start throws", "failed throws", "start fruit", "passed fruit"]
    @test run.timed == ["passed vegetable", "failed red", "failed throws", "passed fruit"]
    @test run.scopes == ["vegetable.jl full", "red.jl full", "throws.jl full", "fruit.jl full"]
    @test occursin("toy failure", run.text)
    # The shared package loads after the queue is known and before the first file.
    position(text) = first(findfirst(text, run.text))
    @test position("TEST_FILE queued") < position("loaded ToyShared") < position("TEST_FILE start")
end

@testset "a file's later sets run after a failed one, until three have failed" begin
    run = run_toys("bruised.jl:plum,pear,fig", "vegetable.jl")
    @test !run.ok
    @test run.states[3:end] == ["start bruised", "failed bruised", "start vegetable", "passed vegetable"]
    @test run.scopes == ["bruised.jl partial", "vegetable.jl full"]
    @test occursin("ended plum", run.text) && occursin("ran pear", run.text) &&
        occursin("toy fig", run.text)
    @test occursin("failed sets: \"plum\", \"fig\"", run.text)
    whole = run_toys("bruised.jl")
    @test !whole.ok
    @test whole.scopes == ["bruised.jl full"]
    @test occursin("ran date", whole.text) && !occursin("ran lime", whole.text)
    first_only = run_toys("bruised.jl"; failfast=true)
    @test !first_only.ok
    @test occursin("ran plum", first_only.text)
    @test !occursin("ended plum", first_only.text) && !occursin("ran pear", first_only.text)
end

@testset "a file can check that a package is absent before it imports it" begin
    run = run_toys("absent.jl")
    @test run.ok
    @test run.states == ["queued absent", "start absent", "passed absent"]
end

@testset "a file's own filters choose its sets and leave the other files whole" begin
    run = run_toys("fruit.jl:orange", "vegetable.jl")
    @test run.ok
    @test run.scopes == ["fruit.jl partial", "vegetable.jl full"]
    @test !occursin("ran apple", run.text)
    @test occursin("ran orange", run.text) && occursin("ran leek", run.text)
    both = run_toys("fruit.jl:orange, apple")
    @test both.ok && occursin("ran apple", both.text) && occursin("ran orange", both.text)
    # The filters may be longer than a file name may be (255 bytes on Linux).
    long = run_toys(string("fruit.jl:", repeat("no such set,", 30), "orange"))
    @test long.ok && !occursin("ran apple", long.text) && occursin("ran orange", long.text)
    # A filter that matches nothing in its file is an error of that file alone.
    none = run_toys("fruit.jl:pear", "vegetable.jl")
    @test !none.ok
    @test none.states[3:end] == ["start fruit", "failed fruit", "start vegetable", "passed vegetable"]
    @test none.scopes == ["fruit.jl partial", "vegetable.jl full"]
end

@testset "filters for a file that cannot choose its sets stop the run" begin
    run = run_toys("vegetable.jl", "red.jl:red")
    @test !run.ok
    @test occursin("red.jl has no `@stestset`", run.text) && occursin("\"red\"", run.text)
    @test isempty(run.states) && !occursin("ran leek", run.text)
end

@testset "BRM_TEST_FILTER skips a file without a match" begin
    run = run_toys("fruit.jl", "vegetable.jl"; filter="leek")
    @test run.ok
    @test run.states[3:end] == ["start fruit", "skipped fruit", "start vegetable", "passed vegetable"]
    @test run.timed == ["passed vegetable"]
    @test run.scopes == ["vegetable.jl partial"]
    @test !run_toys("fruit.jl", "vegetable.jl"; filter="pear").ok
end

@testset "timing scope follows each file's effective filters" begin
    both = run_toys("fruit.jl:apple", "plain.jl"; filter=" orange, , ")
    @test both.ok && occursin("ran apple", both.text) && occursin("ran orange", both.text)
    @test both.scopes == ["fruit.jl partial", "plain.jl full"]
    repeated = run_toys("fruit.jl:apple", "fruit.jl"; filter=" , ")
    @test repeated.ok
    @test repeated.scopes == ["fruit.jl partial", "fruit.jl full"]
    early = run_toys("early.jl:late", "early.jl")
    @test !early.ok && occursin("before filter setup", early.text)
    @test early.timed == ["failed early", "failed early"]
    @test early.scopes == ["early.jl full"]
    env = run_toys("early.jl", "bruised.jl"; filter="plum")
    @test !env.ok && env.timed == ["failed early", "failed bruised"]
    @test env.scopes == ["bruised.jl partial"]
end

@testset "nested modules report to their file, once per attempt" begin
    whole = run_toys("nested.jl")
    @test whole.code == 1 && whole.timed == ["failed nested"]
    @test occursin("failed sets: \"bad\"", whole.text) && occursin("ran good", whole.text)
    @test whole.scopes == ["nested.jl full"]
    twice = run_toys("nested.jl:bad", "nested.jl:good")
    @test twice.code == 1 && twice.timed == ["failed nested", "passed nested"]
    @test twice.scopes == ["nested.jl partial", "nested.jl partial"]
    selected = run_toys("nested.jl:good")
    @test selected.code == 0 && selected.timed == ["passed nested"]
    @test selected.scopes == ["nested.jl partial"]
    miss = run_toys("nested.jl:absent")
    @test miss.code == 1 && miss.timed == ["failed nested"]
    @test miss.scopes == ["nested.jl partial"]
    skipped = run_toys("nested.jl"; filter="absent")
    @test skipped.code == 1 && last(skipped.states) == "skipped nested"
    @test isempty(skipped.timed) && isempty(skipped.scopes)
    mixed = run_toys("nested.jl", "plain.jl"; filter="absent")
    @test mixed.code == 0 && mixed.timed == ["passed plain"]
    @test "skipped nested" in mixed.states
    siblings = run_toys("siblings.jl")
    @test siblings.code == 1 && siblings.timed == ["failed siblings"]
    @test occursin("failed sets: \"first\"", siblings.text) && occursin("ran second", siblings.text)
    second = run_toys("siblings.jl"; filter="second")
    @test second.code == 0 && second.scopes == ["siblings.jl partial"]
    stale = run_toys("unreported.jl")
    @test stale.code == 1 && stale.timed == ["failed unreported"]
    @test occursin("no testset report", stale.text)
end

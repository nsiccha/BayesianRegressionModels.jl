# Run one whole group using the same file runner as a manual test command.
include("groups.jl")
let config = TestGroups.read_groups(), name = only(ARGS)
    haskey(config["groups"], name) || error("Unknown test group $(repr(name))")
    isempty(strip(get(ENV, "BRM_TEST_FILTER", ""))) ||
        error("Unset BRM_TEST_FILTER to run a whole group")
    required = TestGroups.threads(config, name)
    Threads.nthreads() >= required || error("The $name group needs --threads=$required")
    if TestGroups.environment(config, name) in ("jax", "inference")
        isfile(get(ENV, "RK_JAX_PYTHON", "")) || error("Set RK_JAX_PYTHON for the $name group")
        ENV["BRM_JAX_REQUIRE"] = "1"
    end
    append!(empty!(ARGS), joinpath.(@__DIR__, config["groups"][name]))
end
include("run.jl")

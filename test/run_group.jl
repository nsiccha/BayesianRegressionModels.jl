# One process of a validated job, or a single group named locally.
include("groups.jl")
let config = TestGroups.read_groups(), name = only(ARGS)
    owner = TestGroups.owners(config)
    files = TestGroups.select(config, name, owner)
    group = owner[first(files)]
    all(f -> owner[f] == group, files) || error("Run each group in a separate Julia process")
    profile, required = TestGroups.requirements(config, group)
    isempty(strip(get(ENV, "BRM_TEST_FILTER", ""))) ||
        error("Unset BRM_TEST_FILTER to run a whole group")
    Threads.nthreads() >= required || error("The $name group needs --threads=$required")
    if profile in ("jax", "inference")
        isfile(get(ENV, "RK_JAX_PYTHON", "")) || error("Set RK_JAX_PYTHON for the $name group")
        ENV["BRM_JAX_REQUIRE"] = "1"
    end
    append!(empty!(ARGS), joinpath.(@__DIR__, files))
end
include("run.jl")

# From the repository root:
#   julia --startup-file=no --project=test research/eight_schools_centering/plots/bootstrap.jl [PLOTSENV]
#
# Including the test bootstrap defines its pins and helpers without running it.
include(joinpath(@__DIR__, "..", "..", "..", "test", "setup_env.jl"))

function plot_pins(plots=TOML.parsefile(joinpath(@__DIR__, "Project.toml")))
    brm = TOML.parsefile(joinpath(REPO, "Project.toml"))
    # Select repositories, not just packages. WarmupHMC also needs Pathfinder,
    # PrecompileTools, RecipesBase (Plots) and the two Optimization subpackages.
    names = union(keys(plots["deps"]), keys(plots["extras"]), keys(brm["deps"]),
        ("Pathfinder", "PrecompileTools", "Plots", "Optimization"))
    pins = filter(pin -> first(pin) in names, PINS)

    # Julia 1.10 ignores [sources]. Include repositories specific to the
    # renderer as well as the shared pins. Optimization is already above.
    for (name, source) in plots["sources"]
        haskey(source, "url") || continue
        name in ("OptimizationBase", "OptimizationOptimJL") && continue
        any(pin -> first(pin) == name, pins) && continue
        push!(pins, (name, source["url"], source["rev"]))
    end
    return pins
end

function ensure_plot_project(env)
    project = joinpath(env, "Project.toml")
    isfile(project) && return
    mkpath(env)
    # A separate environment can be anywhere relative to the BRM checkout.
    template = TOML.parsefile(joinpath(@__DIR__, "Project.toml"))
    template["sources"]["BayesianRegressionModels"]["path"] = REPO
    open(project, "w") do io
        TOML.print(io, template)
    end
end

function setup_plots(env=@__DIR__)
    env = abspath(env)
    ensure_plot_project(env)
    setup_environment(env, pinned_package_paths(plot_pins()))
    println("eight_schools_plots_bootstrap_complete\t", env)
    return nothing
end

if abspath(PROGRAM_FILE) == @__FILE__
    setup_plots(isempty(ARGS) ? (@__DIR__) : ARGS[1])
end

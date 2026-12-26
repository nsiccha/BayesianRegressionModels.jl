# From the repository root:
#   julia --startup-file=no --project=test research/eight_schools_centering/plots/bootstrap.jl [PLOTSENV]
#
# Including the test bootstrap defines its pins and helpers without running it.
include(joinpath(@__DIR__, "..", "..", "..", "test", "setup_env.jl"))

function plot_pins(plots=TOML.parsefile(joinpath(@__DIR__, "Project.toml")))
    brm = TOML.parsefile(joinpath(REPO, "Project.toml"))
    # WarmupHMC and Enzyme also need these pinned packages.
    names = union(keys(plots["deps"]), keys(plots["extras"]), keys(brm["deps"]),
        ("Pathfinder", "PrecompileTools", "RecipesBase", "OptimizationBase",
         "OptimizationOptimJL", "EnzymeCore"))
    pins = filter(pin -> pin.name in names, source_pins())

    # Julia 1.10 ignores [sources]. Include repositories specific to the
    # renderer as well as the shared pins.
    return vcat(pins, filter(pin -> !any(p -> p.name == pin.name, pins), source_pins(plots)))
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

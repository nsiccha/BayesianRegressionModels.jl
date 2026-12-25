# Public environment for declaring models and exporting Stan.
# Julia 1.10 ignores [sources], so develop the public source closure together.
using Pkg, TOML

function setup_start()
    root = normpath(joinpath(@__DIR__, "../.."))
    release = TOML.parsefile(joinpath(root, "Project.toml"))["sources"]
    test = TOML.parsefile(joinpath(root, "test", "Project.toml"))["sources"]
    paths = [root]
    for name in ("PowerScaling", "ReparametrizableDistributions", "Distributions",
            "SpecialFunctions", "StatsFuns", "StanBlocks", "MutatingFunctions", "Treebars",
            "RecipesBase", "PrecompileTools")
        # The release table names a branch for SpecialFunctions and StatsFuns
        # (`dogfood`, as the pinned Distributions declares them); this
        # environment takes the test environment's exact commit instead.
        source = get(release, name, nothing)
        if source === nothing || !occursin(r"^[0-9a-f]{40}$", source["rev"])
            source = test[name]
        end
        revision = source["rev"]
        path = joinpath(@__DIR__, ".sources", "$name-$revision")
        if !isdir(path)
            mkpath(dirname(path))
            run(`git clone --no-checkout $(source["url"]) $path`)
            run(`git -C $path checkout --detach $revision`)
        end
        strip(read(`git -C $path rev-parse HEAD`, String)) == revision ||
            error("$name checkout differs from the declared revision: $path")
        push!(paths, joinpath(path, get(source, "subdir", "")))
    end
    project_file = joinpath(@__DIR__, "Project.toml")
    project_bytes = read(project_file)
    project = TOML.parse(String(copy(project_bytes)))
    delete!(project, "sources")
    try
        # Exact local checkouts replace URL sources for this resolve on
        # Julia 1.11+, which rejects both specifications for one package.
        open(project_file, "w") do io
            TOML.print(io, project)
        end
        Pkg.activate(@__DIR__)
        Pkg.develop([PackageSpec(path=path) for path in paths])
        Pkg.instantiate()
    finally
        write(project_file, project_bytes)
    end
    return nothing
end

abspath(PROGRAM_FILE) == (@__FILE__) && setup_start()

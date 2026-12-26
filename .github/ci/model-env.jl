# Resolve the test project's pins in an empty, job-local environment.
using Downloads, SHA
include(joinpath(@__DIR__, "..", "..", "test", "setup_env.jl"))
project = TOML.parsefile(joinpath(TESTENV, "Project.toml"))
if ENV["BRM_PROFILE"] == "estimators"
    brm = TOML.parsefile(joinpath(REPO, "Project.toml"))
    project["deps"]["NLMEEstimation"] = brm["weakdeps"]["NLMEEstimation"]
    project["sources"]["NLMEEstimation"] = brm["sources"]["NLMEEstimation"]
elseif ENV["BRM_PROFILE"] == "plots"
    plots = TOML.parsefile(joinpath(REPO, "research", "adaptive_centering", "plots", "Project.toml"))
    @assert plots["sources"]["AlgebraOfVega"]["rev"] == project["sources"]["AlgebraOfVega"]["rev"]
    for package in ("AlgebraOfGraphics", "CairoMakie")
        project["deps"][package] = plots["deps"][package]
    end
elseif ENV["BRM_PROFILE"] == "epirenewal"
    # The example's tests include its source and need the BRM test dependencies.
    # Check that its own pins and declared dependencies agree before resolving.
    example = joinpath(REPO, "examples", "EpiRenewal")
    epi = TOML.parsefile(joinpath(example, "Project.toml"))
    for (name, uuid) in epi["deps"]
        @assert project["deps"][name] == uuid
    end
    for (name, source) in epi["sources"]
        if haskey(source, "path")
            @assert samefile(joinpath(example, source["path"]), joinpath(TESTENV, project["sources"][name]["path"]))
        else
            @assert source["rev"] == project["sources"][name]["rev"]
        end
    end
    merge!(project["compat"], epi["compat"])
end
paths = pinned_package_paths(source_pins(project))
delete!(project, "sources")
env = only(ARGS)
mkdir(env)
open(io -> TOML.print(io, project), joinpath(env, "Project.toml"), "w")
Pkg.activate(env)
Pkg.develop([PackageSpec(path=path) for path in sort!(collect(values(paths)))])
Pkg.instantiate(; allow_autoprecomp=false)
deps = Pkg.dependencies()
for (name, path) in paths
    samefile(deps[Base.UUID(project["deps"][name])].source, path) || error("Wrong checkout of $name")
end

# Use the public installer in the pinned Enzyme.jl checkout. Verify the
# release archive itself before handing its tree to the installer, even
# when an artifact cache or package server is available.
tools = joinpath(paths["Enzyme"], "deps", "dogfood-libenzyme")
spec = TOML.parsefile(joinpath(tools, "bundle.toml"))
name = "libenzyme-$(spec["commit"])-llvm15-x86_64-linux-gnu"
binding = TOML.parsefile(joinpath(tools, "Artifacts.toml"))[name]
asset = only(binding["download"])
digest = "6d6b9d242f8dc1d5d1dcd24a6a8bef8711df7986f0f16982b00baf575626ab3e"
asset["sha256"] == digest || error("Review the new Enzyme release before testing")
tree = mktempdir() do dir
    archive = Downloads.download(asset["url"], joinpath(dir, "libenzyme.tar.gz"))
    bytes2hex(open(sha256, archive)) == digest || error("Wrong libEnzyme archive")
    println("Verified libEnzyme archive SHA256 ", digest)
    Pkg.Artifacts.create_artifact() do dest
        run(`tar -xzf $archive -C $dest`)
    end
end
string(tree) == binding["git-tree-sha1"] || error("Wrong libEnzyme artifact tree")
# The test package store is read-only. Let Pkg write the installer's
# manifest in a temporary project, keeping the installer in its checkout
# so it can check both source paths and read its own artifact metadata.
mktempdir() do helper
    cp(joinpath(tools, "Project.toml"), joinpath(helper, "Project.toml"))
    install = """
        using Pkg
        Pkg.instantiate(; allow_autoprecomp=false)
        include(ARGS[1])
        DogfoodArtifact.install(ARGS[2])
        """
    run(`$(Base.julia_cmd()) --startup-file=no --project=$helper -e $install
        $(joinpath(tools, "artifact_install.jl")) $env`)
end

# Preferences take effect on the next Julia start.
if ENV["BRM_PROFILE"] in ("models", "jax", "inference")
    # The checkpoint tests start fresh Julia processes with --project=test.
    # All developed paths are absolute and both projects have the same deps.
    for file in ("Manifest.toml", "LocalPreferences.toml")
        cp(joinpath(env, file), joinpath(TESTENV, file))
    end
end
open(ENV["GITHUB_ENV"], "a") do io
    println(io, "BRM_ENZYME_TOOLS=", tools)
    println(io, "BRM_LIBENZYME=", joinpath(Pkg.Artifacts.artifact_path(tree), spec["commit"], "llvm15"))
end

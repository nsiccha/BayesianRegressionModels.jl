# Rebuild the test environment.
#
#     julia --project=test test/setup_env.jl
#
# The test env pins external source dependencies plus the unregistered
# BRM root itself. Each pinned package is materialized at a specific GitHub
# COMMIT in this host's store (`test_package_store()`, outside the checkout);
# there is NO dependence on any shared `~/github/nsiccha/<pkg>` checkout. A
# full-SHA revision is branch-independent, so it does not matter that several of
# these live on a `dev`/`devibe` branch rather than `main`; the commit only has to
# be pushed to GitHub, except fleet revisions and unpublished review candidates,
# which are materialized from their host mirrors (`package_mirror`).
#
# The store is what lets a fresh worktree or job reuse compiled images: Julia
# rejects an image built from another source path, so a dependency under the
# checkout rebuilt with its whole reverse closure every time. Only BRM itself and
# its extensions rebuild now, whose source really is this checkout's. Develop the
# store's real path: an image built through a symlink in the checkout records that
# path and dies with the checkout. Its checkouts are read-only and never rewritten
# (a fresh mtime rejects an image too), and evicted after two unused weeks.
#
# Enzyme is the ecosystem's `dogfood` line (user pick on decision
# `BayesianRegressionModels/decisions/2026-10-28T15-34-11-008-0n0kgfh`): reviewed
# repairs no registered release carries, which BRM's RK cell gradients need. Its
# commits are materialized from the KB hosts' Enzyme mirror (`package_mirror`) when
# available, and it runs against its own libEnzyme build
# (`deps/dogfood_libenzyme.toml`). `apply_dogfood_libenzyme()` checks the host
# and Julia version and points `Enzyme_jll` at the matching build
# through the KB resolver's own step, and refuses where there is none: the
# stock library gives wrong Reverse gradients the build fixes (skill
# `enzyme-use`).
#
# ReactiveKernels contributes seven developed paths from ONE pinned checkout: the
# monorepo root and its nested packages, which have no standalone repos.
# `ReactiveKernelsPPL` has its own repository and its own pin.
#
# All developed paths enter ONE `Pkg.develop` call on EVERY Julia version we run.
# The pins are the `[sources]` of `test/Project.toml`, which this script reads.
# On 1.11+ Pkg would also resolve them itself; on **1.10, which is what this suite runs
# on, `[sources]` is IGNORED**, so a bare `Pkg.resolve()` fails with
#
#     ERROR: expected package `Treebars [e1e568c4]` to be registered
#
# an error that looks like a missing registry rather than a version-gated
# feature. This script is the version-independent answer.
#
# Bumping a pin is a deliberate edit of its `rev` in test/Project.toml, reviewed
# like any other change — not a silent consequence of whatever a shared checkout
# drifted to.
#
# It is idempotent — re-running it validates/reuses the exact cached checkouts —
# so it is safe to run before any suite when unsure of the env's state.
using Pkg, TOML

include("dependency_floors.jl")

const REPO = dirname(@__DIR__)
const TESTENV = @__DIR__

# The pinned dependencies, read from the `[sources]` of `project`: one entry per
# package, with its repository, its full revision and its directory there (`""`
# for the root). Packages of one repository share its checkout.
function source_pins(project=TOML.parsefile(joinpath(TESTENV, "Project.toml")))
    pins = [(; name, repository=repository_name(source["url"]), url=source["url"],
               rev=source["rev"], subdir=get(source, "subdir", ""))
            for (name, source) in project["sources"] if haskey(source, "url")]
    return sort!(pins; by=pin -> pin.name)
end
repository_name(url) = replace(basename(url), r"(\.jl)?(\.git)?$" => "")

# Derive every host mirror from the repository so newly added dependencies also
# avoid a public clone when their exact revision is already available locally.
# The resolver falls back to the public origin if the mirror or revision is absent.
package_mirror(repository) = joinpath(homedir(), ".local", "state", "kb-agents",
    "git-mirrors", "$repository.jl.git")

# The KB resolver's dogfood-libEnzyme step, printed by the public
# `dogfood_libenzyme_program` of Claude's `lib-resolve.sh` (the one
# implementation; skill enzyme-use, "Bringing dogfood into an environment"
# step 4, whose LOCKSTEP note names this consumer): it reads the developed
# Enzyme's `deps/dogfood_libenzyme.toml`, checks this host's build against its
# SHA256SUMS, writes `Enzyme_jll`'s library paths into the ignored
# `test/LocalPreferences.toml`, and errors where the build is missing.
function apply_dogfood_libenzyme()
    lib = get(ENV, "BRM_TEST_KB_RESOLVER",
        joinpath(homedir(), "github", "nsiccha", "Claude", "lib-resolve.sh"))
    isfile(lib) || error("""
        The pinned Enzyme is the dogfood line, which runs against its own
        libEnzyme build; only the KB resolver ($lib, missing here) applies it.
        Set BRM_TEST_KB_RESOLVER to Claude's lib-resolve.sh, or run on a KB
        fleet host that has the build (skill enzyme-use).""")
    step = read(Cmd(["bash", "-c",
        "source \"\$1\" >/dev/null && dogfood_libenzyme_program resolve", "_", lib]), String)
    include_string(Main, step, "dogfood_libenzyme")
    return nothing
end

# Julia 1.11+ rejects a URL source alongside a path develop of the same
# package. Resolve in a disposable copy so even a hard stop leaves the
# authored pins and comments intact. Only publish the resulting manifest.
function with_resolve_project(f, testenv)
    project = TOML.parsefile(joinpath(testenv, "Project.toml"))
    delete!(project, "sources")
    manifest = Pkg.Types.manifestfile_path(testenv)
    mktempdir(testenv; prefix=".resolve-") do dir
        open(joinpath(dir, "Project.toml"), "w") do io
            TOML.print(io, project)
        end
        # Preserve the existing resolution on reruns. The developed paths
        # are absolute, so they still name the same checkouts in either place.
        staged = joinpath(dir, "Manifest.toml")
        isfile(manifest) && cp(manifest, staged)
        Pkg.activate(f, dir)
        Base.Filesystem.rename(staged, manifest)
    end
    return nothing
end

# Tests and the eight-schools renderer share the same source revisions,
# checkout layout and staged resolution. Only the tests need the RK packages.
function pinned_package_paths(pins)
    store = test_package_store()
    paths = Dict("BayesianRegressionModels" => REPO)
    for (; name, repository, url, rev, subdir) in pins
        paths[name] = joinpath(resolve_git_revision_checkout(
            repository,
            rev;
            cache_root=store,
            mirror=package_mirror(repository),
            origin=url,
            subdir,
        ), subdir)
    end
    # Before the precompile, which a run's time limit can stop. This run's pins
    # were just marked used, so they are safe.
    evict_unused_checkouts!(store)
    return paths
end

# A manifest from an earlier run can still develop a package that `[sources]` no
# longer names, at that run's checkout. SciMLBase moved back to the registry this
# way, and its old checkout is below the version the environment now requires.
# Dropping path and version lets Pkg choose a registered release. Checkouts
# outside `store` are the user's own and stay.
function release_unpinned_checkouts!(manifest, paths; store=test_package_store())
    isfile(manifest) || return String[]
    data = TOML.parsefile(manifest)
    released = String[]
    for (name, entries) in get(data, "deps", Dict{String,Any}()), entry in entries
        haskey(paths, name) && continue
        startswith(get(entry, "path", ""), joinpath(store, "")) || continue
        delete!(entry, "path")
        delete!(entry, "version")
        push!(released, name)
    end
    isempty(released) || open(io -> TOML.print(io, data), manifest, "w")
    return sort!(released)
end

function setup_environment(env, paths)
    with_resolve_project(env) do
        release_unpinned_checkouts!(Pkg.Types.EnvCache().manifest_file, paths)
        Pkg.develop(PackageSpec[
            PackageSpec(path=path) for (_name, path) in sort!(collect(paths))
        ])
        Pkg.instantiate(; allow_autoprecomp=false)
    end

    # Apply preferences and precompile in the actual environment.
    # Instantiating again would reintroduce the authored URL sources.
    Pkg.activate(env)
    apply_dogfood_libenzyme()
    Pkg.precompile(; already_instantiated=true)
    return nothing
end

main() = setup_environment(TESTENV, pinned_package_paths(source_pins()))

if abspath(PROGRAM_FILE) == @__FILE__
    main()
end

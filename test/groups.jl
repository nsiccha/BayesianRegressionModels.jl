# Selection is shared by the Actions matrix and test/run_group.jl. Only stdlibs
# are available while planning, before resolving any test dependencies.
module TestGroups

using TOML

const ENVIRONMENTS = ("models", "stdlib", "jax", "inference", "estimators", "plots")
const TARGET_SECONDS = 150 * 60  # Leave half an hour for setup in a three-hour job.

function check_listed(config, files)
    listed = Set(config["support"]["files"])
    for section in ("groups", "host"), entries in values(config[section])
        union!(listed, entries)
    end
    for file in files
        file in listed && continue
        key = replace(lowercase(first(splitext(file))), r"[^a-z0-9]+" => "-")
        error("Unassigned test $file. Add it to a suitable group in test/groups.toml ",
              "or add this line under [groups] for a new group:\n",
              "test-$key = [$(repr(file))]")
    end
end

function validate(config, files)
    groups = config["groups"]
    isempty(groups) && error("No test groups defined")
    owners = Dict{String,String}()
    function register(name, entries)
        entries isa Vector{String} && !isempty(entries) || error("Expected files in $name")
        for file in entries
            occursin(r"^[A-Za-z0-9_]+\.jl\z", file) || error("Invalid file name $(repr(file))")
            haskey(owners, file) && error("$file occurs in both $(owners[file]) and $name")
            owners[file] = name
        end
    end
    for (name, entries) in groups
        occursin(r"^[a-z][a-z0-9-]*\z", name) && name ∉ ("all", "rest") ||
            error("Invalid test group $(repr(name))")
        register(name, entries)
    end
    for (file, seconds) in config["seconds"]
        haskey(owners, file) || error("Unknown GitHub test $file in [seconds]")
        seconds isa Union{Int,Float64} && isfinite(seconds) && seconds >= 0 ||
            error("Invalid duration for $file")
    end
    for (reason, entries) in config["host"]
        isempty(strip(reason)) && error("Missing reason for host tests")
        register("host ($reason)", entries)
    end
    register("support", config["support"]["files"])
    check_listed(config, files)
    extra = setdiff(keys(owners), files)
    isempty(extra) || error("Unknown files $extra in test/groups.toml")
    for (section, allowed) in (("environment", ENVIRONMENTS), ("threads", (1, 2, 4)))
        for (name, setting) in config[section]
            haskey(groups, name) || error("Unknown group $name in [$section]")
            setting isa Union{String,Int64} && setting in allowed ||
                error("Invalid $section for $name")
        end
    end
    config
end

manifest() = TOML.parsefile(joinpath(@__DIR__, "groups.toml"))
read_groups() = validate(manifest(), filter(endswith(".jl"), readdir(@__DIR__)))

environment(config, group) = get(config["environment"], group, "models")
threads(config, group) = get(config["threads"], group, 1)
requirements(config, group) = (environment(config, group), threads(config, group))
owners(config) = Dict(file => name for (name, files) in config["groups"] for file in files)

# Resolve the complete request before scheduling any work. A group and one of
# its members would run the same file twice, just like repeating that member.
function select(config, request, owner=owners(config))
    groups = config["groups"]
    files = String[]
    seen = Set{String}()
    for name in split(request, '+')
        if !haskey(groups, name) && !haskey(owner, name)
            for (reason, entries) in config["host"]
                name in entries && error("Run $name on a suitable host. It $reason.")
            end
            name in config["support"]["files"] && error("$name is a support file")
            error("Missing or unknown test selection $(repr(name)). Name groups or .jl files ",
                  "from [groups] in test/groups.toml joined with +, or explicitly request all.")
        end
        for file in get(groups, name, (name,))
            file in seen && error("Repeated test $file")
            push!(seen, file)
            push!(files, file)
        end
    end
    files
end

# Only a direct top-level include of a literal sibling can stand in for
# running that file. Never evaluate test code while planning. In particular,
# leave conditional calls, expression transforms and filtered runs alone.
function whole_includes(source)
    files = String[]
    occursin("include", source) || return files
    occursin(r"\b(ARGS|BRM_TEST_FILTER)\b", source) && return files
    for expr in Meta.parseall(source).args
        Meta.isexpr(expr, :call, 2) && expr.args[1] == :include || continue
        path = expr.args[2]
        if Meta.isexpr(path, :call, 3) && path.args[1] == :joinpath
            dir = path.args[2]
            Meta.isexpr(dir, :macrocall, 2) && dir.args[1] == Symbol("@__DIR__") || continue
            path = path.args[3]
        end
        path isa String && basename(path) == path && push!(files, path)
    end
    files
end

# If A includes B and B includes C, running A covers both. Reject cycles
# instead of silently removing every script in one from the full run.
function entrypoints(config, dir=@__DIR__)
    owner = owners(config)
    roots = Set(keys(owner))
    active, visited = Set{String}(), Set{String}()
    function visit(file)
        file in visited && return
        file in active && error("Circular test include at $file")
        push!(active, file)
        for child in whole_includes(read(joinpath(dir, file), String))
            haskey(owner, child) || continue
            requirements(config, owner[file]) == requirements(config, owner[child]) || continue
            delete!(roots, child)
            visit(child)
        end
        delete!(active, file)
        push!(visited, file)
    end
    foreach(visit, keys(owner))
    roots
end

# Estimate only the unmeasured files. Across the first whole-file runs the
# median was about 30 s/kB. Allow at least two minutes for a small file.
function allowance(config, file)
    get(config["seconds"], file) do
        max(120, 0.03 * filesize(joinpath(@__DIR__, file)))
    end
end

# One batch (Julia process) per selected group. Select individual files in
# their group's declared order, regardless of the order in the request.
function batches(config, request)
    groups = config["groups"]
    selected = request == "all" ? entrypoints(config) : Set(select(config, request))
    result = NamedTuple[]
    for name in sort!(collect(keys(groups)))
        files = intersect(groups[name], selected)
        isempty(files) && continue
        batch = files == groups[name] ? name : join(files, '+')
        seconds = sum(f -> allowance(config, f), files)
        push!(result, (; batch, seconds, setup=requirements(config, name)))
    end
    sort!(result; by=b -> b.seconds, rev=true)
end

# First fit, longest group first. The workflow limits concurrency. Limiting
# the number of jobs here could force a large request past the job timeout.
function plan(config, request)
    jobs = Vector{NamedTuple}[]
    duration(job) = sum(b -> b.seconds, job)
    for batch in batches(config, request)
        i = findfirst(jobs) do job
            first(job).setup == batch.setup && duration(job) + batch.seconds <= TARGET_SECONDS
        end
        isnothing(i) ? push!(jobs, [batch]) : push!(jobs[i], batch)
    end
    length(jobs) <= 256 || error("Too many jobs for one Actions matrix")
    sort!(jobs; by=duration, rev=true)
    map(enumerate(jobs)) do (index, job)
        profile, threads = first(job).setup
        names = [b.batch for b in job]
        group = length(names) == 1 && haskey(config["groups"], only(names)) ?
            only(names) : "$profile-$(threads)t-$index"
        (; group, profile, threads, batches=names)
    end
end

# Group, file and profile names have a restricted alphabet. No raw input
# reaches the JSON or shell. Each space-separated batch is one Julia process.
function matrix(config, request)
    rows = map(plan(config, request)) do job
        batches = join(job.batches, ' ')
        """{"group":"$(job.group)","profile":"$(job.profile)","threads":$(job.threads),"batches":"$batches"}"""
    end
    """{"include":[$(join(rows, ","))]}"""
end

end

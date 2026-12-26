# Selection is shared by the Actions matrix and test/run_group.jl. Only stdlibs
# are available while planning, before resolving any test dependencies.
module TestGroups

using TOML

const ENVIRONMENTS = ("models", "stdlib", "jax", "inference", "estimators", "plots")
const MAX_JOBS = 10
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
    selected = request == "all" ? nothing : Set(select(config, request))
    result = NamedTuple[]
    for name in sort!(collect(keys(groups)))
        files = selected === nothing ? groups[name] : intersect(groups[name], selected)
        isempty(files) && continue
        batch = files == groups[name] ? name : join(files, '+')
        seconds = sum(f -> allowance(config, f), files)
        push!(result, (; batch, seconds, setup=requirements(config, name)))
    end
    sort!(result; by=b -> b.seconds, rev=true)
end

# First fit, longest group first. Reserve one machine per required setup.
# A narrow request has at most ten machines total. A full run can queue
# more jobs, with the workflow still limiting simultaneous jobs to ten.
function plan(config, request)
    work = batches(config, request)
    setups = unique(b.setup for b in work)
    limit = request == "all" ? 256 : MAX_JOBS
    length(setups) <= limit || error("Select fewer environments or thread counts")
    jobs = [String[] for _ in setups]
    seconds = zeros(length(jobs))
    for b in work
        compatible = findall(==(b.setup), setups)
        i = findfirst(j -> isempty(jobs[j]) || seconds[j] + b.seconds <= TARGET_SECONDS, compatible)
        if i !== nothing
            j = compatible[i]
        elseif length(jobs) < limit
            push!(setups, b.setup)
            push!(jobs, String[])
            push!(seconds, 0)
            j = length(jobs)
        else
            j = argmin(k -> seconds[k], compatible)
        end
        push!(jobs[j], b.batch)
        seconds[j] += b.seconds
    end
    map(sortperm(seconds; rev=true)) do j
        profile, threads = setups[j]
        group = length(jobs[j]) == 1 && haskey(config["groups"], only(jobs[j])) ?
            only(jobs[j]) : "$profile-$(threads)t-$j"
        (; group, profile, threads, batches=jobs[j])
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

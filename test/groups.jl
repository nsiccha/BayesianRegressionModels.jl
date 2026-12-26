# Selection is shared by the Actions matrix and test/run_group.jl. Only stdlibs
# are available while planning, before resolving any test dependencies.
module TestGroups

using TOML

const ENVIRONMENTS = ("models", "stdlib", "jax", "inference", "estimators", "plots")

function validate(config, files)
    groups = config["groups"]
    isempty(groups) && error("No test groups defined")
    length(groups) <= 256 || error("Too many groups for one Actions matrix")
    owners = Dict{String,String}()
    function register(name, entries)
        entries isa Vector{String} && !isempty(entries) || error("Expected files in $name")
        for file in entries
            haskey(owners, file) && error("$file occurs in both $(owners[file]) and $name")
            owners[file] = name
        end
    end
    for (name, entries) in groups
        occursin(r"^[a-z][a-z0-9-]*\z", name) && name != "all" ||
            error("Invalid test group $(repr(name))")
        register(name, entries)
    end
    for (reason, entries) in config["host"]
        isempty(strip(reason)) && error("Missing reason for host tests")
        register("host ($reason)", entries)
    end
    register("support", config["support"]["files"])
    missing = setdiff(files, keys(owners))
    extra = setdiff(keys(owners), files)
    isempty(missing) && isempty(extra) ||
        error("Update test/groups.toml. Unassigned files $missing. Unknown files $extra")
    for (section, allowed) in (("environment", ENVIRONMENTS), ("threads", (1, 2, 4)))
        for (name, setting) in config[section]
            haskey(groups, name) || error("Unknown group $name in [$section]")
            setting isa Union{String,Int64} && setting in allowed ||
                error("Invalid $section for $name")
        end
    end
    config
end

read_groups() = validate(TOML.parsefile(joinpath(@__DIR__, "groups.toml")),
    filter(endswith(".jl"), readdir(@__DIR__)))

function select(config, request)
    groups = config["groups"]
    names = request == "all" ? sort!(collect(keys(groups))) : split(request, '+')
    allunique(names) || error("Repeated test group in $request")
    for name in names
        haskey(groups, name) ||
            error("Unknown test group $(repr(name)). Choose from ", join(sort!(collect(keys(groups))), ", "))
    end
    names
end

environment(config, group) = get(config["environment"], group, "models")
threads(config, group) = get(config["threads"], group, 1)

# Keys and profiles have a restricted alphabet, so no JSON escaping is needed.
function matrix(config, request)
    rows = map(select(config, request)) do name
        profile = environment(config, name)
        count = threads(config, name)
        """{"group":"$name","profile":"$profile","threads":$count}"""
    end
    """{"include":[$(join(rows, ","))]}"""
end

end

# Build every model a set of test files writes, without running their backends.
#
#     BRM_SYNTAX_REPORT=report.tsv julia --project=test tools/syntax_harvest.jl test/a.jl test/b.jl
#     julia tools/explicit_syntax.jl report.tsv
#
# A development aid for migrating a large body of model code to the explicit
# spellings (`tools/explicit_syntax.jl`): running the files as tests would list
# the same statements, hours later.
#
# Each file is evaluated statement by statement and an error only skips its own
# statement, also inside `@testset`, `for`, `let` and `begin` blocks, so a
# model written below a failed line is still built. Backend construction stops
# right after the syntax pass (the pass runs first there), which is what makes
# a file take seconds. The report then lists every statement that 0.3.0
# changes or refuses, of every model the files build: a model the syntax pass
# refuses is listed before it is refused, and counted under `refused`.
#
# A model is only read once something builds it. `model(data) = @brm data begin
# ... end` in a file that never calls `model` is written but not built, and no
# report can list its statements. Such `@brm` blocks are named at the end under
# `not built`, with file and line: build each one with its data in a file of
# your own (`include("models.jl"); model(data)`), and harvest that file too.
# `@brm function` components are read where a model uses them and are not listed.
using BayesianRegressionModels
const BRM = BayesianRegressionModels

struct HarvestStop <: Exception end
Base.showerror(io::IO, ::HarvestStop) = print(io, "harvest: backend construction skipped")

# Every backend resolves prior addresses first; the syntax pass runs just before.
@eval BRM function _brm_resolve_prior_addresses(brmi::BRMI)
    _brm_julia_values(brmi)
    throw($HarvestStop())
end

# Where each `@brm` block the files write has its statements, and which of those
# statements the syntax pass read in a finished model.
const WRITTEN = Dict{Tuple{String,Int},Set{Tuple{String,Int}}}()
const BUILT = Set{Tuple{String,Int}}()
source_file(file) = isfile(string(file)) ? realpath(string(file)) : string(file)
@eval BRM Base.@nospecializeinfer function _brm_julia_values(@nospecialize(brmi::BRMI);
        locations=(), final::Bool=false)
    for (_, file, line) in locations
        isnothing(file) || push!($BUILT, ($source_file(file), line))
    end
    task_local_storage(_BRM_BINDING_SYNTAX, !final) do
        _brm_check_julia_values(brmi, locations, final)
    end
end
is_brm(x) = x === Symbol("@brm") || Meta.isexpr(x, :., 2) && x.args[2] == QuoteNode(Symbol("@brm"))
function collect_written!(x::Expr)
    if x.head === :macrocall && is_brm(x.args[1]) && Meta.isexpr(x.args[end], :block)
        lines = Set((source_file(node.file), Int(node.line))
            for node in x.args[end].args if node isa LineNumberNode)
        isempty(lines) ||
            (WRITTEN[(source_file(x.args[2].file), Int(x.args[2].line))] = lines)
    end
    foreach(collect_written!, x.args)
end
collect_written!(x) = nothing
not_built() = sort!([at for (at, lines) in WRITTEN if isdisjoint(lines, BUILT)])

# A statement no block locates is reported at its caller's line, the first frame
# outside the package. BRM's own test files are inside the package's directory,
# so here only `src/`, `ext/` and this tool are the package.
const OWN_DIRS = (joinpath(pkgdir(BRM), "src"), joinpath(pkgdir(BRM), "ext"), @__DIR__)
@eval BRM function _brm_julia_caller()
    for frame in stacktrace()
        file = string(frame.file)
        (any(dir -> startswith(file, dir), $OWN_DIRS) || !isabspath(file) || frame.line <= 0 ||
            occursin("/julia/base/", file) || occursin("/stdlib/", file)) && continue
        return (file, Int(frame.line))
    end
    ("", 0)
end

const COUNTS = Dict(:statements => 0, :errors => 0, :stops => 0, :refused => 0)
const ERRORS = Dict{String,Int}()

function note(err)
    while err isa LoadError
        err = err.error
    end
    if err isa HarvestStop
        COUNTS[:stops] += 1
    elseif err isa ArgumentError && startswith(err.msg, "@brm: model code follows Julia")
        COUNTS[:refused] += 1
    else
        COUNTS[:errors] += 1
        key = first(split(sprint(showerror, err), '\n'))
        key = length(key) > 160 ? first(key, 160) : key
        ERRORS[key] = get(ERRORS, key, 0) + 1
    end
    nothing
end

# Names a block assigns at its own level, so that a statement wrapped in `try`
# still defines them for the statements below it.
assigned!(names, x) = names
function assigned!(names, x::Expr)
    if x.head === :(=) || x.head in (:(+=), :(-=), :(*=), :(/=))
        target!(names, x.args[1])
    elseif x.head in (:local, :global, :const)
        foreach(arg -> assigned!(names, arg), x.args)
    elseif x.head === :macrocall
        foreach(arg -> assigned!(names, arg), x.args[3:end])
    elseif x.head in (:block, :if, :elseif, :tuple)
        foreach(arg -> assigned!(names, arg), x.args)
    end
    names
end
target!(names, x) = names
target!(names, x::Symbol) = (x === :_ || push!(names, x); names)
function target!(names, x::Expr)
    x.head === :tuple && foreach(arg -> target!(names, arg), x.args)
    x.head === :parameters && foreach(arg -> target!(names, arg), x.args)
    x.head === :(::) && target!(names, x.args[1])
    names
end

is_definition(x) = x isa Expr && (x.head in (:function, :macro, :struct, :module, :using,
    :import, :export, :abstract, :primitive, :const, :global, :local, :toplevel) ||
    x.head === :(=) && x.args[1] isa Expr && x.args[1].head in (:call, :where) ||
    x.head === :macrocall && x.args[1] in (Symbol("@enum"), Symbol("@kwdef"),
        GlobalRef(Core, Symbol("@doc")), Symbol("@inline"), Symbol("@noinline")))

# A block whose statements each run in their own `try`.
function tolerant_block(block::Expr)
    names = Set{Symbol}()
    statements = Any[]
    for statement in block.args
        if statement isa LineNumberNode
            push!(statements, statement)
            continue
        end
        assigned!(names, statement)
        push!(statements, tolerant(statement))
    end
    locals = isempty(names) ? Any[] : Any[Expr(:local, sort!(collect(names))...)]
    Expr(:block, locals..., statements...)
end

guard(body) = :(try
    $body
catch err
    $note(err)
end)

# A check that builds no model is not evaluated: with every backend skipped it
# could only fail, and formatting a failure costs more than building a model.
# A name the file binds to a model, `B = @brm …`, `builder = brm(…)` or
# `make(k) = @brm …`, builds one when it is called: `B(df)` mentions a model as
# much as `@brm` does. Collected over the whole file before it runs.
const MODEL_NAMES = Set{Symbol}()
mentions_model(x) = false
mentions_model(x::Symbol) = x === Symbol("@brm") || x === :brm || x in MODEL_NAMES
mentions_model(x::Expr) = any(mentions_model, x.args)
bound_name(x::Symbol) = x
bound_name(x::Expr) = x.head in (:call, :where, :(::)) && !isempty(x.args) ? bound_name(x.args[1]) :
    x.head === :curly ? bound_name(x.args[1]) : nothing
bound_name(x) = nothing
function collect_models!(x::Expr)
    foreach(collect_models!, x.args)
    if x.head in (:(=), :function) && length(x.args) == 2 && mentions_model(x.args[2])
        name = bound_name(x.args[1])
        name isa Symbol && push!(MODEL_NAMES, name)
    end
    nothing
end
collect_models!(x) = nothing
is_check(x) = x isa Expr && x.head === :macrocall && x.args[1] isa Symbol &&
    startswith(string(x.args[1]), "@test") && x.args[1] !== Symbol("@testset")

# A statement that builds no model and runs inference, a gradient or another
# process is not evaluated either: no model it could build depends on it, and
# it is what would make a file take minutes instead of seconds.
const HEAVY = r"warmup|sample|mcmc|nuts|hmc|pathfinder|optimi[sz]e|smc|svi|saem|focei|laplace|^fit$|^fit_|_fit$|gradient|hessian|jacobian|^run$|julia_cmd|^sleep$|^wait$|^fetch$|spawn|pmap|^solve$|benchmark|^@b(time|enchmark)?$"i
callee(x) = x isa Symbol ? string(x) : x isa Expr && x.head === :. && length(x.args) == 2 &&
    x.args[2] isa QuoteNode ? string(x.args[2].value) : ""
is_heavy(x) = false
is_heavy(x::Expr) = (x.head in (:call, :macrocall) && occursin(HEAVY, callee(x.args[1]))) ||
    any(is_heavy, x.args)
# Only a statement is skipped, never a block around statements: a testset that
# fits a model it builds earlier still builds it, and only the fit is skipped.
is_container(x) = x isa Expr && (x.head in (:for, :while, :let, :block, :if) ||
    x.head === :macrocall && x.args[1] in (Symbol("@testset"), Symbol("@stestset"),
        Symbol("@time"), Symbol("@elapsed"), Symbol("@allocated"), Symbol("@timed")))
skipped(x) = !is_container(x) && (is_check(x) || is_heavy(x)) && !mentions_model(x)
# At top level an `if` or `begin` block runs as written, so that what it assigns
# stays global: such a block is still skipped whole, as a statement is.
toplevel_skipped(x) = x isa Expr && x.head in (:if, :block) ?
    (is_check(x) || is_heavy(x)) && !mentions_model(x) : skipped(x)
statementwise(x) = x isa Expr && (x.head in (:for, :while, :let) ||
    x.head === :macrocall && x.args[1] in (Symbol("@testset"), Symbol("@stestset")))

tolerant(x) = x
function tolerant(x::Expr)
    is_definition(x) && return x
    skipped(x) && return nothing
    if x.head === :macrocall && x.args[1] in (Symbol("@testset"), Symbol("@stestset"), Symbol("@time"),
            Symbol("@elapsed"), Symbol("@allocated"), Symbol("@timed"))
        body = x.args[end]
        if body isa Expr && body.head in (:block, :for, :let)
            return Expr(:macrocall, x.args[1:end-1]..., tolerant_body(body))
        end
        return guard(x)
    elseif x.head in (:for, :while)
        return guard(Expr(x.head, x.args[1], tolerant_body(x.args[2])))
    elseif x.head === :let
        return guard(Expr(:let, x.args[1], tolerant_body(x.args[2])))
    elseif x.head === :block
        return tolerant_block(x)
    elseif x.head === :if
        return guard(Expr(:if, x.args[1], map(tolerant_branch, x.args[2:end])...))
    end
    guard(x)
end
tolerant_branch(x) = x isa Expr && x.head === :block ? tolerant_block(x) :
    x isa Expr && x.head === :elseif ?
        Expr(:elseif, x.args[1], map(tolerant_branch, x.args[2:end])...) : x
tolerant_body(x) = x isa Expr && x.head === :block ? tolerant_block(x) :
    x isa Expr && x.head in (:for, :let) ? Expr(x.head, x.args[1], tolerant_body(x.args[2])) : x

function harvest_module(name)
    mod = Module(name)
    setglobal!(mod, :include, path -> harvest_file(mod, path))
    setglobal!(mod, :eval, x -> Core.eval(mod, x))
    guard_exit!(mod)
end

function guard_exit!(mod)
    # A standalone script can call exit(1) from its outer error handler.
    # Stop that statement just as for a failed build, keeping later files.
    setglobal!(mod, :exit, (status=0) -> error("script requested exit($status)"))
    mod
end

function harvest_statements(mod, block)
    for statement in block.args
        statement isa LineNumberNode && continue
        COUNTS[:statements] += 1
        toplevel_skipped(statement) && !is_definition(statement) && continue
        try
            # A test file can put its testsets in a module. Evaluating that
            # module in one go loses every model after the first failed build.
            if Meta.isexpr(statement, :module, 3) && statement.args[1] &&
                    any(statementwise, statement.args[3].args)
                child = Core.eval(mod, Expr(:module, true, statement.args[2], Expr(:block)))
                harvest_statements(guard_exit!(child), statement.args[3])
            else
                # Top-level statements keep their own globals. Only blocks
                # below them are made tolerant.
                Core.eval(mod, statementwise(statement) ? tolerant(statement) : statement)
            end
        catch err
            note(err)
        end
    end
    nothing
end

function harvest_file(mod::Module, path::AbstractString)
    path = isabspath(path) ? path : joinpath(get(task_local_storage(), :harvest_dir, pwd()), path)
    source = read(path, String)
    parsed = Meta.parseall(source; filename=path)
    collect_models!(parsed)
    collect_written!(parsed)
    task_local_storage(:harvest_dir, dirname(path)) do
        task_local_storage(:SOURCE_PATH, path) do
            harvest_statements(mod, parsed)
        end
    end
    nothing
end

const OUT = stdout
# The files see an empty `ARGS`, as under `test/run.jl`: `test/testset_filter.jl`
# reads `ARGS` as testset filters, and the file names match no testset, so with
# them every `@stestset` block would be skipped and its models never built.
const FILES = copy(ARGS)
empty!(ARGS)
for (i, file) in enumerate(FILES)
    started = time()
    before = (COUNTS[:errors], COUNTS[:stops], COUNTS[:refused])
    # The report lists a statement no block locates only once per process, so
    # that a later reading of the same model does not repeat it. One process
    # harvests many files: without this, such a statement in one file would
    # hide the same statement in every later file.
    empty!(BRM._BRM_JULIA_REPORTED)
    empty!(MODEL_NAMES)
    println(OUT, "START ", basename(file)); flush(OUT)
    # What a file prints, and what its remaining checks report, is not the harvest.
    redirect_stdout(devnull) do
        redirect_stderr(devnull) do
            try
                harvest_file(harvest_module(Symbol(:Harvest, i)), abspath(file))
            catch err
                note(err)
            end
        end
    end
    println(OUT, "DONE ", rpad(basename(file), 52), lpad(string(round(time() - started; digits=1), " s"), 9),
        "  stops=", COUNTS[:stops] - before[2], " refused=", COUNTS[:refused] - before[3],
        " errors=", COUNTS[:errors] - before[1])
    flush(OUT)
end
println("\nharvest: ", COUNTS[:statements], " top-level statements, ", COUNTS[:stops],
    " backend constructions skipped, ", COUNTS[:refused], " models refused by the syntax pass, ",
    COUNTS[:errors], " other errors")
for (key, count) in sort!(collect(ERRORS); by=last, rev=true)[1:min(end, 40)]
    println(lpad(count, 6), "  ", key)
end
let missed = not_built()
    println("\nharvest: ", length(WRITTEN) - length(missed), " of ", length(WRITTEN),
        " written `@brm` blocks built", isempty(missed) ? "" : "; not built, so not read:")
    for (file, line) in missed
        println("  ", relpath(file), ":", line)
    end
end
println("======== DONE ========")

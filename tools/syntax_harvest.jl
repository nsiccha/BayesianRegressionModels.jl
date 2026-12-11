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
# changes or refuses, of every model the files write: a model the syntax pass
# refuses is listed before it is refused, and counted under `refused`.
using BayesianRegressionModels
const BRM = BayesianRegressionModels

struct HarvestStop <: Exception end
Base.showerror(io::IO, ::HarvestStop) = print(io, "harvest: backend construction skipped")

# Every backend resolves prior addresses first; the syntax pass runs just before.
@eval BRM function _brm_resolve_prior_addresses(brmi::BRMI)
    _brm_julia_values(brmi)
    throw($HarvestStop())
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
mentions_model(x) = false
mentions_model(x::Symbol) = x === Symbol("@brm") || x === :brm
mentions_model(x::Expr) = any(mentions_model, x.args)
is_check(x) = x isa Expr && x.head === :macrocall && x.args[1] isa Symbol &&
    startswith(string(x.args[1]), "@test") && x.args[1] !== Symbol("@testset")

tolerant(x) = x
function tolerant(x::Expr)
    is_definition(x) && return x
    is_check(x) && !mentions_model(x) && return nothing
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
    mod
end

function harvest_file(mod::Module, path::AbstractString)
    path = isabspath(path) ? path : joinpath(get(task_local_storage(), :harvest_dir, pwd()), path)
    source = read(path, String)
    parsed = Meta.parseall(source; filename=path)
    task_local_storage(:harvest_dir, dirname(path)) do
        task_local_storage(:SOURCE_PATH, path) do
            for statement in parsed.args
                statement isa LineNumberNode && continue
                COUNTS[:statements] += 1
                is_check(statement) && !mentions_model(statement) && continue
                try
                    # Top-level statements keep their own globals: only blocks
                    # below them are made tolerant.
                    Core.eval(mod, statement isa Expr && statement.head === :macrocall &&
                        statement.args[1] in (Symbol("@testset"), Symbol("@stestset")) ?
                            tolerant(statement) : statement)
                catch err
                    note(err)
                end
            end
        end
    end
    nothing
end

const OUT = stdout
for (i, file) in enumerate(ARGS)
    started = time()
    before = (COUNTS[:errors], COUNTS[:stops], COUNTS[:refused])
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
println("======== DONE ========")

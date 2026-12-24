module BRMDocsComparisons

using Markdown
using JSON
using BayesianRegressionModels
using Distributions
using StanBlocks
import AlgebraOfVega
import ReactiveKernels, ReactiveKernelsPPL, ReactiveKernelsJAX

const BRM = BayesianRegressionModels
const EXAMPLE_MODULES = Dict{Symbol,Module}()
const REPOSITORY_ROOT = normpath(joinpath(@__DIR__, ".."))

html_attribute(value) = replace(string(value), '&' => "&amp;", '"' => "&quot;",
                                '<' => "&lt;", '>' => "&gt;", '\'' => "&#39;")

"""
    figure(spec; caption, alt=caption)

Embed an AlgebraOfVega figure in a Documenter `@eval` block. The page carries
the generated Vega-Lite JSON; the theme calls AlgebraOfVega's browser runtime
after hydration. It follows light/dark switches. No rendered asset is committed.
"""
function figure(spec; caption::AbstractString, alt::AbstractString=caption)
    # Vega labels the embedded view (role graphics-document) with the spec's
    # top-level `description`; without one it writes "Vega visualization" over
    # any label the page set. The alt text is that description.
    parsed = JSON.parse(AlgebraOfVega.to_json(spec))
    parsed["description"] = String(alt)
    json = JSON.json(parsed)
    # @eval results are not expanded a second time by Documenter. Use a
    # dedicated data fence, like the model-pane marker, for the page runtime.
    payload = JSON.json((; spec=json, caption=String(caption), alt=String(alt)))
    return Markdown.MD([Markdown.Code("brm-figure", payload)])
end

"""Return one stable evaluation module for all executable blocks on a page."""
example_module(name::Symbol) = get!(EXAMPLE_MODULES, name) do
    m = Module(name)
    # A bare module has no `include`; a repository script may include a sibling.
    Core.eval(m, :(include(path) = Base.include($m, path)))
    m
end

function evaluate_source(mod::Module, displayed::AbstractString)
    parsed = Meta.parseall(displayed; filename="brm-docs-example.jl")
    expressions = parsed.head === :toplevel ? parsed.args : Any[parsed]
    value = nothing
    for expression in expressions
        expression isa LineNumberNode && continue
        value = Core.eval(mod, expression)
    end
    return value
end

function definition_name(expression)
    expression isa Expr || return nothing
    if expression.head === :function
        signature = expression.args[1]
        signature isa Expr && signature.head === :call || return nothing
        name = first(signature.args)
        return name isa Symbol ? name : nothing
    end
    for argument in expression.args
        name = definition_name(argument)
        isnothing(name) || return name
    end
    return nothing
end

function repository_source(relative_path::AbstractString)
    path = normpath(joinpath(REPOSITORY_ROOT, relative_path))
    relative = relpath(path, REPOSITORY_ROOT)
    (!isempty(splitpath(relative)) && first(splitpath(relative)) == "..") &&
        error("repository source path escapes the repository root: $relative_path")
    return read(path, String)
end

"""Return one function declaration exactly as written in a repository source file."""
function source_function(relative_path::AbstractString, name::Symbol)
    source = repository_source(relative_path)
    marker = "function $name"
    matches = findall(marker, source)
    length(matches) == 1 || error(
        "expected one `$marker` declaration in $relative_path, found $(length(matches))")
    start = first(only(matches))
    expression, next_position = Meta.parse(source, start; greedy=true, raise=true)
    definition_name(expression) === name || error(
        "source at `$marker` in $relative_path did not parse as that function")
    stop = prevind(source, next_position)
    return strip(SubString(source, start, stop), '\n')
end

"""Return an exact, marker-bounded source region from a repository file."""
function source_region(relative_path::AbstractString;
                       starting_at::AbstractString,
                       ending_before::AbstractString)
    source = repository_source(relative_path)
    starts = findall(starting_at, source)
    length(starts) == 1 || error(
        "expected one `$starting_at` marker in $relative_path, found $(length(starts))")
    start = first(only(starts))

    stops = findall(ending_before, source)
    stops = filter(r -> first(r) > start, stops)
    length(stops) == 1 || error(
        "expected one `$ending_before` marker after `$starting_at` in " *
        "$relative_path, found $(length(stops))")
    stop = prevind(source, first(only(stops)))
    return strip(SubString(source, start, stop), '\n')
end

"""
Render rows of a tab-separated results file as a Markdown table, so a page
states only numbers its scripts wrote. `columns` pairs each column with its
heading; `select` keeps the rows it returns `true` for.
"""
function results_table(relative_path::AbstractString;
                       columns::Vector{<:Pair{Symbol,<:AbstractString}},
                       select=row -> true)
    lines = readlines(normpath(joinpath(REPOSITORY_ROOT, relative_path)))
    header = Symbol.(split(lines[1], '\t'))
    rows = [NamedTuple{Tuple(header)}(Tuple(String.(split(line, '\t'))))
            for line in lines[2:end]]
    kept = Base.filter(select, rows)
    isempty(kept) && error("$relative_path: no rows selected")
    for (column, _) in columns
        column in header || error("$relative_path has no column $column")
    end
    cells = [[String(label) for (_, label) in columns]]
    for row in kept
        push!(cells, [getproperty(row, column) for (column, _) in columns])
    end
    inline_cells = [[Any[String(cell)] for cell in row] for row in cells]
    return Markdown.MD([Markdown.Table(inline_cells, fill(:l, length(columns)))])
end

"""
The rows of several fits' tables of the same shape in one table, each file's
rows prefixed with its name under the column header `label`.
"""
function results_tables(labelled::Vector{<:Pair{<:AbstractString,<:AbstractString}};
                        columns::Vector{<:Pair{Symbol,<:AbstractString}},
                        label::AbstractString="fit")
    cells = [vcat([String(label)], [String(l) for (_, l) in columns])]
    for (name, relative_path) in labelled
        lines = readlines(normpath(joinpath(REPOSITORY_ROOT, relative_path)))
        length(lines) > 1 || error("$relative_path: no result rows")
        header = Symbol.(split(lines[1], '\t'))
        for (column, _) in columns
            column in header || error("$relative_path has no column $column")
        end
        for line in lines[2:end]
            row = NamedTuple{Tuple(header)}(Tuple(String.(split(line, '\t'))))
            push!(cells, vcat([String(name)], [getproperty(row, column) for (column, _) in columns]))
        end
    end
    length(cells) > 1 || error("no rows in $(last.(labelled))")
    inline_cells = [[Any[String(cell)] for cell in row] for row in cells]
    return Markdown.MD([Markdown.Table(inline_cells, fill(:l, length(cells[1])))])
end

"""
Several tables that share the key column `on`, side by side: one row per row of
the first file, each file contributing the columns listed for it. Every file
must hold each key of the first exactly once.
"""
function joined_results_table(
        tables::Vector{<:Pair{<:AbstractString,<:Vector{<:Pair{Symbol,<:AbstractString}}}};
        on::Symbol)
    function read_rows(relative_path)
        lines = readlines(normpath(joinpath(REPOSITORY_ROOT, relative_path)))
        length(lines) > 1 || error("$relative_path: no result rows")
        header = Symbol.(split(lines[1], '\t'))
        on in header || error("$relative_path has no column $on")
        header, [NamedTuple{Tuple(header)}(Tuple(String.(split(line, '\t')))) for line in lines[2:end]]
    end
    sources = [(path, columns, read_rows(path)...) for (path, columns) in tables]
    for (path, columns, header, _) in sources, (column, _) in columns
        column in header || error("$path has no column $column")
    end
    cells = [[String(label) for (_, columns, _, _) in sources for (_, label) in columns]]
    for first_row in sources[1][4]
        key = getproperty(first_row, on)
        row = String[]
        for (path, columns, _, rows) in sources
            matches = Base.filter(r -> getproperty(r, on) == key, rows)
            length(matches) == 1 || error("$path holds $(length(matches)) rows with $on = $key")
            append!(row, [getproperty(only(matches), column) for (column, _) in columns])
        end
        push!(cells, row)
    end
    inline_cells = [[Any[String(cell)] for cell in row] for row in cells]
    return Markdown.MD([Markdown.Table(inline_cells, fill(:l, length(cells[1])))])
end

"The receipts of several fits side by side: one row per key, one column per fit."
function receipts_table(labelled::Vector{<:Pair{<:AbstractString,<:AbstractString}})
    function read_receipt(relative_path)
        lines = readlines(normpath(joinpath(REPOSITORY_ROOT, relative_path)))
        length(lines) > 1 || error("$relative_path: empty receipt")
        [String.(split(line, '\t'; limit=2)) for line in lines[2:end]]
    end
    receipts = [name => read_receipt(path) for (name, path) in labelled]
    keys_in_order = String[]
    for (_, pairs) in receipts, (k, _) in pairs
        k in keys_in_order || push!(keys_in_order, k)
    end
    value(pairs, k) = (i = findlast(p -> p[1] == k, pairs); isnothing(i) ? "" : pairs[i][2])
    cells = [vcat([""], [String(name) for (name, _) in labelled])]
    for k in keys_in_order
        push!(cells, vcat([k], [value(pairs, k) for (_, pairs) in receipts]))
    end
    inline_cells = [[Any[String(cell)] for cell in row] for row in cells]
    return Markdown.MD([Markdown.Table(inline_cells, fill(:l, length(cells[1])))])
end

"""Render a drift-proof repository source region as a documentation code block."""
source_code_region(relative_path::AbstractString; language="julia", kwargs...) =
    Markdown.MD([Markdown.Code(language, source_region(relative_path; kwargs...))])

"""Evaluate a source file's shared prelude, stopping before a named function."""
function evaluate_source_prelude(mod::Module, relative_path::AbstractString;
                                 before::Symbol,
                                 starting_at::Union{Nothing,AbstractString}=nothing)
    source = repository_source(relative_path)
    if !isnothing(starting_at)
        matches = findall(starting_at, source)
        length(matches) == 1 || error(
            "expected one `$starting_at` marker in $relative_path, " *
            "found $(length(matches))")
        source = SubString(source, first(only(matches)), lastindex(source))
    end
    Core.eval(mod, :(using BayesianRegressionModels, Distributions, StanBlocks))
    # An absolute file name makes the script's `@__DIR__` its real directory.
    parsed = Meta.parseall(source;
                           filename=normpath(joinpath(REPOSITORY_ROOT, relative_path)))
    expressions = parsed.head === :toplevel ? parsed.args : Any[parsed]
    for expression in expressions
        expression isa LineNumberNode && continue
        definition_name(expression) === before && return nothing
        Core.eval(mod, expression)
    end
    error("$relative_path does not define `$before`; shared prelude was not bounded")
end

function exception_text(backend::AbstractString, err)
    reason = sprint(showerror, err)
    "$backend unsupported for this BRM example\n\n$reason"
end

function stan_emissions(brmi::BRM.BRMI, mod::Module;
                        required::Bool=false, total_groups=())
    try
        sb = Base.invokelatest(BRM.SBBRMI, brmi; mod=mod, total_groups)
        sb_source = strip(sprint(show, sb), '\n')
        stan_source = strip(Base.invokelatest(StanBlocks.stan_code, sb), '\n')
        return sb_source, stan_source
    catch err
        required && rethrow()
        reason = exception_text("StanBlocks", err)
        return reason, "Stan emission unavailable because StanBlocks lowering failed.\n\n" *
                       sprint(showerror, err)
    end
end

const JAX_JULIA_USAGE = """
using ReactiveKernels, ReactiveKernelsPPL, ReactiveKernelsJAX
rk = RKBRMI(model)
source = jax_source(rk.model, rk_bound_plan(rk))
write("model.py", source)
inputs = rk_bound_data(rk, source)   # exactly the inputs prepare_data reads"""

const JAX_PYTHON_USAGE = """
import jax
import model as m

prepared = m.prepare_data(**inputs)
lp = m.log_density(u, **prepared)               # u: unconstrained, length m.dimension(prepared)
lp = jax.jit(m.log_density)(u, **prepared)      # one compiled function for every dataset of these shapes"""

# The module's `UNTRANSLATED` entries, name => reason, or nothing when empty.
# The module writes the dict as a JSON object.
function jax_untranslated(text::AbstractString)
    found = match(r"(?m)^UNTRANSLATED\s*=\s*(\{.*\})\s*$", text)
    isnothing(found) && return nothing
    entries = JSON.parse(found.captures[1])
    isempty(entries) && return nothing
    return sort!([String(k) => String(v) for (k, v) in entries]; by=first)
end

# Wrap a sentence into comment lines of at most `width` characters.
function comment_lines(text::AbstractString; width=84)
    lines = String[]
    current = ""
    for word in split(text)
        candidate = isempty(current) ? word : current * " " * word
        if length(candidate) > width && !isempty(current)
            push!(lines, current)
            current = word
        else
            current = candidate
        end
    end
    isempty(current) || push!(lines, current)
    return lines
end

function jax_untranslated_note(entries)
    lines = ["", "# prepare_data takes these data-only values from rk_bound_data(rk, source),",
             "# because they have no Python translation (m.UNTRANSLATED):"]
    for (name, reason) in entries
        wrapped = comment_lines(reason; width=80)
        push!(lines, "#   $name: $(wrapped[1])")
        append!(lines, "#       " .* wrapped[2:end])
    end
    return join(lines, '\n')
end

"""
The JAX pane of a comparison: how to write the module, how Python calls it,
and the module `jax_source` emits from the same artifact as the RKPPL pane.
A model that does not translate shows the construction or emission error.
"""
function jax_pane(artifact)
    module_text = try
        plan = Base.invokelatest(BRM.rk_translate_artifact, artifact)
        model = Base.invokelatest(ReactiveKernelsPPL.build_kernel, plan)
        string(Base.invokelatest(ReactiveKernelsPPL.jax_source, model, plan))
    catch err
        return [Markdown.Code("julia", JAX_JULIA_USAGE),
                Markdown.Code("text", "This model has no JAX module yet.\n\n" *
                                      sprint(showerror, err))]
    end
    untranslated = jax_untranslated(module_text)
    usage = isnothing(untranslated) ? JAX_PYTHON_USAGE :
        JAX_PYTHON_USAGE * "\n" * jax_untranslated_note(untranslated)
    return [Markdown.Code("julia", JAX_JULIA_USAGE),
            Markdown.Code("python", usage),
            Markdown.Code("python", strip(module_text, '\n'))]
end

function remove_macro_locations!(expression)
    expression isa Expr || return expression
    if expression.head === :macrocall && length(expression.args) >= 2
        expression.args[2] = nothing
    end
    foreach(remove_macro_locations!, expression.args)
    return expression
end

function rkppl_source(expression)
    shown = remove_macro_locations!(Base.remove_linenums!(deepcopy(expression)))
    # Julia prints an emitted @doc as a raw macro call. Use ordinary docstring
    # syntax, retaining its text and the complete definition it documents.
    if Meta.isexpr(shown, :macrocall, 4) &&
       shown.args[1] in (GlobalRef(Core, Symbol("@doc")), Symbol("@doc")) &&
       shown.args[3] isa String
        doc = Base.escape_string(shown.args[3], ('"', '$'); keep=('\n',))
        return "\"\"\"\n" * doc * "\n\"\"\"\n" * sprint(Base.show_unquoted, shown.args[4])
    end
    return sprint(Base.show_unquoted, shown)
end

"""Emit the complete RKPPL definitions and model block, plus its JAX export."""
function rk_emissions(brmi::BRM.BRMI, case_id::AbstractString)
    artifact = try
        Base.invokelatest(BRM.emit_rk_artifact, brmi; case_id)
    catch err
        reason = exception_text("RKPPL", err)
        return Markdown.Code("text", reason),
            [Markdown.Code("text", "JAX export unavailable because RKPPL source emission failed.\n\n" *
                                   sprint(showerror, err))]
    end
    # Preserve the artifact and its bindings for JAX lowering. Only the display
    # copy loses source-location comments; all definitions and statements remain.
    source = join(rkppl_source.([artifact.defs; artifact.ast]), "\n\n")
    return Markdown.Code("julia", source), jax_pane(artifact)
end

"""
Evaluate one displayed BRM example and emit the build-generated comparison:
BRM authoring, StanBlocks model, RKPPL model, Stan source and JAX module.
Every comparison has the same five panes. A backend that cannot emit a model
shows its diagnostic in that pane. Every pane but the first is derived during
this build.
"""
function comparison(mod::Module, code::AbstractString, brmi_name::Symbol;
                    title=replace(string(brmi_name), '_' => ' '),
                    require_stan::Bool=false, total_groups=())
    displayed = strip(code, '\n')
    Core.eval(mod, :(using BayesianRegressionModels, Distributions))
    evaluate_source(mod, displayed)
    candidate = Core.eval(mod, brmi_name)
    brmi = candidate isa Function ? Base.invokelatest(candidate) : candidate
    brmi isa BRM.BRMI || error(
        "docs comparison `$brmi_name` did not evaluate to or construct a BRMI")
    sb_source, stan_source = stan_emissions(brmi, mod; required=require_stan, total_groups)
    rk_block, jax_blocks = rk_emissions(brmi, string(brmi_name))
    sentinel = string(title, "\npanes: brm|stanblocks|rkppl|stan|jax:", length(jax_blocks))
    return Markdown.MD([
        Markdown.Code("brm-comparison", sentinel),
        Markdown.Code("julia", displayed),
        Markdown.Code("julia", sb_source),
        rk_block,
        Markdown.Code("stan", stan_source),
        jax_blocks...,
    ])
end

"""
Render a StanBlocks-backend (`@slic`) model that is NOT expressed through the `@brm`
formula surface: its exact model source (read from the repository, drift-proof) plus
the generated Stan it emits. There is no `@brm` authoring pane because
such a model does not go through the formula DSL — this is the honest two-pane view
for a model that lives at BRM's backend layer. Errors if the emission fails.
"""
function slic_model_panes(mod::Module, code::AbstractString, model_name::Symbol;
                          title=replace(string(model_name), '_' => ' '))
    displayed = strip(code, '\n')
    Core.eval(mod, :(using BayesianRegressionModels, Distributions, StanBlocks))
    evaluate_source(mod, displayed)
    candidate = Core.eval(mod, model_name)
    model = candidate isa Function ? Base.invokelatest(candidate) : candidate
    stan_source = strip(Base.invokelatest(StanBlocks.stan_code, model), '\n')
    return Markdown.MD([
        Markdown.Paragraph([Markdown.Bold(string(title))]),
        Markdown.Code("julia", displayed),
        Markdown.Code("stan", stan_source),
    ])
end

"""
Render a StanBlocks `compile_slic_bundle` model (a multi-part `@slic`/`@deffun`
workspace that is not a single `@brm` or `@slic` function): `include` its source file,
show the parent-body source held in `body_name`, then the generated Stan from
`builder_name()` (a zero-arg builder returning the bundle result with a `.code`
field). Two panes — there is no `@brm` authoring pane. Errors closed.
"""
function bundle_model_panes(mod::Module, include_relpath::AbstractString,
                            body_name::Symbol, builder_name::Symbol; title)
    Core.eval(mod, :(using BayesianRegressionModels, Distributions, StanBlocks))
    path = normpath(joinpath(REPOSITORY_ROOT, include_relpath))
    Base.invokelatest(Base.include, mod, path)
    body = strip(Core.eval(mod, body_name), '\n')
    result = Base.invokelatest(Core.eval(mod, builder_name))
    stan_source = strip(result.code, '\n')
    return Markdown.MD([
        Markdown.Paragraph([Markdown.Bold(string(title))]),
        Markdown.Code("julia", body),
        Markdown.Code("stan", stan_source),
    ])
end

"""Assert that a generated page contains complete required Stan comparisons."""
function validate_required_stan_outputs(path::AbstractString,
                                        brmi_names::Tuple)
    source = read(path, String)
    expected = length(brmi_names)
    comparisons = length(collect(eachmatch(
        r"(?m)^```brm-comparison\s*$", source)))
    comparisons == expected || error(
        "$(basename(path)) generated $comparisons required comparisons; " *
        "expected $expected")

    stan_fences = length(collect(eachmatch(r"(?m)^```stan\s*$", source)))
    stan_fences == expected || error(
        "$(basename(path)) generated $stan_fences Stan panes; expected $expected")

    for name in brmi_names
        occursin("function $name", source) || error(
            "$(basename(path)) omitted the exact `$name` declaration")
    end

    for fallback in ("StanBlocks unsupported for this BRM example",
                     "Stan emission unavailable because StanBlocks lowering failed")
        occursin(fallback, source) && error(
            "$(basename(path)) contains forbidden required-backend fallback: " *
            fallback)
    end
    return nothing
end

function validate_generated_templates(paths)
    for path in paths
        source = read(path, String)
        generated = length(collect(eachmatch(
            r"Main\.BRMDocsComparisons\.comparison\(", source)))
        generated > 0 || error(
            "$(basename(path)) contains no build-generated comparison")
        occursin("data-backend-comparison", source) && error(
            "$(basename(path)) hand-authors the comparison wrapper; " *
            "BRMDocsComparisons.comparison owns the shared backend panes")
        occursin(r"(?m)^```stan\s*$", source) && error(
            "$(basename(path)) contains hand-authored Stan; generated examples " *
            "must call BRMDocsComparisons.comparison")
    end
    return nothing
end

function validate_no_bypasses(paths)
    executable_fences = Set((
        "julia", "jldoctest", "@eval", "@example", "@repl", "@setup"))
    for path in paths
        source = read(path, String)
        occursin("BRMDocsComparisons.source_excerpt", source) && error(
            "$path bypasses the build-generated backend comparison")
        for block in eachmatch(r"(?ms)^```([^\n]*)\n(.*?)^```\s*$", source)
            info, code = block.captures
            fence_parts = split(strip(info))
            language = isempty(fence_parts) ? "" : first(fence_parts)
            language in executable_fences || continue
            occursin("@brm", code) || continue
            occursin("Main.BRMDocsComparisons.comparison(", code) && continue
            error("$path contains a standalone executable `@brm` example " *
                  "in a `$language` fence; use the generated backend " *
                  "comparison")
        end
    end
    return nothing
end

end

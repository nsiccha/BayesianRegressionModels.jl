# Rewrite `@brm` model code to the explicit spellings BRM 0.3.0 requires.
#
# From BRM 0.3.0 model code follows Julia: an undotted operator or call means
# what Julia makes of it for its operands, a dotted one applies to each entry,
# and one law per entry is written `y .~ Normal.(mu, sigma)`. A model written
# in a 0.2.x spelling is refused when it is built, and BRM can list every
# statement that has to change:
#
#     BRM=$(julia --project=ENV -e 'using BayesianRegressionModels; print(pkgdir(BayesianRegressionModels))')
#     report=$(mktemp)
#     BRM_SYNTAX_REPORT="$report" julia --project=ENV "$BRM/tools/syntax_harvest.jl" FILES...
#     julia "$BRM/tools/explicit_syntax.jl" "$report" --dry-run
#     julia "$BRM/tools/explicit_syntax.jl" "$report"
#
# The harvest executes trusted files and reports the models it reaches.
# Check for errors and skipped builds even when the report is empty. A run
# of your own code with `BRM_SYNTAX_REPORT` set appends the same lines.
# The last command inserts dots, `Ref(...)` and `[1:n]` into the sources and
# prints what it could not place. Review the diff and repeat with a fresh
# report. One rewrite can reveal another.
#
# Options: `--dry-run` prints file names and edit counts without writing. `--root DIR` resolves
# relative file names of the report against `DIR`.
#
# It needs Julia 1.10 or later and no package.

module ExplicitSyntax

const JS = Base.JuliaSyntax

struct Issue
    kind::Symbol
    file::String
    line::Int
    key::String
    written::String
    replacement::String
    detail::String
end

function read_report(path::AbstractString)
    issues = Issue[]
    seen = Set{Tuple}()
    for line in eachline(path)
        fields = split(line, '\t')
        length(fields) == 7 || continue
        entry = (fields[1], fields[2], fields[3], fields[4], fields[5], fields[6])
        entry in seen && continue
        push!(seen, entry)
        push!(issues, Issue(Symbol(fields[1]), fields[2], something(tryparse(Int, fields[3]), 0),
            fields[4], fields[5], fields[6], fields[7]))
    end
    issues
end

# ---- the syntax tree ------------------------------------------------------------

children(node) = JS.haschildren(node) ? JS.children(node) : ()
kind(node) = string(JS.kind(node))
is_leaf(node) = !JS.haschildren(node)

# A node's first and last bytes without the whitespace an operand can carry.
function first_byte(node)
    is_leaf(node) && return Int(JS.first_byte(node))
    minimum(first_byte, children(node); init=Int(JS.first_byte(node)) + ncodeunits(
        match(r"^\s*", JS.sourcetext(node)).match))
end
last_byte(node) = Int(JS.last_byte(node))

is_infix(node) = JS.is_infix_op_call(JS.head(node))
is_prefix_op(node) = JS.is_prefix_op_call(JS.head(node))
is_call(node) = kind(node) == "call"
is_dotcall(node) = kind(node) == "dotcall"

# The name a call calls: the operator of an infix or prefix operator call, the
# last name of `Base.exp(v)`.
function callee_name(node)
    parts = children(node)
    isempty(parts) && return nothing
    head = is_infix(node) ? parts[2] : parts[1]
    while kind(head) == "." && length(children(head)) == 2
        head = children(head)[2]
        kind(head) == "quote" && (head = only(children(head)))
    end
    is_leaf(head) ? String(JS.sourcetext(head)) : nothing
end
operands(node) = is_infix(node) ? [c for (i, c) in enumerate(children(node)) if i != 2] :
    collect(children(node))[2:end]

function strip_lines!(ex)
    ex isa Expr || return ex
    filter!(arg -> !(arg isa LineNumberNode), ex.args)
    foreach(strip_lines!, ex.args)
    ex
end
# Two spellings of one call: line numbers aside, and `Base.exp` for `exp`.
function normalize(ex)
    ex isa Expr || return ex
    ex = strip_lines!(deepcopy(ex))
    unqualify(ex)
end
unqualify(x) = x
function unqualify(ex::Expr)
    if ex.head === :call && ex.args[1] isa Expr && ex.args[1].head === :. &&
            length(ex.args[1].args) == 2 && ex.args[1].args[2] isa QuoteNode
        ex = Expr(:call, ex.args[1].args[2].value, ex.args[2:end]...)
    end
    Expr(ex.head, map(unqualify, ex.args)...)
end
node_expr(node) = try
    normalize(Expr(node))
catch
    nothing
end
parsed(text) = try
    normalize(Meta.parse(text))
catch
    nothing
end

function each_node(f, node)
    f(node)
    foreach(child -> each_node(f, child), children(node))
end

# ---- statements -----------------------------------------------------------------

is_tilde(node) = (is_call(node) || is_dotcall(node)) && is_infix(node) &&
    length(children(node)) == 3 && callee_name(node) == "~"
is_assignment(node) = kind(node) == "=" && length(children(node)) == 2
is_statement(node) = is_tilde(node) || is_assignment(node)

# The name a statement declares, as BRM keys it: `y`, `mi(y)` and `z[1:n]`
# declare `y`, `y` and `z`.
function target_name(node)
    while true
        if is_leaf(node)
            return String(JS.sourcetext(node))
        elseif kind(node) in ("ref", "call", "curly", "::") && !isempty(children(node))
            parts = children(node)
            node = kind(node) == "call" && !is_infix(node) && length(parts) >= 2 ?
                parts[2] : parts[1]
        else
            return nothing
        end
    end
end
# A tuple target, `(y1, y2) ~ law`, declares each of its names.
function statement_keys(node)
    target = children(node)[1]
    targets = kind(target) == "tuple" ? collect(children(target)) : [target]
    String[name for name in map(target_name, targets) if !isnothing(name)]
end

function statements(tree)
    found = Any[]
    each_node(node -> is_statement(node) && push!(found, node), tree)
    found
end

# A line and key locate candidates, but a stale report can name a different
# statement there. Always check the reported expression, even for one match.
function find_edits(f, tree, issue::Issue)
    candidates = [s for s in statements(tree) if issue.key in statement_keys(s)]
    at_line = [s for s in candidates if JS.source_line(children(s)[1]) == issue.line]
    result = nothing
    for s in (isempty(at_line) ? candidates : at_line)
        edits = f(s)
        isnothing(edits) && continue
        isnothing(result) || return nothing
        result = edits
    end
    result
end

# ---- edits ----------------------------------------------------------------------

struct Edit
    at::Int          # the byte the text goes in front of
    text::String
    drop::Int        # the bytes from `at` on that the text replaces
end
Edit(at::Int, text::AbstractString) = Edit(at, text, 0)

# The operator tokens of an infix call, one between each pair of operands: the
# tree keeps the first only.
function operator_positions(source::String, node)
    op = callee_name(node)
    args = operands(node)
    positions = Int[]
    for i in 1:length(args)-1
        from, to = last_byte(args[i]) + 1, first_byte(args[i + 1]) - 1
        found = findfirst(op, SubString(source, from, to))
        isnothing(found) && return nothing
        push!(positions, from + first(found) - 1)
    end
    positions
end

# The dots that make `node` the broadcast call.
function dot_edits(source::String, node)
    is_dotcall(node) && return Edit[]
    is_call(node) || return nothing
    if is_infix(node)
        positions = operator_positions(source, node)
        isnothing(positions) && return nothing
        op = callee_name(node)
        edits = Edit[]
        for p in positions
            # After a digit, `1.-w` would read as the number `1.`: Julia refuses
            # it. The dotted operator gets spaces on both sides, `1 .- w`, which
            # also stays one entry inside `[1 .- w, w]`.
            if p > 1 && isdigit(source[prevind(source, p)])
                push!(edits, Edit(p, " ."))
                after = p + ncodeunits(op)
                after <= ncodeunits(source) && !isspace(source[after]) &&
                    push!(edits, Edit(after, " "))
            else
                push!(edits, Edit(p, "."))
            end
        end
        edits
    elseif is_prefix_op(node)
        [Edit(first_byte(children(node)[1]), ".")]
    else
        [Edit(last_byte(children(node)[1]) + 1, ".")]
    end
end

const LAW_WRAPPERS = ("truncated", "censored", "weighted", "restricted", "coarsened",
    "interval_censored", "primary_censored", "double_interval_censored")

# Nested predictor markers and legacy kernel bodies have their own syntax.
# A call in a marker can be identical to one in the surrounding law.
function each_value_call(f, node)
    kind(node) in ("macrocall", "do", "quote") && return
    is_call(node) && f(node)
    foreach(child -> each_value_call(f, child), children(node))
end

function value_edits(source::String, statement, want)
    rhs = last(children(statement))
    # A formula such as `mu ~ 1 + log(x)` has no distribution arguments.
    is_tilde(statement) && (is_infix(rhs) || !(is_call(rhs) || is_dotcall(rhs))) &&
        return nothing
    edits = Edit[]
    each_value_call(rhs) do node
        node_expr(node) == want || return
        found = dot_edits(source, node)
        isnothing(found) && return
        append!(edits, found)
    end
    isempty(edits) ? nothing : edits
end

# The live report names a nested formula by its path, e.g. y_nested_arg1.
# Compare that name at the exact argument position. Never substitute it into
# the source or accept a different call just because the target still matches.
function matches_argument(actual, written, path)
    actual == written && return true
    actual isa Expr || return false
    if actual.head === :macrocall && actual.args[1] === Symbol("@brm")
        return written === Symbol(path)
    end
    written isa Expr && actual.head === written.head === :call &&
        length(actual.args) == length(written.args) && actual.args[1] == written.args[1] ||
        return false
    all(i -> matches_argument(actual.args[i], written.args[i], string(path, "_arg", i - 1)),
        2:length(actual.args))
end

function matches_law(statement, written, key)
    is_tilde(statement) || return false
    actual = node_expr(statement)
    actual == written && return true
    actual isa Expr && written isa Expr && actual.head === written.head === :call &&
        length(actual.args) == length(written.args) == 3 &&
        actual.args[1:2] == written.args[1:2] &&
        matches_argument(actual.args[3], written.args[3], string(key, "_nested"))
end

# A law per entry: `y ~ F(a, b)` becomes `y .~ F.(a, b)`, through the wrappers
# of a law, with `Ref(...)` and a declared `[1:n]` where the replacement the
# report names has them.
function law_edits(source::String, statement, issue::Issue)
    is_tilde(statement) || return nothing
    target, _, law = children(statement)
    want = parsed(issue.replacement)
    want isa Expr && want.head === :call && want.args[1] === :.~ || return nothing
    edits = Edit[]
    is_dotcall(statement) || push!(edits, Edit(first_byte(children(statement)[2]), "."))
    declared = want.args[2]
    if declared isa Expr && declared.head === :ref && kind(target) != "ref"
        ranges = join((sprint(Base.show_unquoted, r) for r in declared.args[2:end]), ", ")
        push!(edits, Edit(last_byte(target) + 1, "[" * ranges * "]"))
    end
    law_chain_edits!(edits, source, law, want.args[3]) ? edits : nothing
end
is_keyword(node) = kind(node) in ("parameters", "kw", "=")

# An Ordinal can keep its threshold design while discrimination moves into
# argument five. Copy both expressions from the source, in either keyword order.
function ordinal_tail(law, nargs)
    keywords = Dict{String,String}()
    for arg in operands(law)
        is_keyword(arg) || continue
        for item in (kind(arg) == "parameters" ? children(arg) : (arg,))
            length(children(item)) == 2 || return nothing
            key, value = children(item)
            name = strip(JS.sourcetext(key))
            name in ("discrimination", "per_threshold") || return nothing
            haskey(keywords, name) && return nothing
            keywords[name] = strip(JS.sourcetext(value))
        end
    end
    haskey(keywords, "discrimination") || return nothing
    text = (nargs == 3 ? ", nothing, " : ", ") * keywords["discrimination"]
    haskey(keywords, "per_threshold") && (text *= "; per_threshold=" * keywords["per_threshold"])
    text
end

# Format promoted positional tail arguments plus any remaining scalar keywords
# from the replacement expression (e.g. `double_interval_censored.(..., upper; interval=1.0)`).
function keyword_tail_text(want::Expr, nargs::Int, wanted::AbstractVector)
    parts = [", " * sprint(Base.show_unquoted, a) for a in wanted[nargs+1:end]]
    kws = String[]
    for item in want.args[2].args
        if item isa Expr && item.head === :parameters
            for kw in item.args
                kw isa Expr && kw.head === :kw && length(kw.args) == 2 || return nothing
                push!(kws, string(kw.args[1], "=", sprint(Base.show_unquoted, kw.args[2])))
            end
        elseif item isa Expr && item.head === :kw && length(item.args) == 2
            push!(kws, string(item.args[1], "=", sprint(Base.show_unquoted, item.args[2])))
        end
    end
    text = join(parts, "")
    isempty(kws) ? text : text * "; " * join(kws, ", ")
end

function law_chain_edits!(edits, source::String, law, want)
    is_call(law) || is_dotcall(law) || return false
    # One law every entry is drawn from stays undotted: `k .~ Categorical(p)`.
    want isa Expr && want.head === :call && return true
    found = dot_edits(source, law)
    isnothing(found) && return false
    append!(edits, found)
    args = [a for a in operands(law) if !is_keyword(a)]
    dotted = want isa Expr && want.head === :. && length(want.args) == 2 &&
        want.args[2] isa Expr
    wanted = dotted ? [a for a in want.args[2].args
        if !(a isa Expr && a.head in (:parameters, :kw))] : Any[]
    name = callee_name(law)
    # Julia's broadcast passes a keyword whole. Move a varying value into
    # the argument list and retain any remaining formula keywords.
    tail = nothing
    if dotted && length(wanted) > length(args) && !isempty(args) && any(is_keyword, operands(law))
        from = last_byte(args[end]) + 1
        text = if name == "Ordinal" && length(wanted) == 5 && length(args) in (3, 4)
            ordinal_tail(law, length(args))
        elseif length(wanted) == length(want.args[2].args) || name == "double_interval_censored"
            keyword_tail_text(want, length(args), wanted)
        end
        isnothing(text) && return false
        tail = Edit(from, text, last_byte(law) - from)
    end
    for (i, arg) in enumerate(args)
        target = i <= length(wanted) ? wanted[i] : nothing
        shared = target isa Expr && target.head === :call && target.args[1] === :Ref
        if shared && !(is_call(arg) && callee_name(arg) == "Ref")
            push!(edits, Edit(first_byte(arg), "Ref("), Edit(last_byte(arg) + 1, ")"))
        end
        # Julia takes vectors for both mixture arguments, including a list
        # held whole by Ref. Older declarations also allowed tuples.
        if name == "MixtureModel" && kind(arg) == "tuple" && shared
            push!(edits, Edit(first_byte(arg), "[", 1), Edit(last_byte(arg), "]", 1))
        end
        # A mixture may vary in either its components or its weights. Only
        # the former are laws. The report lists arithmetic in weights as
        # value edits, and a bare weight such as `w` needs no edit at all.
        if target isa Expr && target.head === :. && target.args[1] === :vcat &&
                target.args[2] isa Expr && kind(arg) in ("vect", "tuple")
            elements = collect(children(arg))
            length(elements) == length(target.args[2].args) || return false
            push!(edits, Edit(first_byte(arg), "vcat.(", 1), Edit(last_byte(arg), ")", 1))
            name == "MixtureModel" && i == 2 && continue
            for (element, wanted_element) in zip(elements, target.args[2].args)
                law_chain_edits!(edits, source, element, wanted_element) || return false
            end
        end
        # A wrapper can have several child laws. Each may be shared or
        # broadcast independently of its siblings and of the outer law.
        child = (name in LAW_WRAPPERS && i == 1) ||
            (name in ("primary_censored", "double_interval_censored") && i == 2) ||
            (name == "LocationScale" && i == 3) ||
            (name == "family_by" && i > 1)
        if child && (is_call(arg) || is_dotcall(arg)) && !is_infix(arg)
            law_chain_edits!(edits, source, arg, target) || return false
        end
    end
    # When the final old argument needs Ref, its closing parenthesis and
    # this replacement start at the same byte. Insert the parenthesis first.
    isnothing(tail) || push!(edits, tail)
    true
end

function apply(source::String, edits::Vector{Edit})
    io = IOBuffer()
    at = 1
    # Text that goes in at one byte keeps the order it was asked for: `Ref(`
    # before an argument, `)` after the one before it.
    for edit in sort(unique(edits); by=edit -> edit.at, alg=MergeSort)
        # An edit inside text another one replaced waits for the next report.
        edit.at < at && continue
        write(io, SubString(source, at, prevind(source, edit.at)))
        write(io, edit.text)
        at = edit.at + edit.drop
    end
    write(io, SubString(source, at))
    String(take!(io))
end

# ---- driver ---------------------------------------------------------------------

function migrate(report::AbstractString; dry_run::Bool=false, root::AbstractString=pwd(),
        io::IO=stdout)
    issues = read_report(report)
    by_file = Dict{String,Vector{Issue}}()
    unplaced = Issue[]
    for issue in issues
        # Unread calls and incompatible axes have no replacement to write.
        issue.kind === :unread || isempty(issue.replacement) || isempty(issue.file) ? push!(unplaced, issue) :
            push!(get!(by_file, issue.file, Issue[]), issue)
    end
    changed = 0
    for (file, file_issues) in sort!(collect(by_file); by=first)
        path = isabspath(file) ? file : joinpath(root, file)
        if !isfile(path)
            append!(unplaced, file_issues)
            continue
        end
        source = read(path, String)
        tree = try
            JS.parseall(JS.SyntaxNode, source; filename=path)
        catch err
            println(io, "cannot parse ", path, ": ", sprint(showerror, err))
            append!(unplaced, file_issues)
            continue
        end
        edits = Edit[]
        for issue in file_issues
            written = parsed(issue.written)
            found = find_edits(tree, issue) do statement
                isnothing(written) && return nothing
                if issue.kind === :law
                    matches_law(statement, written, issue.key) || return nothing
                    return law_edits(source, statement, issue)
                end
                value_edits(source, statement, written)
            end
            isnothing(found) ? push!(unplaced, issue) : append!(edits, found)
        end
        isempty(edits) && continue
        rewritten = apply(source, edits)
        # The rewrite must still be Julia.
        check = Meta.parseall(rewritten; filename=path)
        if any(arg -> arg isa Expr && arg.head in (:error, :incomplete), check.args)
            println(io, "skipped ", path, ": the rewrite does not parse")
            append!(unplaced, file_issues)
            continue
        end
        changed += 1
        println(io, dry_run ? "would rewrite " : "rewrote ", path, " (",
            length(unique(edits)), " insertions)")
        dry_run || write(path, rewritten)
    end
    if !isempty(unplaced)
        println(io, "\n", length(unplaced), " not placed; change these by hand:")
        for issue in unplaced
            hint = isempty(issue.replacement) ? "" : "  ->  `$(issue.replacement)`"
            println(io, "  ", isempty(issue.file) ? "(no file)" : issue.file, ":", issue.line,
                "  `", issue.written, "`", hint, "  (", issue.detail, ")")
        end
    end
    (; changed, unplaced=length(unplaced), issues=length(issues))
end

function main(args)
    dry_run = "--dry-run" in args
    root = pwd()
    reports = String[]
    i = 1
    while i <= length(args)
        if args[i] == "--root" && i < length(args)
            root = args[i + 1]
            i += 1
        elseif !startswith(args[i], "--")
            push!(reports, args[i])
        end
        i += 1
    end
    isempty(reports) && error("usage: julia tools/explicit_syntax.jl REPORT.tsv [--dry-run] [--root DIR]")
    for report in reports
        result = migrate(report; dry_run, root)
        println("$(result.issues) statements listed, $(result.changed) files ",
            dry_run ? "to rewrite" : "rewritten", ", $(result.unplaced) left for you")
    end
end

end # module

abspath(PROGRAM_FILE) == @__FILE__() && ExplicitSyntax.main(ARGS)

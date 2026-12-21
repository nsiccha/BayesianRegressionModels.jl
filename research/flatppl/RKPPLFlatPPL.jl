"""Export a bound ReactiveKernelsPPL program to the core FlatPPL language."""
module RKPPLFlatPPL

import ReactiveKernelsPPL as P
import JSON, SHA
export flatppl_source, write_flatppl

require(ok, message) = ok || throw(ArgumentError("FlatPPL export: $message"))
shape(dims) = length(dims) == 1 ? string(only(dims)) : "[" * join(dims, ", ") * "]"
domain(base, dims) = isempty(dims) ? base : "cartpow($base, $(shape(dims)))"
record(fields) = join(("$k = $v" for (k,v) in fields), ", ")

# The dimensions are those of the value in Julia. In particular a vector times
# a matrix elementwise scales its rows, regardless of the target's convention.
struct Value
    code::String
    dims::Tuple
end
Base.string(x::Value) = x.code
Base.print(io::IO, x::Value) = print(io, x.code)

struct Program
    plan::P.StructuralPlan
    layout::P.LayoutTable
    labels::Vector{Symbol}
    names::Dict{Symbol,String}
    values::Dict{Symbol,Value}
    inputs::Vector{Pair{String,String}}
    data::Dict{String,Any}
    statements::Vector{String}
    joint::Vector{Pair{String,String}}
    observed::Vector{Pair{String,String}}
    latent::Vector{Pair{String,String}}
    coordinates::Dict{String,String}
    factors::Vector{String}
    logweights::Vector{Float64}
end

function Program(plan, layout)
    Program(plan, layout, P.coordinate_names(layout), Dict(), Dict(), [], Dict(),
            [], [], [], [], Dict(), [], [])
end

# Prefix and number all identifiers. Submodel paths can contain dots, and two
# different paths can have the same spelling after sanitizing them.
function identifier(p, key)
    get!(p.names, key) do
        suffix = replace(string(key), r"[^A-Za-z0-9_]" => "_")
        "v$(length(p.names)+1)_$suffix"
    end
end

function input!(p, name)
    require(haskey(p.plan.columns, name), "missing bound input $name")
    a = p.plan.columns[name]
    require(eltype(a) <: Real && ndims(a) <= 2 && all(>(0), size(a)),
            "expected a real scalar, vector or matrix for $name")
    require(all(isfinite, a), "nonfinite data for $name")
    if eltype(a) <: Integer
        require(all(v -> typemin(Int32) <= v <= typemax(Int32), a), "integer range for $name")
        base = all(>(0), a) ? "posintegers" : all(>=(0), a) ? "nonnegintegers" : "integers"
        values = Int.(a)
    else
        base = "reals"
        values = Float64.(a)
        require(all(isfinite, values), "data out of Float64 range for $name")
    end
    id = identifier(p, name)
    if !haskey(p.data, id)
        # JSON arrays nest by row. Julia's iteration over a matrix is column-major.
        p.data[id] = ndims(a)==2 ? [collect(row) for row in eachrow(values)] : values
        push!(p.inputs, id => domain(base, size(a)))
    end
    Value("bound.$id", size(a))
end

function value(p, key::Symbol)
    get!(p.values, key) do
        require(!(key in p.plan.draw_source.observed), "observation $key read before its draw")
        input!(p, key)
    end
end

function value(p, x::Real)
    require(isfinite(Float64(x)), "nonfinite literal")
    Value(string(Float64(x)), ())
end

function call_parts(x)
    if Meta.isexpr(x, :.) && length(x.args)==2 && Meta.isexpr(x.args[2], :tuple)
        return x.args[1], x.args[2].args, true
    elseif Meta.isexpr(x, :call)
        h = first(x.args)
        if h isa Symbol && startswith(string(h), ".")
            return Symbol(chop(string(h); head=1, tail=0)), x.args[2:end], true
        end
        return h, x.args[2:end], false
    end
    throw(ArgumentError("FlatPPL export: unsupported expression $x"))
end

function index_value(p, node, arg, limit)
    if arg isa Integer
        require(1 <= arg <= limit, "index $arg outside $node")
        return Value(string(arg), ())
    end
    require(arg isa Symbol && haskey(p.plan.columns, arg), "expected a bound index in $node")
    index = p.plan.columns[arg]
    require(eltype(index) <: Integer && ndims(index)<=1 && all(i -> 1 <= i <= limit, index),
            "invalid indices in $node")
    input!(p, arg)
end

function common_dims(args)
    dims = ()
    for v in args
        isempty(v.dims) && continue
        require(isempty(dims) || dims == v.dims, "incompatible broadcast shapes in $args")
        dims = v.dims
    end
    dims
end

function arithmetic(op, args, dotted)
    if op == :* && !dotted && length(args)==2
        a, b = args
        if length(a.dims)==2 && !isempty(b.dims)
            require(a.dims[2] == b.dims[1], "incompatible product $a * $b")
            return Value("($a * $b)", (a.dims[1], Base.tail(b.dims)...))
        end
        require(isempty(a.dims) || isempty(b.dims), "unsupported product $a * $b")
        dotted = true
    elseif op == :* && dotted && length(args)==2
        a, b = args
        if length(a.dims)==1 && length(b.dims)==2 && only(a.dims)==first(b.dims)
            return Value("(diagmat($a) * $b)", b.dims)
        end
    elseif op == :/ && !dotted
        require(length(args)==2 && isempty(args[2].dims), "unsupported matrix division")
        dotted = true
    end
    dims = common_dims(args)
    if op == :- && length(args)==1
        return Value("(-$(only(args)))", dims)
    end
    require(length(args)>=2, "invalid arity for $op")
    dot = dotted && !isempty(dims) ? "." : ""
    Value("(" * join(args, " $dot$op ") * ")", dims)
end

function value(p, node::Expr)
    if node.head === :vect
        require(!isempty(node.args) && all(x -> x isa Real, node.args), "unsupported vector $node")
        return Value("[" * join(value.(Ref(p), node.args), ", ") * "]", (length(node.args),))
    elseif node.head === :ref
        x = value(p, node.args[1])
        require(length(node.args)-1 == length(x.dims), "unsupported indexing in $node")
        indices = [index_value(p,node,k,n) for (k,n) in zip(node.args[2:end],x.dims)]
        require(count(i -> !isempty(i.dims), indices) <= 1, "multiple vector indices in $node")
        return Value("$x[" * join(indices,", ") * "]", common_dims(indices))
    end
    op, terms, dotted = call_parts(node)
    args = [value(p, t) for t in terms]
    if op in (:+, :-, :*, :/, :^)
        return arithmetic(op, args, dotted)
    elseif op === :vcat && !isempty(args)
        require(all(a -> length(a.dims)<=1, args), "only vectors can be concatenated in $node")
        pieces = [isempty(a.dims) ? "[$a]" : a.code for a in args]
        return Value("cat(" * join(pieces,", ") * ")", (sum(a -> prod(a.dims),args),))
    elseif op === :transpose && length(args)==1 && length(only(args).dims)==2
        return Value("transpose($(only(args)))", reverse(only(args).dims))
    elseif op in (:exp,:log,:sqrt,:abs,:log1p,:expm1,:sin,:cos,:tanh) && length(args)==1
        x = only(args)
        require(isempty(x.dims) || dotted, "unsupported array function $node")
        return Value(string(op, isempty(x.dims) ? "" : ".", "(", x, ")"), x.dims)
    end
    throw(ArgumentError("FlatPPL export: unsupported operation $op in $node"))
end
value(p, x) = throw(ArgumentError("FlatPPL export: unsupported expression $x"))

# FlatPPL parameterizes Exponential and Gamma by rate. RKPPL uses scale.
function law(p, rhs, dims)
    op, terms, dotted = call_parts(rhs)
    if op === :LKJCholesky
        require(!dotted && length(terms)==2 && dims == (terms[1],terms[1]),
                "expected a fixed LKJ dimension matching $dims")
        eta = value(p, terms[2])
        require(isempty(eta.dims), "LKJ concentration must be scalar")
        return "LKJCholesky($(first(dims)), $eta)"
    elseif op === :restricted
        # A FlatPPL draw must be normalized. Restore the original RKPPL
        # measure's constant mass on the posterior, once per scalar.
        r = P._restriction(rhs)
        require(r !== nothing && P._symmetric_half(r) && terms[2]==0 && terms[3] in (:Inf,Inf),
                "expected the positive half of a symmetric distribution in $rhs")
        inner = law(p, first(terms), ())
        push!(p.logweights, -log(2.0)*prod(dims))
        text = "normalize(truncate($inner, interval(0.0, inf)))"
        return isempty(dims) ? text : "iid($text, $(shape(dims)))"
    end
    require(op in (:Normal, :LogNormal, :Bernoulli, :BernoulliLogit, :Binomial,
                   :BinomialLogit, :Poisson, :PoissonLog, :StudentT, :Exponential, :Gamma),
            "unsupported distribution $rhs")
    args = [value(p, t) for t in terms]
    axes = common_dims(args)
    require(isempty(axes) || (dotted && axes == dims), "draw shape mismatch for $rhs")
    dot = isempty(axes) ? "" : "."
    if op === :BernoulliLogit && length(args)==1
        text = "Bernoulli$dot(invlogit$dot($(only(args))))"
    elseif op === :BinomialLogit && length(args)==2
        n, logit = args
        link = isempty(logit.dims) ? "invlogit" : "invlogit."
        text = "Binomial$dot($n, $link($logit))"
    elseif op === :PoissonLog && length(args)==1
        text = "Poisson$dot(exp$dot($(only(args))))"
    elseif op === :StudentT && length(args)==3
        nu, loc, scale = args
        require(isempty(nu.dims), "vector degrees of freedom in $rhs")
        text = "locscale$dot(StudentT($nu), $loc, $scale)"
    elseif (op === :Exponential && length(args)==1) || (op === :Gamma && length(args)==2)
        scale = last(args)
        div = isempty(scale.dims) ? "/" : "./"
        prefix = op === :Gamma ? "$(first(args)), " : ""
        text = "$op$dot($prefix(1.0 $div $scale))"
    elseif (op in (:Normal, :LogNormal, :Binomial) && length(args)==2) ||
           (op in (:Bernoulli, :Poisson) && length(args)==1)
        text = "$op$dot(" * join(args, ", ") * ")"
    else
        throw(ArgumentError("FlatPPL export: unsupported distribution $rhs"))
    end
    isempty(axes) && !isempty(dims) ? "iid($text, $(shape(dims)))" : text
end

function latent!(p, name, id, lhs)
    i = findfirst(e -> e.name == name, p.layout.entries)
    require(i !== nothing, "missing sampler layout for $name")
    e = p.layout.entries[i]
    dims = Tuple(e.dims)
    require(e.kind in (:sampled,:array,:cholesky_corr), "unsupported layout $(e.kind) for $name")
    require(length(dims)<=2 && all(>(0),dims), "unsupported axes for $name")
    if e.kind === :cholesky_corr
        k = first(dims)
        require(e.transform===:lkj && k in (2,3) && dims==(k,k) && e.size==k*(k-1)÷2,
                "unsupported LKJ layout for $name")
        push!(p.factors, id)
        base = "reals"
        coords = ["$id[$j]" for j in 1:e.size]
    else
        require(e.transform in (:identity,:exp) || (e.transform===:floored && e.lo==0),
                "unsupported transform $(e.transform) for $name")
        require(prod(dims)==e.size, "layout size mismatch for $name")
        require(isempty(dims) || Meta.isexpr(lhs,:ref), "expected sized draw for $name")
        base = e.transform===:identity ? "reals" : "interval(0.0, inf)"
        coords = isempty(dims) ? [id] :
            ["$id[" * join(Tuple(I), ",") * "]" for I in vec(collect(CartesianIndices(dims)))]
    end
    # Match the target's explicit subscripts to the RK layout, never to the
    # order of statements, which can differ from both samplers' packed orders.
    for (j,key) in enumerate(coords)
        p.coordinates[key] = string(p.labels[e.offset+j-1])
    end
    push!(p.latent, id => domain(base, dims))
    dims
end

function emit!(p, st)
    src = p.plan.draw_source
    if Meta.isexpr(st, :(=))
        name, rhs = st.args
        require(name isa Symbol, "unsupported assignment $st")
        # Data-only preparation (e.g. hcat of design columns or group-level
        # indexing) is already materialized in this binding by RKPPL.
        (haskey(p.plan.columns, name) || name in src.unreached) && return
        require(!haskey(p.values,name), "duplicate assignment to $name")
        x = value(p,rhs)
        id = identifier(p,name)
        push!(p.statements, "$id = $x")
        p.values[name] = Value(id,x.dims)
    elseif Meta.isexpr(st, :call, 3) && st.args[1] in (:~, Symbol(".~"))
        _, lhs, rhs = st.args
        name = Meta.isexpr(lhs,:ref) ? lhs.args[1] : lhs
        require(name isa Symbol && !haskey(p.values,name), "unsupported or repeated draw $lhs")
        id = identifier(p,name)
        if name in src.observed
            require(lhs isa Symbol, "indexed observation $lhs")
            x = input!(p,name)
            push!(p.observed, id => x.code)
            dims = x.dims
        else
            dims = latent!(p,name,id,lhs)
        end
        dist = law(p,rhs,dims)
        push!(p.statements, "$id ~ $dist")
        push!(p.joint, id => id)
        p.values[name] = Value(id,dims)
    else
        throw(ArgumentError("FlatPPL export: unsupported statement $st"))
    end
end

"""
    flatppl_source(built, plan)

Build a data-bound core FlatPPL program for an RKPPL sampler, including the
joint distribution, conditioning observations and log-density query. Supply
the kernel and the exact plan it was built for. No source text is evaluated.
"""
function flatppl_source(built, plan::P.StructuralPlan)
    # Use the same binding and model consistency check as RKPPL's C++ entry.
    built = P._entry_build(built, plan, "flatppl_source")
    src = plan.draw_source
    require(src !== nothing, "missing RKPPL draw source")
    require(isempty(src.generated), "generated quantities $(src.generated)")
    require(isempty(plan.marginalized_integers), "marginalized integer variables")
    require(isempty(plan.indexed_observations), "indexed observations")
    require(isempty(plan.scans), "scan statements")
    p = Program(plan, built.layout)
    for st in src.model.args
        st isa LineNumberNode && continue
        emit!(p,st)
    end
    require(!isempty(p.observed) && length(p.observed)==length(src.observed),
            "expected one draw per observed variable")
    require(!isempty(p.latent) && length(p.latent)==length(p.layout.entries),
            "missing latent draws")
    require(length(p.coordinates)==p.layout.total==length(unique(values(p.coordinates))),
            "incomplete sampler coordinate map")
    correction = isempty(p.logweights) ? "" : " + ($(sum(p.logweights)))"
    code = """
    flatppl_compat = "0.1"
    bound = load_data("data.json", cartprod($(record(p.inputs))))

    $(join(p.statements, "\n"))

    joint = lawof(record($(record(p.joint))))
    posterior = restrict(joint, record($(record(p.observed))))
    point = elementof(cartprod($(record(p.latent))))
    inputs = point
    outputs = logdensityof(posterior, point)$correction
    """
    meta = (; format="RKPPL-FlatPPL-1", rkppl=string(pkgversion(P)),
              symbols=Dict(v=>string(k) for (k,v) in p.names),
              observations=first.(p.observed), coordinates=p.coordinates,
              correlation_factors=p.factors)
    (; code, data=p.data, meta)
end

"""
    write_flatppl(built, plan, destination; cli=nothing)

Publish the program in a fresh directory, optionally checking it with the
FlatPPL Rust CLI first. The directory includes the observed data.
"""
function write_flatppl(built, plan, destination; cli=nothing)
    dest = abspath(destination)
    require(!ispath(dest), "destination already exists: $dest")
    out = flatppl_source(built,plan)
    mkpath(dirname(dest))
    mktempdir(dirname(dest)) do work
        stage = mkdir(joinpath(work,"model"))
        src = joinpath(stage,"main.flatppl")
        write(src,out.code)
        write(joinpath(stage,"data.json"), JSON.json(out.data))
        write(joinpath(stage,"map.json"), JSON.json(out.meta))
        if cli !== nothing
            ir = joinpath(work,"checked.flatpir")
            run(`$cli infer $src $ir`)
            require(isfile(ir) && filesize(ir)>0, "missing compiler output")
        end
        open(joinpath(stage,"SHA256SUMS"),"w") do io
            for file in ("main.flatppl","data.json","map.json")
                hash = open(SHA.sha256, joinpath(stage,file))
                println(io,bytes2hex(hash),"  ",file)
            end
        end
        mv(stage,dest)
    end
    dest
end
end

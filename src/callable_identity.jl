# src/callable_identity.jl — what a callable contributes to a model's identity.
#
# Serialization is a transport format, not a fingerprint. For a generated
# function (anonymous, a closure, a local or keyword-body function) it writes
# what names that function in this process. In `Main` that is the whole type:
# the generated name, the file and line of its methods and process-wide object
# numbers. Elsewhere it is the module and generated name, without the body. So
# the same model has another digest after one more anonymous definition, on
# another line or once another anonymous function has been serialized, while a
# changed body in a package keeps its digest.
#
# Here a value holding a generated function enters an identity through what the
# function computes: its methods' signatures and lowered code, and its captured
# values through ordinary serialization. Everything else serializes unchanged,
# so an identity of a model without generated functions keeps its bytes.

mutable struct _BRMCallableSerializer{I<:IO} <: Serialization.AbstractSerializer
    io::I
    counter::Int
    table::IdDict{Any,Any}
    pending_refs::Vector{Int}
    # The generated function types met so far, each by its first-visit position,
    # so a repeated or recursive reference ends in that position.
    generated::IdDict{Core.TypeName,Int}
end
_BRMCallableSerializer(io) = _BRMCallableSerializer(io, 0, IdDict{Any,Any}(), Int[],
    IdDict{Core.TypeName,Int}())

# A named function's type is `#name`, its instance bound to `name`. Every other
# hidden function type has a generated name; a keyword body such as `##f#3` is
# bound too, under a name that is itself generated.
function _brm_generated_function_type(@nospecialize(t::DataType))
    t <: Function || return false
    name = String(t.name.name)
    startswith(name, '#') || return false
    bound = chop(name; head=1, tail=0)
    '#' in bound && return true
    !(isdefined(t.name.module, Symbol(bound)) && getglobal(t.name.module, Symbol(bound)) isa t)
end

# Without line information and local names, which lowered code keeps beside `code`.
_brm_method_form(m::Method) = (m.sig, m.nargs, m.isva,
    m.source === nothing ? nothing : _brm_method_code(m))

# Julia 1.11 can lower exp(x) to a separate read of exp followed by a
# call through that temporary. After the first lookup of exp it can put
# the same constant directly in the call. Use the latter form for both.
function _brm_method_code(m::Method)
    code = Base.uncompressed_ast(m).code
    VERSION.major == 1 && VERSION.minor == 11 || return code

    # Work on the uncompressed copy. Only fold constant reads into the
    # next operation. Keep generated bindings, mutable reads and unused
    # statements. A module lookup can itself expose another constant.
    removed = falses(length(code))
    start = 1
    for i in eachindex(code)
        stmt = Core.Compiler.ssamap(code[i]) do ref
            g = code[ref.id]
            removed[ref.id] && return g
            ref.id >= start && g isa GlobalRef && !startswith(String(g.name), '#') &&
                isdefined(g.mod, g.name) && isconst(g.mod, g.name) || return ref
            removed[ref.id] = true
            g
        end
        stmt isa Expr && (stmt = _brm_module_property(stmt))
        code[i] = stmt
        stmt isa Union{GlobalRef, Core.SlotNumber} || (start = i + 1)
    end
    any(removed) || return code

    # SSA values and branch destinations both use statement numbers. A
    # branch to a removed read now targets the next surviving statement.
    offsets = cumsum(removed)
    label(i) = i <= 1 ? i : i - offsets[i - 1]
    deleteat!(code, removed)
    for i in eachindex(code)
        stmt = Core.Compiler.ssamap(ref -> Core.SSAValue(label(ref.id)), code[i])
        if stmt isa Core.GotoNode
            stmt = Core.GotoNode(label(stmt.label))
        elseif stmt isa Core.GotoIfNot
            stmt = Core.GotoIfNot(stmt.cond, label(stmt.dest))
        elseif stmt isa Core.EnterNode
            stmt = Core.EnterNode(stmt, label(stmt.catch_dest))
        end
        code[i] = stmt
    end
    code
end

# Follow Serialization.serialize_typename: keep the original method order on
# Julia 1.10–1.11. With Julia 1.12's shared method table, look up all calls
# to the wrapper, including closures for which we have only the type.
function _brm_serialize_methods(s, name::Core.TypeName)
    @static if hasfield(Core.TypeName, :mt)
        positional = collect(Base.MethodList(name.mt))
    else
        matches = Base._methods_by_ftype(Tuple{name.wrapper, Vararg}, -1, Base.get_world_counter())
        positional = Method[m.method for m in matches]
    end
    serialize(s, map(_brm_method_form, positional))
    serialize(s, map(_brm_method_form, collect(methods(Core.kwcall, (Any, name.wrapper, Vararg)))))
end

function Serialization.serialize_type_data(s::_BRMCallableSerializer, @nospecialize(t::DataType))
    _brm_generated_function_type(t) ||
        return invoke(Serialization.serialize_type_data, Tuple{Any,DataType}, s, t)
    name = t.name
    if haskey(s.generated, name)
        serialize(s, s.generated[name])
    else
        s.generated[name] = length(s.generated)
        # Reflection sees the latest methods. Read their global bindings in
        # that world too, including a freshly defined inner or keyword body.
        Base.invokelatest(_brm_serialize_methods, s, name)
    end
    serialize(s, t.parameters)
end

# Lowered code names imported bindings through the enclosing module's scope
# (`GlobalRef(Main, :+)` vs `GlobalRef(MyDriver, :+)`). Resolve a defined
# binding to its defining module whenever that module holds the identical
# binding under the same name, so two modules calling the same imported function
# or type produce the same digest while shadowed definitions and aliased imports
# (`import Base: sin as cos`) stay distinct.
function _brm_canonical_globalref(g::GlobalRef, @nospecialize(value))
    owner = which(g.mod, g.name)
    if owner !== g.mod && isdefined(owner, g.name) && getglobal(owner, g.name) === value
        return GlobalRef(owner, g.name)
    end
    # A module's own constant binding for a module (`Main.Base` vs `Driver.Base`)
    # names that module itself; canonicalize to its self-binding when it has one.
    if value isa Module && isconst(g.mod, g.name)
        mname = nameof(value)
        if isdefined(value, mname) && getglobal(value, mname) === value
            return GlobalRef(value, mname)
        end
    end
    g
end

# Lowered code reaches a nested generated function through its generated global,
# and other bindings through the enclosing module's `GlobalRef`.
function Serialization.serialize(s::_BRMCallableSerializer, g::GlobalRef)
    if isdefined(g.mod, g.name)
        value = getglobal(g.mod, g.name)
        if startswith(String(g.name), '#')
            t = value isa Type ? Base.unwrap_unionall(value) : typeof(value)
            t isa DataType && _brm_generated_function_type(t) && return serialize(s, value)
        end
        g = _brm_canonical_globalref(g, value)
    end
    invoke(serialize, Tuple{Serialization.AbstractSerializer,GlobalRef}, s, g)
end

# In `Main`, Julia lowers `Base.exp` directly to `GlobalRef(Base, :exp)`; in
# another module it emits `Base.getproperty(GlobalRef(mod, :Base), :exp)`.
# Fold a `getproperty` on a constant module binding to that `GlobalRef` so a
# qualified call hashes identically from `Main` and from any module.
function _brm_module_property(ex::Expr)
    if ex.head === :call && length(ex.args) == 3 &&
            ex.args[1] isa GlobalRef && ex.args[2] isa GlobalRef &&
            ex.args[3] isa QuoteNode && ex.args[3].value isa Symbol
        callee, target = ex.args[1], ex.args[2]
        if isdefined(callee.mod, callee.name) && isconst(callee.mod, callee.name) &&
                getglobal(callee.mod, callee.name) === Base.getproperty &&
                isdefined(target.mod, target.name) && isconst(target.mod, target.name)
            mod = getglobal(target.mod, target.name)
            mod isa Module && return GlobalRef(mod, ex.args[3].value)
        end
    end
    ex
end

function Serialization.serialize(s::_BRMCallableSerializer, ex::Expr)
    ref = _brm_module_property(ex)
    ref isa GlobalRef && return serialize(s, ref)
    invoke(serialize, Tuple{Serialization.AbstractSerializer,Expr}, s, ex)
end

# Ordinary serialization writes an array it has met before as a reference to its first
# place, so two inputs that are one array read differently from two equal arrays.
# `_brm_serialize_values` refers to an equal array the same way. Its bytes are the
# ordinary ones unless two separate arrays are equal.
struct _BRMArrayValue
    array::Array
end
Base.hash(x::_BRMArrayValue, h::UInt) = hash(x.array, hash(typeof(x.array), h))
Base.:(==)(a::_BRMArrayValue, b::_BRMArrayValue) = _brm_same_value(a.array, b.array)
_brm_same_value(a, b) = a === b
_brm_same_value(a::T, b::T) where {T<:Array} =
    a === b || size(a) == size(b) && all(((x, y),) -> _brm_same_value(x, y), zip(a, b))

mutable struct _BRMValueSerializer{I<:IO} <: Serialization.AbstractSerializer
    io::I
    counter::Int
    table::IdDict{Any,Any}
    pending_refs::Vector{Int}
    arrays::Dict{_BRMArrayValue,Array}
end
_BRMValueSerializer(io) = _BRMValueSerializer(io, 0, IdDict{Any,Any}(), Int[],
    Dict{_BRMArrayValue,Array}())
function Serialization.serialize_cycle(s::_BRMValueSerializer, @nospecialize(x))
    first_equal = x isa Array ? get!(s.arrays, _BRMArrayValue(x), x) : x
    invoke(Serialization.serialize_cycle, Tuple{Serialization.AbstractSerializer,Any},
        s, first_equal)
end
function _brm_serialize_values(io, x)
    s = _BRMValueSerializer(io)
    Serialization.writeheader(s)
    serialize(s, x)
end

_brm_value_digest(x, write=serialize) = (io = IOBuffer(); write(io, x); bytes2hex(sha256(take!(io))))
_brm_equal_value_digest(x) = _brm_value_digest(x, _brm_serialize_values)

# `x` itself, or a digest of what it computes when it holds a generated function.
function _brm_stable_value(x)
    io = IOBuffer()
    s = _BRMCallableSerializer(io)
    serialize(s, x)
    isempty(s.generated) ? x : "generated-callable:" * bytes2hex(sha256(take!(io)))
end

_brm_stable_bindings(bindings::Vector{Pair{Symbol,Any}}) =
    Pair{Symbol,Any}[name => _brm_stable_value(value) for (name, value) in bindings]

# Where a line or a macro call was written, as `show` prints a `LineNumberNode`:
# `#= file:line =#`, or `#= line n =#` without a file. The same model loaded from
# another checkout, depot or host prints another place, so an identity text
# reads every place as `#= line 0 =#`.
const _BRM_PLACE = r"#= (?:line \d+|[^\n]*?:\d+) =#"
const _BRM_PLACE_LINE = Regex("(?m)^[ \\t]*" * _BRM_PLACE.pattern * "[ \\t]*\\n")
_brm_unlocated_text(text::AbstractString) = replace(text, _BRM_PLACE => "#= line 0 =#")
# The text without places, and without the lines that hold nothing else.
_brm_without_places(text::AbstractString) =
    replace(text, _BRM_PLACE_LINE => "", _BRM_PLACE * r" ?" => "")

# A model's declaration as source text. Outside a plate cell a callable prints as
# what names it in this process (`Normal(#3(mu), 0.8)`), which a rebuilt model
# does not reproduce. What it computes is the bindings' part of an identity.
# A function cell prints its statements as written, so a macro call or block in
# one (`@plate for …`) prints its place: read without it, a declaration that a
# fitted state stored in one checkout matches the model in another (snag
# `fitted-state-dec-45b5893b`). `:brm_declaration` asks `show` for this text: a
# reader's print names no place, and names a collection's groups by their members.
_brm_stable_declaration(text::AbstractString) =
    replace(_brm_unlocated_text(text), r"#[^\s()\[\],;.\"]*\d" => "#generated")
# `sprint(show, x; context)` written out: `sprint` compiles once per model's
# type, this once for every model (snag `brm-methods-spec-39436695`).
Base.@nospecializeinfer function _brm_declaration_text(@nospecialize(x))
    io = IOBuffer()
    show(IOContext(io, :brm_documentation => false, :brm_declaration => true), x)
    _brm_stable_declaration(String(take!(io)))
end

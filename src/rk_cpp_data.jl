# src/rk_cpp_data.jl — first-fit C++ data preparation for exported RKBRMI models.
#
# RKPPL's `entry_data(plan; derived=false)` and `cpp_entry(rk.model, plan; want=:data)`
# accept BRM's internal lowered inputs (`b_length`, `f_modes_fit`, `f_kernel_fit`,
# `f_boundary_fit`, `f_period_fit`, `f_kernels`, `week_fit`, `x_fit`, ...) so that one
# compiled model supports both first-fit and frozen replay (`077lr1b`) without baking
# sizes or float constants into the model (`0ikeidi`).
#
# For a non-Julia first-fit caller (R, WebAssembly, standalone C++), the `RKBRMI`
# methods of `entry_data`, `entry_kernel`, `cpp_entry`, and `cpp_source` take ONLY the
# fields named in the `@brm` declaration, derive BRM's internal raw inputs and RKPPL's
# `:data` derived values in one entry, and return one record that feeds the unchanged
# `:sampler` and quantity entries. Frozen replay keeps `replay=true` (or
# `cpp_entry(rk.model, rk_bound_plan(rk); want=:data)`).

# ---- `@_brm_source` runtime validation helpers (Julia + C++17 portable) ----

@_brm_source function _brm_cpp_extent(x::Integer)
    x >= 0 || throw(ArgumentError("declared parameter extent must be nonnegative"))
    Int64(x)
end
@_brm_source function _brm_cpp_extent(x::Float64)
    isfinite(x) && x >= 0.0 && floor(x) == x ||
        throw(ArgumentError("declared parameter extent must be a nonnegative integer"))
    Int64(x)
end

@_brm_source function _brm_cpp_hsgp_mode(x::Integer)
    x >= 0 || throw(ArgumentError("hsgp k must be nonnegative"))
    Int64(x)
end
@_brm_source function _brm_cpp_hsgp_mode(x::Float64)
    isfinite(x) && x >= 0.0 && floor(x) == x ||
        throw(ArgumentError("hsgp k must be a nonnegative integer"))
    Int64(x)
end

@_brm_source function _brm_cpp_hsgp_positive_mode(x::Integer)
    x >= 1 || throw(ArgumentError("hsgp k must be positive"))
    Int64(x)
end
@_brm_source function _brm_cpp_hsgp_positive_mode(x::Float64)
    isfinite(x) && x >= 1.0 && floor(x) == x ||
        throw(ArgumentError("hsgp k must be a positive integer"))
    Int64(x)
end

@_brm_source function _brm_cpp_hsgp_modes_vec(xs::AbstractVector, expected::Int64)
    length(xs) == expected ||
        throw(DimensionMismatch("hsgp k length does not match axis count"))
    out = zeros(Int64, expected)
    for i in 1:expected
        out[i] = _brm_cpp_hsgp_mode(xs[i])
    end
    out
end

@_brm_source function _brm_cpp_hsgp_boundary(x::Real)
    v = Float64(x)
    isfinite(v) && v > 1.0 ||
        throw(ArgumentError("hsgp c must be finite and greater than 1"))
    v
end

@_brm_source function _brm_cpp_hsgp_boundary_vec(xs::AbstractVector, expected::Int64)
    length(xs) == expected ||
        throw(DimensionMismatch("hsgp c length does not match axis count"))
    out = zeros(Float64, expected)
    for i in 1:expected
        out[i] = _brm_cpp_hsgp_boundary(xs[i])
    end
    out
end

@_brm_source function _brm_cpp_hsgp_period(x::Real)
    v = Float64(x)
    isfinite(v) && v > 0.0 ||
        throw(ArgumentError("hsgp period must be finite and positive"))
    v
end

@_brm_source function _brm_cpp_hsgp_anchor(x::Real)
    v = Float64(x)
    isfinite(v) || throw(ArgumentError("hsgp anchor must be finite"))
    v
end

@_brm_source function _brm_cpp_hsgp_anchor_vec(xs::AbstractVector, expected::Int64)
    length(xs) == expected ||
        throw(DimensionMismatch("hsgp anchor length does not match axis count"))
    out = zeros(Float64, expected)
    for i in 1:expected
        out[i] = _brm_cpp_hsgp_anchor(xs[i])
    end
    out
end

@_brm_source function _brm_cpp_hsgp_domain_center(lo::Real, hi::Real)
    a = Float64(lo)
    b = Float64(hi)
    isfinite(a) && isfinite(b) && a < b ||
        throw(ArgumentError("hsgp domain requires finite lower < upper"))
    0.5 * (a + b)
end

@_brm_source function _brm_cpp_hsgp_domain_width(lo::Real, hi::Real)
    a = Float64(lo)
    b = Float64(hi)
    isfinite(a) && isfinite(b) && a < b ||
        throw(ArgumentError("hsgp domain requires finite lower < upper"))
    0.5 * (b - a)
end

@_brm_source function _brm_cpp_hsgp_cov_code(code::Integer, n_kernels::Int64)
    1 <= code && code <= n_kernels ||
        throw(ArgumentError("hsgp cov_by code is outside 1:n_kernels"))
    Int64(code)
end
@_brm_source function _brm_cpp_hsgp_cov_code(code::Float64, n_kernels::Int64)
    isfinite(code) && floor(code) == code && 1.0 <= code && code <= Float64(n_kernels) ||
        throw(ArgumentError("hsgp cov_by code is outside 1:n_kernels"))
    Int64(code)
end

@_brm_source function _brm_cpp_hsgp_row_mask(raw::AbstractVector{Bool})
    n = length(raw)
    out = zeros(Float64, n)
    for i in 1:n
        out[i] = raw[i] ? 1.0 : 0.0
    end
    out
end
@_brm_source function _brm_cpp_hsgp_row_mask(raw::AbstractVector)
    n = length(raw)
    out = zeros(Float64, n)
    for i in 1:n
        v = raw[i]
        (v == 0 || v == 1) ||
            throw(ArgumentError("hsgp rows mask must hold Bool or 0/1 values"))
        out[i] = v == 0 ? 0.0 : 1.0
    end
    out
end

@_brm_source function _brm_cpp_t2_k(x::Integer)
    x >= 3 || throw(ArgumentError("t2 k must be at least 3"))
    Int64(x)
end
@_brm_source function _brm_cpp_t2_k(x::Float64)
    isfinite(x) && x >= 3.0 && floor(x) == x ||
        throw(ArgumentError("t2 k must be an integer at least 3"))
    Int64(x)
end

@_brm_source function _brm_cpp_t2_k_vec(xs::AbstractVector, expected::Int64)
    length(xs) == expected ||
        throw(DimensionMismatch("t2 k length does not match axis count"))
    out = zeros(Int64, expected)
    for i in 1:expected
        out[i] = _brm_cpp_t2_k(xs[i])
    end
    out
end

# ---- First-fit derivation recipes ----

struct _RKFirstFitRecipe
    expr::Any
    deps::Tuple{Vararg{Symbol}}
end

const _RK_CPP_SCALAR_TYPES = Union{Float64,Float32,Int64,Int32,UInt64,UInt32,Bool}

function _rk_cpp_is_numeric_value(val)
    val isa _RK_CPP_SCALAR_TYPES && return true
    if val isa AbstractVector
        T = eltype(val)
        T <: _RK_CPP_SCALAR_TYPES && isconcretetype(T) && return true
        T <: AbstractVector && eltype(T) <: _RK_CPP_SCALAR_TYPES &&
            isconcretetype(eltype(T)) && return true
        return false
    elseif val isa AbstractMatrix
        T = eltype(val)
        return T <: _RK_CPP_SCALAR_TYPES && isconcretetype(T)
    end
    false
end

function _rk_cpp_check_decl_value(name::Symbol, val)
    _rk_cpp_is_numeric_value(val) && return val
    throw(ArgumentError(
        "first-fit C++ data entry: declaration input `$name` has type `$(typeof(val))`, " *
        "which is not a numeric scalar or dense numeric array supported by the C++ ABI " *
        "(use `replay=true` if this input is frozen at Julia fit time)"))
end

function _rk_cpp_normalize_decl_value(name::Symbol, val, bound)
    if bound !== nothing
        # When the declaration field is already a direct RKPPL raw input, keep the
        # exact bound value/type (e.g. Float64 promotion or range) so the entry matches
        # `:sampler`'s ABI verbatim.
        return _rk_cpp_check_decl_value(name, bound)
    end
    if val isa Bool
        return val
    elseif val isa Integer
        return Int64(val)
    elseif val isa AbstractFloat
        return Float64(val)
    elseif val isa AbstractVector{<:Integer} && !(val isa AbstractVector{Bool})
        return eltype(val) === Int64 || eltype(val) === Int32 ? val : collect(Int64, val)
    elseif val isa AbstractVector{<:AbstractFloat}
        return eltype(val) === Float64 || eltype(val) === Float32 ? val : collect(Float64, val)
    end
    _rk_cpp_check_decl_value(name, val)
end

function _rk_cpp_constant_expr(val, serial::Base.RefValue{Int})
    if val isa Bool
        return val
    elseif val isa Integer
        return Int64(val)
    elseif val isa AbstractFloat
        return Float64(val)
    elseif val isa AbstractVector{<:Real}
        T = eltype(val) <: Integer ? :Int64 : :Float64
        isempty(val) && return Expr(:call, :zeros, T, 0)
        elems = [T === :Int64 ? Int64(v) : Float64(v) for v in val]
        return Expr(:ref, T, elems...)
    elseif val isa AbstractMatrix{<:Real}
        T = eltype(val) <: Integer ? :Int64 : :Float64
        m, n = size(val)
        serial[] += 1
        tmp = Symbol(:_brm_const_mat_, serial[])
        stmts = Any[:($tmp = zeros($T, $m, $n))]
        for j in 1:n, i in 1:m
            entry = T === :Int64 ? Int64(val[i, j]) : Float64(val[i, j])
            push!(stmts, :($tmp[$i, $j] = $entry))
        end
        push!(stmts, tmp)
        return Expr(:block, stmts...)
    end
    throw(ArgumentError(
        "first-fit C++ data entry: constant of unsupported type `$(typeof(val))`"))
end

const _RK_CPP_EXTENT_CALLABLES = Dict{Any,Symbol}(
    Base.:+ => :+,
    Base.:- => :-,
    Base.:* => :*,
    Base.:/ => :/,
    Base.div => :div,
    Base.fld => :fld,
    Base.cld => :cld,
    Base.rem => :rem,
    Base.mod => :mod,
    Base.min => :min,
    Base.max => :max,
    Base.abs => :abs,
    Base.length => :length,
    Base.size => :size,
    Base.Int => :Int64,
    Base.Int64 => :Int64,
    Base.Int32 => :Int32,
    Base.floor => :floor,
    Base.ceil => :ceil,
)

function _rk_cpp_lower_extent_expr(node, decl_raw::AbstractDict{Symbol},
        deps::Vector{Symbol}, extent_name::Symbol)
    if node isa Integer && !(node isa Bool)
        return Int64(node)
    elseif node isa Real && !(node isa Bool)
        return Float64(node)
    elseif node isa _BRMPreparedRef
        haskey(decl_raw, node.name) || throw(ArgumentError(
            "first-fit C++ data entry: extent `$extent_name` reads `$(node.name)`, " *
            "which is not a raw `@brm` declaration data field"))
        node.name in deps || push!(deps, node.name)
        return node.name
    elseif node isa _BRMPreparedExpr
        isempty(node.kwargs) || throw(ArgumentError(
            "first-fit C++ data entry: extent `$extent_name` uses keyword call " *
            "`$(node.callable)`, which is not supported"))
        lowered = [_rk_cpp_lower_extent_expr(arg, decl_raw, deps, extent_name)
            for arg in node.args]
        node.callable === getindex && return Expr(:ref, lowered...)
        op = get(_RK_CPP_EXTENT_CALLABLES, node.callable, nothing)
        op === nothing && throw(ArgumentError(
            "first-fit C++ data entry: extent `$extent_name` calls `$(node.callable)`, " *
            "which is not supported in C++ extent expressions"))
        return Expr(:call, op, lowered...)
    end
    throw(ArgumentError(
        "first-fit C++ data entry: cannot lower extent `$extent_name` source `$(repr(node))`"))
end

function _rk_cpp_scalar_source_expr(src, decl_raw::AbstractDict{Symbol},
        deps::Vector{Symbol}, input_name::Symbol)
    if src isa Tuple && length(src) == 2 && src[1] === :literal
        val = src[2]
        return val isa Integer && !(val isa Bool) ? Int64(val) : Float64(val)
    elseif src isa Tuple && length(src) == 2 && src[1] === :field
        field = src[2]::Symbol
        haskey(decl_raw, field) || throw(ArgumentError(
            "first-fit C++ data entry: `$input_name` depends on `$field`, which is not " *
            "a raw `@brm` declaration data field (constants and data-only assignments " *
            "in smooth settings are not supported; pass `$field` as data or use `replay=true`)"))
        field in deps || push!(deps, field)
        return field
    elseif src isa Tuple && length(src) == 3 && src[1] === :index
        field, idx = src[2]::Symbol, src[3]::Int
        haskey(decl_raw, field) || throw(ArgumentError(
            "first-fit C++ data entry: `$input_name` depends on `$field`, which is not " *
            "a raw `@brm` declaration data field"))
        field in deps || push!(deps, field)
        return Expr(:ref, field, idx)
    end
    throw(ArgumentError(
        "first-fit C++ data entry: unsupported setting source `$(repr(src))` for `$input_name`"))
end

function _rk_cpp_axis_setting_recipe(src, n_axes::Int, scalar_fn::Symbol,
        vec_fn::Symbol, elem_type::Symbol, decl_raw::AbstractDict{Symbol},
        input_name::Symbol)
    deps = Symbol[]
    if src isa Tuple && length(src) == 2 && src[1] === :vector
        field = src[2]::Symbol
        haskey(decl_raw, field) || throw(ArgumentError(
            "first-fit C++ data entry: `$input_name` depends on `$field`, which is not " *
            "a raw `@brm` declaration data field"))
        push!(deps, field)
        return _RKFirstFitRecipe(
            Expr(:call, GlobalRef(@__MODULE__, vec_fn), field, Int64(n_axes)),
            Tuple(deps))
    end
    src isa Tuple && length(src) == n_axes || throw(ArgumentError(
        "first-fit C++ data entry: unexpected axis setting source for `$input_name`"))
    elems = [Expr(:call, GlobalRef(@__MODULE__, scalar_fn),
        _rk_cpp_scalar_source_expr(item, decl_raw, deps, input_name)) for item in src]
    _RKFirstFitRecipe(Expr(:ref, elem_type, elems...), Tuple(deps))
end

function _rk_cpp_raw_decl_columns(brmi::BRMI)
    columns = Dict{Symbol,Any}()
    foreach(op -> _rk_raw_data_columns!(columns, op), _brm_operation_values(brmi))
    columns
end

function _rk_cpp_collect_recipes!(recipes::Dict{Symbol,_RKFirstFitRecipe},
        plan, reg::_RKStructuralPlan, decl_raw::AbstractDict{Symbol},
        raw_inputs::NamedTuple, serial::Base.RefValue{Int})
    # 1. Declared vector, matrix, and MvNormal parameter extents.
    for p in reg.vector_parameters
        if p.extent !== nothing && haskey(raw_inputs, p.extent)
            src = p.spelled isa NamedTuple && haskey(p.spelled, :extent_source) ?
                p.spelled.extent_source : nothing
            src === nothing && throw(ArgumentError(
                "first-fit C++ data entry: extent `$(p.extent)` has no declaration source"))
            deps = Symbol[]
            lowered = _rk_cpp_lower_extent_expr(src, decl_raw, deps, p.extent)
            recipes[p.extent] = _RKFirstFitRecipe(
                Expr(:call, GlobalRef(@__MODULE__, :_brm_cpp_extent), lowered),
                Tuple(deps))
        end
        if p.spelled isa NamedTuple && haskey(p.spelled, :extents)
            for ext in p.spelled.extents
                ext.spelling isa Symbol && haskey(raw_inputs, ext.spelling) || continue
                src = haskey(ext, :source) ? ext.source : nothing
                src === nothing && throw(ArgumentError(
                    "first-fit C++ data entry: matrix extent `$(ext.spelling)` has no declaration source"))
                deps = Symbol[]
                lowered = _rk_cpp_lower_extent_expr(src, decl_raw, deps, ext.spelling)
                recipes[ext.spelling] = _RKFirstFitRecipe(
                    Expr(:call, GlobalRef(@__MODULE__, :_brm_cpp_extent), lowered),
                    Tuple(deps))
            end
        end
    end

    # 2. Smooth terms (HSGP, space × periodic HSGP, t2 splines).
    for pred in reg.predictors, term in pred.terms
        if term.kind === :hsgp
            o = term.options
            sources = get(o, :setting_sources, nothing)
            if get(o, :cov, :exp_quad) === :space_periodic
                sources === nothing && continue
                n_space = length(o.spatial_axes)
                if haskey(raw_inputs, o.modes)
                    deps = Symbol[]
                    k_src = sources.k
                    elems = if k_src isa Tuple && length(k_src) == 2 && k_src[1] === :vector
                        field = k_src[2]::Symbol
                        haskey(decl_raw, field) || throw(ArgumentError(
                            "first-fit C++ data entry: `$(o.modes)` depends on `$field`, " *
                            "which is not a raw `@brm` declaration data field"))
                        push!(deps, field)
                        [Expr(:call, GlobalRef(@__MODULE__, :_brm_cpp_hsgp_positive_mode),
                            Expr(:ref, field, j)) for j in 1:n_space]
                    else
                        [Expr(:call, GlobalRef(@__MODULE__, :_brm_cpp_hsgp_positive_mode),
                            _rk_cpp_scalar_source_expr(k_src[j], decl_raw, deps, o.modes))
                            for j in 1:n_space]
                    end
                    recipes[o.modes] = _RKFirstFitRecipe(Expr(:ref, :Int64, elems...), Tuple(deps))
                end
                if haskey(raw_inputs, o.period_modes)
                    deps = Symbol[]
                    k_src = sources.k
                    item = k_src isa Tuple && length(k_src) == 2 && k_src[1] === :vector ?
                        (:index, k_src[2], n_space + 1) : last(k_src)
                    val_expr = _rk_cpp_scalar_source_expr(item, decl_raw, deps, o.period_modes)
                    recipes[o.period_modes] = _RKFirstFitRecipe(
                        Expr(:ref, :Int64,
                            Expr(:call, GlobalRef(@__MODULE__, :_brm_cpp_hsgp_positive_mode), val_expr)),
                        Tuple(deps))
                end
                if haskey(raw_inputs, o.period_settings) && sources.period !== nothing
                    deps = Symbol[]
                    p_expr = _rk_cpp_scalar_source_expr(sources.period, decl_raw, deps, o.period_settings)
                    recipes[o.period_settings] = _RKFirstFitRecipe(
                        Expr(:ref, :Float64,
                            Expr(:call, GlobalRef(@__MODULE__, :_brm_cpp_hsgp_period), p_expr)),
                        Tuple(deps))
                end
                if haskey(raw_inputs, o.settings) && sources.domain !== nothing
                    deps = Symbol[]
                    elems = Any[1.0 for _ in 1:n_space]
                    for pair in sources.domain
                        lo = _rk_cpp_scalar_source_expr(pair[1], decl_raw, deps, o.settings)
                        hi = _rk_cpp_scalar_source_expr(pair[2], decl_raw, deps, o.settings)
                        push!(elems, Expr(:call, GlobalRef(@__MODULE__, :_brm_cpp_hsgp_domain_center), lo, hi))
                        push!(elems, Expr(:call, GlobalRef(@__MODULE__, :_brm_cpp_hsgp_domain_width), lo, hi))
                    end
                    recipes[o.settings] = _RKFirstFitRecipe(Expr(:ref, :Float64, elems...), Tuple(deps))
                end
                continue
            end
            n_axes = length(term.columns)
            if sources !== nothing
                if haskey(raw_inputs, o.modes)
                    recipes[o.modes] = _rk_cpp_axis_setting_recipe(
                        sources.k, n_axes, :_brm_cpp_hsgp_mode, :_brm_cpp_hsgp_modes_vec,
                        :Int64, decl_raw, o.modes)
                end
                if haskey(o, :inputs)
                    inp = o.inputs
                    if inp.boundary !== nothing && haskey(raw_inputs, inp.boundary) && sources.c !== nothing
                        recipes[inp.boundary] = _rk_cpp_axis_setting_recipe(
                            sources.c, n_axes, :_brm_cpp_hsgp_boundary,
                            :_brm_cpp_hsgp_boundary_vec, :Float64, decl_raw, inp.boundary)
                    end
                    if inp.period !== nothing && haskey(raw_inputs, inp.period) && sources.period !== nothing
                        deps = Symbol[]
                        p_expr = _rk_cpp_scalar_source_expr(sources.period, decl_raw, deps, inp.period)
                        recipes[inp.period] = _RKFirstFitRecipe(
                            Expr(:ref, :Float64,
                                Expr(:call, GlobalRef(@__MODULE__, :_brm_cpp_hsgp_period), p_expr)),
                            Tuple(deps))
                    end
                    if inp.center !== nothing && haskey(raw_inputs, inp.center) && sources.domain !== nothing
                        deps = Symbol[]
                        elems = Any[]
                        for pair in sources.domain
                            lo = _rk_cpp_scalar_source_expr(pair[1], decl_raw, deps, inp.center)
                            hi = _rk_cpp_scalar_source_expr(pair[2], decl_raw, deps, inp.center)
                            push!(elems, Expr(:call, GlobalRef(@__MODULE__, :_brm_cpp_hsgp_domain_center), lo, hi))
                        end
                        recipes[inp.center] = _RKFirstFitRecipe(Expr(:ref, :Float64, elems...), Tuple(deps))
                    end
                    if inp.width !== nothing && haskey(raw_inputs, inp.width) && sources.domain !== nothing
                        deps = Symbol[]
                        elems = Any[]
                        for pair in sources.domain
                            lo = _rk_cpp_scalar_source_expr(pair[1], decl_raw, deps, inp.width)
                            hi = _rk_cpp_scalar_source_expr(pair[2], decl_raw, deps, inp.width)
                            push!(elems, Expr(:call, GlobalRef(@__MODULE__, :_brm_cpp_hsgp_domain_width), lo, hi))
                        end
                        recipes[inp.width] = _RKFirstFitRecipe(Expr(:ref, :Float64, elems...), Tuple(deps))
                    end
                    if inp.anchor !== nothing && haskey(raw_inputs, inp.anchor) && sources.anchor !== nothing
                        recipes[inp.anchor] = _rk_cpp_axis_setting_recipe(
                            sources.anchor, n_axes, :_brm_cpp_hsgp_anchor,
                            :_brm_cpp_hsgp_anchor_vec, :Float64, decl_raw, inp.anchor)
                    end
                end
                if haskey(o, :kernel_input) && haskey(raw_inputs, o.kernel_input) &&
                        sources.cov_code !== nothing
                    deps = Symbol[]
                    c_expr = _rk_cpp_scalar_source_expr(sources.cov_code, decl_raw, deps, o.kernel_input)
                    nk = Int64(length(o.selection.kernels))
                    recipes[o.kernel_input] = _RKFirstFitRecipe(
                        Expr(:ref, :Int64,
                            Expr(:call, GlobalRef(@__MODULE__, :_brm_cpp_hsgp_cov_code), c_expr, nk)),
                        Tuple(deps))
                end
            end
            if get(o, :fit_mask, nothing) !== nothing && haskey(raw_inputs, o.fit_mask)
                src = o.mask_source
                src !== nothing && haskey(decl_raw, src) || throw(ArgumentError(
                    "first-fit C++ data entry: HSGP mask `$(o.fit_mask)` depends on " *
                    "`$(repr(src))`, which is not a raw `@brm` declaration data field"))
                recipes[o.fit_mask] = _RKFirstFitRecipe(
                    Expr(:call, GlobalRef(@__MODULE__, :_brm_cpp_hsgp_row_mask), src),
                    (src,))
            end
            if haskey(o, :fit_group_index) && haskey(raw_inputs, o.fit_group_index)
                throw(ArgumentError(
                    "first-fit C++ data entry: grouped HSGP `orthogonal_to=` input " *
                    "`$(o.fit_group_index)` requires level-code indexing not supported by " *
                    "the first-fit C++ entry (use `replay=true` for frozen levels)"))
            end
        elseif term.kind === :spline && get(term.options, :kind, nothing) === :t2
            o = term.options
            k_src = get(o, :k_source, nothing)
            if k_src !== nothing && haskey(raw_inputs, o.k_fit)
                recipes[o.k_fit] = _rk_cpp_axis_setting_recipe(
                    k_src, 2, :_brm_cpp_t2_k, :_brm_cpp_t2_k_vec,
                    :Int64, decl_raw, o.k_fit)
            end
        end
    end

    # 3. Generated inputs (`_rk_generated_input_entries`): prior data arrays,
    # kernel constant tables, formula-literal prior constants, and refusals for
    # dataset-fitted factor/monotonic levels and data-supplied correlation matrices.
    data_cor_inputs = Set{Symbol}()
    for pred in reg.predictors, term in pred.terms
        for v in values(term.options)
            lc = v isa _BRMMultigroupCorrelation ? v.base : v
            lc isa _BRMLevelCorrelation && lc.kind === :data &&
                push!(data_cor_inputs, _rk_level_factor_name(lc))
        end
    end
    for bucket in reg.ranef_buckets
        v = bucket.level_cor
        lc = v isa _BRMMultigroupCorrelation ? v.base : v
        lc isa _BRMLevelCorrelation && lc.kind === :data &&
            push!(data_cor_inputs, _rk_level_factor_name(lc))
    end
    for (name, entry) in _rk_generated_input_entries(plan)
        haskey(raw_inputs, name) || continue
        haskey(recipes, name) && continue
        if haskey(reg.prior_reads, name)
            src = reg.prior_reads[name].source
            haskey(decl_raw, src) || throw(ArgumentError(
                "first-fit C++ data entry: prior input `$name` depends on `$src`, " *
                "which is not a raw `@brm` declaration data field"))
            recipes[name] = _RKFirstFitRecipe(:(copy($src)), (src,))
        elseif entry.kind === :kernel_constant || entry.kind === :prior_constant
            recipes[name] = _RKFirstFitRecipe(_rk_cpp_constant_expr(entry.value, serial), ())
        elseif entry.kind === :known_correlation
            name in data_cor_inputs && throw(ArgumentError(
                "first-fit C++ data entry: known correlation Cholesky factor `$name` " *
                "comes from a data matrix and is not derived in the first-fit C++ entry " *
                "(use `replay=true` for a fixed correlation)"))
            recipes[name] = _RKFirstFitRecipe(_rk_cpp_constant_expr(entry.value, serial), ())
        elseif entry.kind in (:levels, :level_count)
            throw(ArgumentError(
                "first-fit C++ data entry: `$name` (`$(entry.kind)`) holds factor or " *
                "monotonic levels fitted in Julia at planning time and cannot be derived " *
                "in a first-fit C++ entry (use `replay=true` for frozen levels)"))
        else
            throw(ArgumentError(
                "first-fit C++ data entry: unsupported generated input `$name` (`$(entry.kind)`)"))
        end
    end

    # 4. Direct fit-role twins (`_rk_plan_fit_inputs`: `x_fit`, `week_fit`, `z_fit`,
    # `g_fit`, `_rk_fit_scalar!` 1-element vectors, etc.).
    fits = _rk_plan_fit_inputs(plan)
    for (fit_name, _) in fits
        haskey(raw_inputs, fit_name) || continue
        haskey(recipes, fit_name) && continue
        root = _brm_rk_fit_column(fits, fit_name)
        haskey(decl_raw, root) || continue
        raw_val = decl_raw[root]
        bound_val = getproperty(raw_inputs, fit_name)
        if !(raw_val isa AbstractArray) && bound_val isa AbstractVector && length(bound_val) == 1
            T = eltype(bound_val) <: Integer ? :Int64 : :Float64
            recipes[fit_name] = _RKFirstFitRecipe(Expr(:ref, T, root), (root,))
        elseif raw_val isa AbstractArray && bound_val isa AbstractArray
            _rk_cpp_check_decl_value(root, raw_val)
            expr = if eltype(bound_val) === Float64 && !(eltype(raw_val) <: AbstractFloat) &&
                    !haskey(raw_inputs, root)
                :(Float64.($root))
            elseif eltype(bound_val) === Int64 && !(eltype(raw_val) <: Integer) &&
                    !haskey(raw_inputs, root)
                :(Int64.($root))
            else
                :(copy($root))
            end
            recipes[fit_name] = _RKFirstFitRecipe(expr, (root,))
        else
            throw(ArgumentError(
                "first-fit C++ data entry: fit-role input `$fit_name` twins `$root` " *
                "($(typeof(raw_val)) -> $(typeof(bound_val))), which cannot be derived " *
                "in the first-fit C++ entry"))
        end
    end

    # 5. Renamed plate cell element ports (`_brm_rk_port_columns`).
    for (port_name, col_name) in _brm_rk_port_columns(plan)
        haskey(raw_inputs, port_name) || continue
        haskey(recipes, port_name) && continue
        haskey(decl_raw, col_name) || continue
        _rk_cpp_check_decl_value(col_name, decl_raw[col_name])
        recipes[port_name] = _RKFirstFitRecipe(:(copy($col_name)), (col_name,))
    end

    # 5b. Masked HSGP raw axis sources (`_rk_plan_masked_axis!`: `x = brm_hsgp_masked_axis(x_raw)`).
    for spec in reg.derived
        Meta.isexpr(spec.expression, :_rk_data_preparation, 2) &&
            spec.expression.args[1] === :brm_hsgp_masked_axis || continue
        src = spec.expression.args[2]
        src isa Symbol && haskey(raw_inputs, src) && !haskey(recipes, src) || continue
        axis = spec.label
        haskey(decl_raw, axis) || continue
        _rk_cpp_check_decl_value(axis, decl_raw[axis])
        bound_val = getproperty(raw_inputs, src)
        expr = eltype(bound_val) === Float64 && !(eltype(decl_raw[axis]) <: AbstractFloat) ?
            :(Float64.($axis)) : :(copy($axis))
        recipes[src] = _RKFirstFitRecipe(expr, (axis,))
    end
    nothing
end

function _rk_cpp_design_matrix_recipe(rhs, decl_raw::AbstractDict{Symbol},
        serial::Base.RefValue{Int})
    Meta.isexpr(rhs, :call) && first(rhs.args) === :hcat || return nothing
    operands = rhs.args[2:end]
    isempty(operands) && return nothing
    deps = Symbol[]
    parts = Any[]
    first_ref = nothing
    for op in operands
        if Meta.isexpr(op, :call, 2) && op.args[1] === :ones &&
                Meta.isexpr(op.args[2], :call, 2) && op.args[2].args[1] === :length &&
                op.args[2].args[2] isa Symbol
            ref = op.args[2].args[2]::Symbol
            haskey(decl_raw, ref) && _rk_cpp_is_numeric_value(decl_raw[ref]) || return nothing
            ref in deps || push!(deps, ref)
            first_ref === nothing && (first_ref = ref)
            push!(parts, (:ones, ref))
        elseif op isa Symbol && haskey(decl_raw, op)
            val = decl_raw[op]
            _rk_cpp_is_numeric_value(val) || return nothing
            if val isa AbstractVector
                op in deps || push!(deps, op)
                first_ref === nothing && (first_ref = op)
                push!(parts, (:vec, op))
            elseif val isa AbstractMatrix
                op in deps || push!(deps, op)
                first_ref === nothing && (first_ref = op)
                push!(parts, (:mat, op))
            else
                return nothing
            end
        else
            return nothing
        end
    end
    first_ref === nothing && return nothing
    serial[] += 1
    k = serial[]
    nrows = Symbol(:_brm_dm_n_, k)
    ncols = Symbol(:_brm_dm_p_, k)
    col_idx = Symbol(:_brm_dm_c_, k)
    mat_sym = Symbol(:_brm_dm_X_, k)
    i_sym = Symbol(:_brm_dm_i_, k)
    j_sym = Symbol(:_brm_dm_j_, k)

    nrows_expr = decl_raw[first_ref] isa AbstractMatrix ?
        :(size($first_ref, 1)) : :(length($first_ref))
    col_terms = Any[kind === :mat ? :(size($ref, 2)) : 1 for (kind, ref) in parts]
    ncols_expr = length(col_terms) == 1 ? only(col_terms) : Expr(:call, :+, col_terms...)
    stmts = Any[
        :($nrows = $nrows_expr),
        :($ncols = $ncols_expr),
        :($mat_sym = zeros(Float64, $nrows, $ncols)),
        :($col_idx = 0),
    ]
    for (kind, ref) in parts
        if kind === :ones
            push!(stmts, :($col_idx = $col_idx + 1))
            push!(stmts, :(for $i_sym in 1:$nrows
                $mat_sym[$i_sym, $col_idx] = 1.0
            end))
        elseif kind === :vec
            push!(stmts, :(length($ref) == $nrows ||
                throw(DimensionMismatch("design matrix column length mismatch"))))
            push!(stmts, :($col_idx = $col_idx + 1))
            push!(stmts, :(for $i_sym in 1:$nrows
                $mat_sym[$i_sym, $col_idx] = Float64($ref[$i_sym])
            end))
        else # :mat
            push!(stmts, :(size($ref, 1) == $nrows ||
                throw(DimensionMismatch("design matrix block row count mismatch"))))
            push!(stmts, :(for $j_sym in 1:size($ref, 2)
                $col_idx = $col_idx + 1
                for $i_sym in 1:$nrows
                    $mat_sym[$i_sym, $col_idx] = Float64($ref[$i_sym, $j_sym])
                end
            end))
        end
    end
    push!(stmts, mat_sym)
    _RKFirstFitRecipe(Expr(:block, stmts...), Tuple(deps))
end

function _rk_cpp_emitted_assignments(emitted::_RKEmittedProgram)
    assignments = Dict{Symbol,Any}()
    for stmt in emitted.main.args
        Meta.isexpr(stmt, :(=), 2) && first(stmt.args) isa Symbol || continue
        assignments[first(stmt.args)] = last(stmt.args)
    end
    assignments
end

# Whether `rk` holds a fit's preprocessing on other rows (`reprocess`). A replay
# that keeps the fit's kernel says so. One with a kernel of its own (resampled
# groups) keeps the fit's declaration, whose columns are then not the bound ones.
function _rk_replays_fit(rk::RKBRMI, decl_raw::AbstractDict{Symbol}, raw_inputs::NamedTuple)
    rk.fitted === nothing && rk.generated_design === nothing &&
        rk.model_plan === rk.plan || return true
    any(keys(raw_inputs)) do name
        bound, declared = getproperty(raw_inputs, name), get(decl_raw, name, nothing)
        bound isa AbstractArray{<:Real} && declared isa AbstractArray{<:Real} &&
            !isequal(bound, declared)
    end
end

function _rk_first_fit_data_plan(rk::RKBRMI, raw_inputs::NamedTuple,
        full_inputs::NamedTuple, emitted::Union{Nothing,_RKEmittedProgram}=nothing)
    reg = _rk_regression(rk.plan)
    decl_raw = _rk_cpp_raw_decl_columns(brm_source(rk))
    _rk_replays_fit(rk, decl_raw, raw_inputs) && throw(ArgumentError(
        "first-fit C++ data entry: `rk` is a frozen replay (`reprocess`, or a " *
        "`BRMFittedState`), which keeps the preprocessing of its fit, and this entry " *
        "computes it from the rows it is given; use `replay=true` for the frozen " *
        "replay or export from a first-fit `RKBRMI`"))
    recipes = Dict{Symbol,_RKFirstFitRecipe}()
    serial = Ref(0)
    _rk_cpp_collect_recipes!(recipes, rk.plan, reg, decl_raw, raw_inputs, serial)

    # 6. Emitted design matrices (`X_<target> = hcat(...)`) that RKPPL exposes
    # as raw inputs instead of `:data` outputs.
    if emitted !== nothing
        emitted_defs = _rk_cpp_emitted_assignments(emitted)
        for k in keys(raw_inputs)
            (haskey(recipes, k) || haskey(decl_raw, k)) && continue
            rhs = get(emitted_defs, k, nothing)
            rhs === nothing && continue
            recipe = _rk_cpp_design_matrix_recipe(rhs, decl_raw, serial)
            recipe === nothing || (recipes[k] = recipe)
        end
    end

    decl_set = Set{Symbol}()
    brm_outputs = Symbol[]
    for k in keys(raw_inputs)
        if haskey(recipes, k)
            push!(brm_outputs, k)
            for dep in recipes[k].deps
                push!(decl_set, dep)
            end
        elseif haskey(decl_raw, k)
            _rk_cpp_check_decl_value(k, getproperty(raw_inputs, k))
            push!(decl_set, k)
        else
            throw(ArgumentError(
                "first-fit C++ data entry: model input `$k` is neither a raw `@brm` " *
                "declaration field nor a BRM-internal input with a C++ first-fit " *
                "derivation (use `replay=true` to supply bound inputs directly)"))
        end
    end

    decl_names = Tuple(sort!(collect(decl_set); by=string))
    decl_vals = Tuple(
        _rk_cpp_normalize_decl_value(k, decl_raw[k],
            haskey(raw_inputs, k) ? getproperty(raw_inputs, k) : nothing)
        for k in decl_names)
    decl_data = NamedTuple{decl_names}(decl_vals)
    rkppl_all_derived = Tuple(k for k in keys(full_inputs) if !haskey(raw_inputs, k))
    rkppl_export_indices = Tuple(i for (i, k) in enumerate(rkppl_all_derived) if !(k in decl_set))
    rkppl_derived = Tuple(rkppl_all_derived[i] for i in rkppl_export_indices)
    brm_out_tuple = Tuple(brm_outputs)
    want_names = (brm_out_tuple..., rkppl_derived...)
    (; decl_names, decl_data, brm_outputs=brm_out_tuple, rkppl_all_derived,
       rkppl_export_indices, rkppl_derived, want_names,
       raw_names=keys(raw_inputs), recipes)
end

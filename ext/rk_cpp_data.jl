# ext/rk_cpp_data.jl — RKBRMI overloads for `entry_data`, `entry_kernel`,
# `cpp_entry`, `cpp_source`, `cpp_r_bindings`, and `cpp_wasm_bindings`.
#
# For first-fit C++ / R / WebAssembly callers (`replay=false`, the default),
# `entry_data(rk; derived=false)` returns only the `@brm` declaration's own data
# fields, and `want=:data` builds one composed entry that derives BRM's internal
# raw inputs (`b_length`, `f_modes_fit`, `f_kernel_fit`, `f_kernels`, `week_fit`,
# `x_fit`, ...) and RKPPL's `:data` derived values together. The returned record
# feeds unchanged `:sampler` and quantity entries directly.
#
# Frozen replay keeps `replay=true` (equivalent to calling RKPPL's methods on
# `(rk.model, rk_bound_plan(rk))` directly).

module _RKDataScope
using ReactiveKernels
import BayesianRegressionModels
end

function _rk_cpp_fresh_symbol(base::String, taken::Set{Symbol})
    sym = Symbol(base)
    n = 2
    while sym in taken
        sym = Symbol(base, "_", n)
        n += 1
    end
    push!(taken, sym)
    sym
end

function _rk_first_fit_data_kernel(rk::BRM.RKBRMI, plan)
    raw = ReactiveKernelsPPL.entry_data(plan; derived=false)
    full = ReactiveKernelsPPL.entry_data(plan; derived=true)
    fp = BRM._rk_first_fit_data_plan(rk, raw, full, BRM._rk_retained_program(rk))
    isempty(fp.want_names) && throw(ArgumentError(
        "first-fit data entry: this model has neither BRM-internal raw inputs nor " *
        "derived data values; pass `entry_data(rk; derived=false)` directly to the " *
        "sampler entry"))

    taken = union(Set{Symbol}(fp.decl_names), Set{Symbol}(fp.raw_names),
        Set{Symbol}(fp.want_names), Set{Symbol}(keys(rk.model.spec.ports)))
    raw_sym = _rk_cpp_fresh_symbol("_brm_rkppl_raw", taken)
    out_sym = _rk_cpp_fresh_symbol("_brm_rkppl_out", taken)
    res_sym = _rk_cpp_fresh_symbol("_brm_result", taken)
    dk_sym = _rk_cpp_fresh_symbol("_brm_rkppl_data_kernel", taken)
    rkppl_rec_sym = _rk_cpp_fresh_symbol("_brm_rkppl_data", taken)

    bindings = (;)
    stmts = Any[]
    for k in fp.brm_outputs
        push!(stmts, Expr(:(=), k, fp.recipes[k].expr))
    end

    if !isempty(fp.rkppl_export_indices)
        rkppl_dk = ReactiveKernelsPPL.entry_kernel(rk.model, plan;
            want=:data, record=rkppl_rec_sym)
        bindings = (; dk_sym => rkppl_dk)
        raw_nt = Expr(:tuple, Expr(:parameters,
            [Expr(:kw, k, k) for k in fp.raw_names]...))
        push!(stmts, Expr(:(=), raw_sym, raw_nt))
        push!(stmts, Expr(:(=), out_sym, Expr(:call, dk_sym, raw_sym)))
        if length(fp.rkppl_all_derived) == 1
            push!(stmts, Expr(:(=), only(fp.rkppl_derived), out_sym))
        else
            for i in fp.rkppl_export_indices
                push!(stmts, Expr(:(=), fp.rkppl_all_derived[i], Expr(:ref, out_sym, i)))
            end
        end
    end

    res_nt = Expr(:tuple, Expr(:parameters,
        [Expr(:kw, wn, wn) for wn in fp.want_names]...))
    push!(stmts, Expr(:(=), res_sym, res_nt))
    push!(stmts, Expr(:return, res_sym))

    fn_sym = _rk_cpp_fresh_symbol("_brm_first_fit_data", taken)
    definition = Expr(:(=), Expr(:call, fn_sym, fp.decl_names...), Expr(:block, stmts...))
    spec = KernelSpec(definition; mod=_RKDataScope, bindings)

    decl_types = NamedTuple{fp.decl_names}(
        Tuple(typeof(getproperty(fp.decl_data, k)) for k in fp.decl_names))
    # For >= 2 outputs, emit flat top-level WANT fields (matching RKPPL's
    # `want=:data` C struct layout). For 1 output, emit the 1-field NamedTuple
    # record so R and JavaScript callers still receive a named list/object that
    # merges directly into `:sampler` without knowing BRM's internal field name.
    cpp_want = length(fp.want_names) == 1 ? res_sym : fp.want_names
    (; spec, have_names=fp.decl_names, want_names=fp.want_names,
       result_sym=res_sym, cpp_want, decl_types, decl_data=fp.decl_data)
end

function ReactiveKernelsPPL.entry_data(rk::BRM.RKBRMI;
        derived::Bool=true, replay::Bool=false)
    plan = BRM.rk_bound_plan(rk)
    (derived || replay) && return ReactiveKernelsPPL.entry_data(plan; derived)
    raw = ReactiveKernelsPPL.entry_data(plan; derived=false)
    full = ReactiveKernelsPPL.entry_data(plan; derived=true)
    BRM._rk_first_fit_data_plan(rk, raw, full, BRM._rk_retained_program(rk)).decl_data
end

_rk_cpp_empty_kw(v) = v === nothing || v === ()

function _rk_cpp_filter_data_kwargs(fn::String, kwargs)
    if haskey(kwargs, :gradient) && !_rk_cpp_empty_kw(kwargs[:gradient])
        throw(ArgumentError(
            "$fn(::RKBRMI; want=:data): the data entry cannot be differentiated; " *
            "pass `gradient=:unconstrained` on the sampler entry instead"))
    end
    if haskey(kwargs, :have) && !_rk_cpp_empty_kw(kwargs[:have])
        throw(ArgumentError(
            "$fn(::RKBRMI; want=:data): custom `have=` cuts are not supported on the " *
            "first-fit data entry; pass `replay=true` or use a sampler/quantity entry"))
    end
    (; (k => v for (k, v) in pairs(kwargs) if k !== :gradient && k !== :have)...)
end

function ReactiveKernelsPPL.entry_kernel(rk::BRM.RKBRMI; want=:sampler,
        record::Symbol=:data, replay::Bool=false, kwargs...)
    plan = BRM.rk_bound_plan(rk)
    if want !== :data
        replay && throw(ArgumentError(
            "entry_kernel(::RKBRMI): `replay=true` applies only to `want = :data`"))
        return ReactiveKernelsPPL.entry_kernel(rk.model, plan; want, record, kwargs...)
    end
    replay && return ReactiveKernelsPPL.entry_kernel(rk.model, plan;
        want=:data, record, kwargs...)
    if haskey(kwargs, :have) && !_rk_cpp_empty_kw(kwargs[:have])
        throw(ArgumentError(
            "entry_kernel(::RKBRMI; want=:data): custom `have=` cuts are not supported " *
            "on the first-fit data entry; pass `replay=true` or use a sampler/quantity entry"))
    end
    extra = (; (k => v for (k, v) in pairs(kwargs) if k !== :have)...)
    isempty(extra) || throw(ArgumentError(
        "entry_kernel(::RKBRMI; want=:data): unsupported keywords $(Tuple(keys(extra)))"))
    built = _rk_first_fit_data_kernel(rk, plan)
    record in built.have_names && throw(ArgumentError(
        "entry_kernel(::RKBRMI; want=:data): declaration input `$record` collides " *
        "with the record name; pass a different `record=` keyword"))
    ReactiveKernels.record_input(built.spec, record => built.have_names)
end

function ReactiveKernels.cpp_entry(rk::BRM.RKBRMI; want=:sampler,
        replay::Bool=false, kwargs...)
    plan = BRM.rk_bound_plan(rk)
    if want !== :data
        replay && throw(ArgumentError(
            "cpp_entry(::RKBRMI): `replay=true` applies only to `want = :data`"))
        return ReactiveKernels.cpp_entry(rk.model, plan; want, kwargs...)
    end
    replay && return ReactiveKernels.cpp_entry(rk.model, plan; want=:data, kwargs...)
    fwd = _rk_cpp_filter_data_kwargs("cpp_entry", kwargs)
    built = _rk_first_fit_data_kernel(rk, plan)
    entry_kwargs = haskey(fwd, :name) ? fwd : merge((; name=:data), fwd)
    ReactiveKernels.cpp_entry(built.spec;
        have=built.have_names, want=built.cpp_want, types=built.decl_types, entry_kwargs...)
end

function ReactiveKernels.cpp_source(rk::BRM.RKBRMI; want=:sampler,
        replay::Bool=false, kwargs...)
    plan = BRM.rk_bound_plan(rk)
    if want !== :data
        replay && throw(ArgumentError(
            "cpp_source(::RKBRMI): `replay=true` applies only to `want = :data`"))
        return ReactiveKernels.cpp_source(rk.model, plan; want, kwargs...)
    end
    replay && return ReactiveKernels.cpp_source(rk.model, plan; want=:data, kwargs...)
    fwd = _rk_cpp_filter_data_kwargs("cpp_source", kwargs)
    built = _rk_first_fit_data_kernel(rk, plan)
    base_kw = (; name=get(fwd, :name, :data), runtime=get(fwd, :runtime, :portable))
    extra_kw = (; (k => v for (k, v) in pairs(fwd) if k !== :name && k !== :runtime)...)
    ReactiveKernels.cpp_source(built.spec;
        have=built.have_names, want=built.cpp_want, types=built.decl_types,
        base_kw..., extra_kw...)
end

ReactiveKernels.cpp_r_bindings(rk::BRM.RKBRMI; kwargs...) =
    ReactiveKernels.cpp_r_bindings(ReactiveKernels.cpp_entry(rk; kwargs...))

ReactiveKernels.cpp_wasm_bindings(rk::BRM.RKBRMI; kwargs...) =
    ReactiveKernels.cpp_wasm_bindings(ReactiveKernels.cpp_entry(rk; kwargs...))

struct _RKPopulationQuery
    kernel::ReactiveKernels.KernelSpec
    data::NamedTuple
    sites::NamedTuple
end

ReactiveKernelsPPL.entry_kernel(q::_RKPopulationQuery) = q.kernel
ReactiveKernelsPPL.entry_data(q::_RKPopulationQuery) = q.data
function ReactiveKernels.cpp_entry(q::_RKPopulationQuery; name=:new_groups, kwargs...)
    streams = NamedTuple{keys(q.sites)}(map(_ -> Int64(0), values(q.sites)))
    types = (; unconstrained=Vector{Float64}, data=typeof(q.data),
        streams=typeof(streams), position=Int64)
    ReactiveKernels.cpp_entry(q.kernel; have=keys(types), want=:effects, types, name, kwargs...)
end

# Give blocks with the same grouping one input count and separate keys.
# The first output on that grouping names its count, in binder order.
function _rk_population_signature(binder, population, shapes)
    counts = Pair{Symbol,Int64}[]
    group = Dict{Tuple,Symbol}()
    blocks = keys(binder.level_inputs)
    fields = map(blocks, population.columns, shapes) do block, columns, shape
        count = get!(group, columns) do
            push!(counts, block => first(shape))
            block
        end
        (; columns, count, block)
    end
    NamedTuple{population.sites}(fields), (; counts...)
end

# Splice the same scalar transform that Julia vectorizes into the enclosing
# kernel. The other inputs (such as basis weights) are already standardized.
function _rk_population_results!(body, population, sites, noise, fitted)
    results = Dict{Symbol,Any}(field.block => z for (field, z) in zip(values(sites), noise))
    if !isempty(population.scaled)
        args = Any[results[name] for name in population.scaled]
        append!(args, (Expr(:., :(data.fitted), QuoteNode(name)) for name in keys(fitted)))
        push!(body, :(scaled = transform(unconstrained, $(args...))))
        for (i, name) in enumerate(population.scaled)
            results[name] = length(population.scaled) == 1 ? :scaled : :(scaled[$i])
        end
    end
    fields = [Expr(:kw, field.block, results[field.block]) for field in values(sites)]
    record = Expr(:tuple, Expr(:parameters, fields...))
    push!(body, :(effects = $record), :(return effects))
end

function _rk_population_transform(binder, population)
    population.cut === nothing && return nothing, (;)
    bound = merge(BRM.rk_bound_data(binder.rk), binder.levels.values)
    # C++ takes numerical data at runtime. Select only the inputs the
    # transform reads, including any needed to size the fit's coordinates.
    needed = ReactiveKernels.required_input_names(population.cut)
    names = filter(name -> haskey(bound, name), needed)
    fitted = NamedTuple{names}(bound)
    have = (:unconstrained, population.innovations..., names...)
    ReactiveKernels.extract(population.cut; have, want=population.scaled), fitted
end

# Standard normals need only the dimensions, key and position. Omit
# the empty parameter vector of the generated program.
function _rk_population_normal(draw)
    signature = ReactiveKernelsPPL.entry_signature(draw.query)
    kernel = ReactiveKernelsPPL.entry_kernel(draw.query)
    dims = isempty(draw.extent) ? (:rows,) : (:rows, :width)
    have = (map(n -> signature.data[n], dims)..., signature.keys[draw.site], signature.position)
    ReactiveKernels.extract(kernel; have, want=signature.outputs[draw.site])
end

function BRM.rk_new_population_query(binder::BRM.RKDesignBinder, design)
    population = _rk_export_population(binder)
    data = BRM._brm_collection_replay_data(BRM.brm_source(binder.rk), design)
    shapes, sets = _rk_population_shapes(binder, population, data)
    sites, counts = _rk_population_signature(binder, population, shapes)
    queries = _rk_population_queries(binder, population, shapes, sets)
    transform, fitted = _rk_population_transform(binder, population)
    body = Any[]
    bindings = Pair{Symbol,Any}[:transform => transform]
    widths = Pair{Symbol,Int64}[]
    noise = map(enumerate(queries.normals)) do (i, draw)
        site = draw.site
        generator = Symbol(:normal_, i)
        push!(bindings, generator => _rk_population_normal(draw))
        count = Expr(:., :(data.counts), QuoteNode(sites[site].count))
        dimensions = Any[count]
        if !isempty(draw.extent)
            block = sites[site].block
            push!(widths, block => only(draw.extent))
            push!(dimensions, Expr(:., :(data.widths), QuoteNode(block)))
        end
        key = Expr(:., :streams, QuoteNode(site))
        z = Symbol(:z_, i)
        push!(body, :($z = $generator($(dimensions...), $key, position)))
        z
    end
    _rk_population_results!(body, population, sites, noise, fitted)
    signature = :(new_groups(unconstrained, data, streams, position))
    spec = ReactiveKernels.KernelSpec(Expr(:(=), signature, Expr(:block, body...));
        mod=_RKDataScope, bindings=(; bindings...))
    inputs = (; counts, widths=(; widths...))
    _RKPopulationQuery(spec, isempty(fitted) ? inputs : (; inputs..., fitted), sites)
end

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

    mod = _rk_new_module()
    Core.eval(mod, Expr(:const, Expr(:(=), :ReactiveKernels, ReactiveKernels)))
    Core.eval(mod, Expr(:const, Expr(:(=), :BayesianRegressionModels, BRM)))
    Core.eval(mod, :(using .ReactiveKernels))

    stmts = Any[]
    for k in fp.brm_outputs
        push!(stmts, Expr(:(=), k, fp.recipes[k].expr))
    end

    if !isempty(fp.rkppl_export_indices)
        rkppl_dk = ReactiveKernelsPPL.entry_kernel(rk.model, plan;
            want=:data, record=rkppl_rec_sym)
        Core.eval(mod, Expr(:const, Expr(:(=), dk_sym, QuoteNode(rkppl_dk))))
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
    spec_expr = Expr(:macrocall, Symbol("@kernel"), LineNumberNode(0),
        Expr(:(=),
            Expr(:call, fn_sym, fp.decl_names...),
            Expr(:block, stmts...)))
    spec = Base.invokelatest(Core.eval, mod, spec_expr)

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

# SBBRMI's generated family for `family_by(code, D1, …, DK)` (src/family_by.jl):
# a response's (src/sbimpl.jl `_sb_lik_family!`) and a scalar parameter's
# (`_sb_emit_family_by_scalar!`). Each row is scored and drawn by the one law
# its code selects, so a law never reads a row it does not own. Shaped like
# the generated mixture family (`_sb_mixture_family`): one fingerprinted
# `brm_family_by_<hash>` ValueFamily per shape of its laws, with scalar and
# whole-vector overloads, a sized RNG, and CDF companions so that `weighted`,
# `censored`, `truncated` and `interval_censored` compose over a response and
# `restricted` re-draws a parameter inside its declared bounds.
#
# A law of a parameter may be truncated (`truncation = (lower, upper)` flags,
# its bounds the law's last arguments): its density then subtracts its mass
# inside the bounds, and its draw is redrawn until it falls inside them. Its
# CDFs stay the base law's. Bounds every law shares as numbers are the
# family's support (`support=`); bounds the code chooses are the parameter's
# declaration (`restricted`).

# The entries whose code is `k`, for a declared vector's slice statements
# (`_sb_emit_family_by_vector!`): transformed data, read from the code.
StanBlocks.@deffun begin
    "The number of entries of `code` equal to `k`."
    brm_family_by_count(code::int[n], k::int)::int = begin
        m = 0
        for i in 1:n
            if code[i] == k
                m += 1
            end
        end
        m
    end
    "The entries of `code` equal to `k`, in order."
    brm_family_by_rows(code::int[n], k::int) = begin
        m = brm_family_by_count(code, k)
        rows::int[m]
        j = 0
        for i in 1:n
            if code[i] == k
                j += 1
                rows[j] = i
            end
        end
        rows
    end
    "All `n` entries when one code `code` is `k`, else none."
    brm_family_by_all_rows(code::int, k::int, n::int) = begin
        m = code == k ? n : 0
        rows::int[m]
        for i in 1:m
            rows[i] = i
        end
        rows
    end
end

# A cell's `family_by` observation (`_sb_cell_family_by`): the code and each
# law argument at the values the cell observes, one value or a vector of them.
# A value given once is repeated for every observed value.
StanBlocks.@deffun begin
    brm_family_by_at(y::real, x::real)::real = x
    brm_family_by_at(y::vector[n], x::real)::vector[n] = rep_vector(x, n)
    brm_family_by_at(y::vector[n], x::vector[n])::vector[n] = x
    brm_family_by_at(y::int, x::real)::real = x
    brm_family_by_at(y::int[n], x::real)::vector[n] = rep_vector(x, n)
    brm_family_by_at(y::int[n], x::vector[n])::vector[n] = x
    brm_family_by_int_at(y::real, x::int)::int = x
    brm_family_by_int_at(y::vector[n], x::int)::int[n] = rep_array(x, n)
    brm_family_by_int_at(y::vector[n], x::int[n])::int[n] = x
    brm_family_by_int_at(y::int, x::int)::int = x
    brm_family_by_int_at(y::int[n], x::int)::int[n] = rep_array(x, n)
    brm_family_by_int_at(y::int[n], x::int[n])::int[n] = x
end

const _SB_FAMILY_BY_CACHE = Dict{Tuple{String,Tuple},StanBlocks.ValueFamily}()

# The bound of a scalar parameter whose law its code selects: `a` where the
# code is `k`, else `b`, nested once per law.
StanBlocks.@deffun begin
    brm_family_by_pick(code::int, k::int, a::real, b::real)::real = code == k ? a : b
end

_sb_family_by_truncation(component) = get(component, :truncation, (false, false))

# `support`: the bounds every law shares as numbers, declared by the family
# (StanBlocks' `support=`); empty when the declaration states them instead.
function _sb_family_by_family(components::Tuple, discrete::Bool; support::NamedTuple=(;))
    K = length(components)
    selectors = Tuple(component.family for component in components)
    shape = Tuple((nameof(component.family), Symbol(parentmodule(component.family)),
                   component.n_args, component.int_positions,
                   _sb_family_by_truncation(component)) for component in components)
    key = repr((:family_by_rows, shape, discrete, support))
    cache_key = (key, selectors)
    lock(_SB_GEN_LOCK) do
        get!(_SB_FAMILY_BY_CACHE, cache_key) do
        stem = Symbol(:brm_family_by_, _sb_stable_fingerprint(key))
        suffix = discrete ? :lpmf : :lpdf
        density = Symbol(stem, :_, suffix)
        pointwise = Symbol(density, :s)
        rng = Symbol(stem, :_rng)
        y_scalar = discrete ? :int : :real
        y_vector = discrete ? :int : :vector
        argname(k, j) = Symbol(:c, k, :_, j)
        truncation(k) = _sb_family_by_truncation(components[k])
        n_bounds(k) = count(truncation(k))
        arg_indices(k) = 1:(components[k].n_args + n_bounds(k))
        scalar_kind(k, j) = j in components[k].int_positions ? :int : :real
        vector_kind(k, j) = j in components[k].int_positions ? :int : :vector
        scalar_formals = Any[Expr(:(::), :y, y_scalar), :(code::int)]
        vector_formals = Any[Expr(:(::), :y, Expr(:ref, y_vector, :n)),
                             :(code::$(Expr(:ref, :int, :n)))]
        for k in 1:K, j in arg_indices(k)
            push!(scalar_formals, Expr(:(::), argname(k, j), scalar_kind(k, j)))
            push!(vector_formals, Expr(:(::), argname(k, j),
                                      Expr(:ref, vector_kind(k, j), :n)))
        end
        # The value of `term(k)` for the row's own law, `code == k`, as one
        # conditional expression (Stan evaluates only the selected branch);
        # binding has refused a code outside 1:K, so the last law takes the rest.
        function select(term)
            value = term(K)
            for k in K-1:-1:1
                value = Expr(:if, Expr(:call, :(==), :code, k), term(k), value)
            end
            value
        end
        law_args(k) = (argname(k, j) for j in 1:components[k].n_args)
        bound_args(k) = (argname(k, components[k].n_args + j) for j in 1:n_bounds(k))
        term(selector, value) = k -> Expr(:call, selector, selectors[k], value, law_args(k)...)
        function density_term(k)
            plain = term(:density, :y)(k)
            lower, upper = truncation(k)
            lower || upper || return plain
            bounds = collect(bound_args(k))
            mass = lower && upper ?
                Expr(:call, :log_diff_exp, term(:logcdf, bounds[2])(k), term(:logcdf, bounds[1])(k)) :
                lower ? term(:logccdf, bounds[1])(k) : term(:logcdf, bounds[1])(k)
            Expr(:call, :-, plain, mass)
        end
        lcdf_term = term(:logcdf, :y)
        lccdf_term = term(:logccdf, :y)
        rng_term(k) = Expr(:call, :predictive, selectors[k], law_args(k)...)
        # A truncated law draws its base law again until the draw is inside
        # its bounds, so every draw is the selected law's, truncation included.
        function rng_statements()
            statements = Any[:(draw = $(select(rng_term)))]
            for k in 1:K
                lower, upper = truncation(k)
                lower || upper || continue
                bounds = collect(bound_args(k))
                outside = lower && upper ? :((draw < $(bounds[1])) || (draw > $(bounds[2]))) :
                    lower ? :(draw < $(bounds[1])) : :(draw > $(bounds[1]))
                attempts = Symbol(:attempts_, k)
                push!(statements, quote
                    if code == $k
                        $attempts = 1
                        while ($outside) && ($attempts < 10000)
                            draw = $(rng_term(k))
                            $attempts += 1
                        end
                        if $outside
                            reject("family_by: law ", $k, " drew no value inside its bounds in 10000 tries")
                        end
                    end
                end)
            end
            push!(statements, :draw)
            statements
        end
        row_actuals = Any[Expr(:ref, :code, :i)]
        append!(row_actuals, (Expr(:ref, argname(k, j), :i)
                              for k in 1:K for j in arg_indices(k)))
        row_call = Expr(:call, density, Expr(:ref, :y, :i), row_actuals...)
        nobroadcast(x) = filter(a -> !(a isa LineNumberNode), x.args)
        vector_body = quote
            rv = 0.
            for i in 1:n
                rv = rv + ($(row_call)::real)
            end
            rv
        end
        pointwise_body = quote
            rv::vector[n]
            for i in 1:n
                rv[i] = $row_call
            end
            rv
        end
        vector_rng_body = quote
            rv::$(Expr(:ref, y_vector, :n))
            for i in 1:n
                rv[i] = $(Expr(:call, rng, row_actuals...))
            end
            rv
        end
        scalar_sig = Expr(:(::), Expr(:call, density, scalar_formals...), :real)
        vector_sig = Expr(:(::), Expr(:call, density, vector_formals...), :real)
        splat = Expr(:..., :args)
        pointwise_sig = Expr(:(::), Expr(:call, pointwise, vector_formals...),
                             Expr(:ref, :vector, :n))
        scalar_rng_sig = Expr(:(::), Expr(:call, rng, scalar_formals[2:end]...), y_scalar)
        vector_rng_sig = Expr(:(::), Expr(:call, rng, Expr(:ref, y_vector, :n),
                                          vector_formals[2:end]...),
                              Expr(:ref, y_vector, :n))
        density_defs = [
            :($scalar_sig = begin
                $(select(density_term))
            end),
            :($vector_sig = begin
                $(nobroadcast(vector_body)...)
            end),
        ]
        pointwise_defs = [
            :($(Expr(:call, pointwise, splat)) = begin
                $(Expr(:call, density, splat))
            end),
            :($pointwise_sig = begin
                $(nobroadcast(pointwise_body)...)
            end),
        ]
        rng_defs = [
            Expr(:(=), scalar_rng_sig, Expr(:block, (statement
                for statement in rng_statements()
                for statement in (Meta.isexpr(statement, :block) ?
                    nobroadcast(statement) : (statement,)))...)),
            :($vector_rng_sig = begin
                $(nobroadcast(vector_rng_body)...)
            end),
        ]
        cdf_def(label, term) = :($(Expr(:(::), Expr(:call, label, scalar_formals...),
                                        :real)) = begin
            $(select(term))
        end)
        StanBlocks.ValueFamily(stem, suffix, density_defs, pointwise_defs, rng_defs,
            @__MODULE__; lcdf=[cdf_def(Symbol(stem, :_lcdf), lcdf_term)],
            lccdf=[cdf_def(Symbol(stem, :_lccdf), lccdf_term)],
            (isempty(support) ? () : (; support))...)
        end
    end
end

# `call` under declaration bounds with its plain kernel: StanBlocks'
# `restricted`, as `_sb_restricted_prior!` spells it for a native family.
_sb_family_by_restricted(call, bounds::NamedTuple) =
    Expr(:call, StanBlocks.restricted,
         Expr(:parameters, (Expr(:kw, k, v) for (k, v) in pairs(bounds))...),
         call.args...)

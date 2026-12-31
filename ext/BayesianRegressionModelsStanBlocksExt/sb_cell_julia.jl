# Moved from src/sb_cell_julia.jl: the definitions that use StanBlocks.

# Julia broadcasts the vector along the first matrix axis. Singleton axes
# can expand on either input, including when the other axis is empty.
StanBlocks.@deffun begin
    brm_scale_matrix_rows(X::matrix[n,k], b::vector[m])::matrix[(n == 1 ? m : n),k] = begin
        if n == 1
            return b * X[1, :]
        elseif m == 1
            return X * b[1]
        end
        return diag_pre_multiply(b, X)
    end
end

# StatsFuns' location-scale normal CDF and quantile, `normcdf(mu, sigma, x)` and
# `norminvcdf(mu, sigma, p)`, computed as StatsFuns computes them: through the
# standard normal's, and with a scale of zero as the point mass at `mu`
# (`normcdf(mu, 0, mu)` is 1). A dotted call runs them entry by entry.
StanBlocks.@deffun begin
    brm_normcdf(mu::real, sigma::real, x::real)::real = begin
        if sigma == 0 && x == mu
            return 1.0
        end
        return Phi((x - mu) / sigma)
    end
    brm_norminvcdf(mu::real, sigma::real, p::real)::real = begin
        z::real = inv_Phi(p)
        if sigma == 0 && is_inf(z) == 1
            return mu + z
        end
        return mu + sigma * z
    end
end

StanBlocks.@deffun begin
    brm_cell_vector_arg(x::real, k::int)::vector[k] = rep_vector(x, k)
    brm_cell_vector_arg(x::vector[n], k::int)::vector[k] = begin
        if n == 1
            return rep_vector(x[1], k)
        end
        @stan_assert n == k "law argument does not broadcast to the declared cell vector"
        return x
    end
end

StanBlocks.@deffun begin
    brm_mvnormal_rng(vector[n], location::vector[n], covariance::matrix[n, n])::vector[n] = begin
        result::vector[n]
        if n > 0
            result = multi_normal_rng(location, covariance)
        end
        return result
    end
    brm_mvnormal_lpdfs(value::vector[n], location::vector[n], covariance::matrix[n, n])::real = begin
        result::real = 0.0
        if n > 0
            result = multi_normal_lpdf(value, location, covariance)
        end
        return result
    end
    @lhs @lpxf brm_mvnormal_lpdf(value::vector[n], location::vector[n], covariance::matrix[n, n])::real =
        brm_mvnormal_lpdfs(value, location, covariance)
end

# Stan would take true/false rows of an observation, `y[rows[i]]`, as positions.
# Any other index of the response is read as Julia reads it.
_sb_observed_rows(@nospecialize(lhs), _scope) = lhs
function _sb_observed_rows(lhs::Expr, scope)
    Meta.isexpr(lhs, :ref) || return lhs
    all(index -> isnothing(_sb_flags(index, scope)), lhs.args[2:end]) && return Expr(:ref, first(lhs.args),
        (_sb_cell_value(index, scope) for index in lhs.args[2:end])...)
    name = first(lhs.args)
    throw(ArgumentError("SBBRMI: the rows of `$name` that a cell observes are true/false values, and " *
        "the Stan code BRM writes needs their positions. Give the data as positions: " *
        "`findall.(rows)` instead of a list `rows` of true/false vectors"))
end
function _sb_cell_statement(x::Expr, scope)
    Meta.isexpr(x, :local, 1) &&
        return Expr(:local, _sb_cell_statement(only(x.args), scope))
    # A cell's `@scan` block and its step loop hold statements of their own.
    _is_brm_scan(x) &&
        return Expr(:macrocall, x.args[1:end-1]..., _sb_cell_block(x.args[end], scope))
    Meta.isexpr(x, :for) &&
        return Expr(:for, _sb_cell_value(x.args[1], scope), _sb_cell_block(x.args[2], scope))
    Meta.isexpr(x, :call, 3) && x.args[1] === :~ || return _sb_cell_value(x, scope)
    observed = _sb_observed_rows(x.args[2], scope)
    law = x.args[3]
    if Meta.isexpr(law, :call) && first(law.args) === :weighted
        law = _brm_cell_typed_weight(head -> _sb_cell_family_binding(scope, head),
            law, "sbimpl"; normal=c -> c === Normal || c === StanBlocks.normal)
    end
    Expr(:call, :~, observed,
        _sb_cell_logit_law(_sb_cell_family(law, scope; lhs=x.args[2])))
end

# One submodel per pattern of which of `mu`, `sigma`, `phi` vary along the
# series, with a time column (`timed`) or one step apart.
# Anonymous submodels are values, so construct them without top-level eval.
# Keep the same scope and empty docstring metadata as an anonymous `@slic`.
const _sb_ar1_normal_models = Dict{Tuple{NTuple{3,Bool},Bool},StanBlocks.SlicModel}()

for along in Iterators.product((false, true), (false, true), (false, true)), timed in (false, true)
    _sb_ar1_normal_models[(along, timed)] =
        _sb_slic(_sb_ar1_normal_body(along, timed),
            Dict{Symbol,Any}(:docstring => ""), @__MODULE__)
end

# A cell's statements with each `y ~ AR1Normal(...)` calling the AR(1)
# submodel: on the observed series (`obs = y`), or drawing it when the
# response is omitted and `y` is no cell parameter.
function _sb_cell_ar1_normal_calls(statements, params)
    any(_is_brm_ar1_normal, statements) || return statements
    used = _brm_cell_value_refs!(Set{Symbol}(params), Expr(:block, statements...))
    map(statements) do statement
        _is_brm_ar1_normal(statement) || return statement
        spec = _brm_kernel_ar1_normal(statement, params, statements)
        observed = spec.response in params
        observed || spec.length != :(length($(spec.response))) || error(
            "sbimpl: `$(spec.response) ~ AR1Normal(...)` with `$(spec.response)` omitted " *
            "draws a series whose length nothing in the cell gives; pass " *
            "`time = t[p]`, or an argument read along the series")
        mu, sigma, phi = spec.arguments
        keywords = Any[Expr(:kw, :mu, mu), Expr(:kw, :sigma, sigma),
            Expr(:kw, :phi, phi), Expr(:kw, :n, spec.length)]
        spec.time === nothing || push!(keywords, Expr(:kw, :time, spec.time))
        node = spec.response
        if observed
            pushfirst!(keywords, Expr(:kw, :obs, spec.response))
            node = Symbol(spec.response, :_ar1)
            while node in used
                node = Symbol(node, :_)
            end
            push!(used, node)
        end
        submodel = _sb_ar1_normal_models[(spec.along, spec.time !== nothing)]
        Expr(:call, :~, node, Expr(:call, submodel, Expr(:parameters, keywords...)))
    end
end

# Whether an emitted statement is a cell's AR(1) submodel call.
# The plan reads a copy of the emitted body, so the submodel is matched by
# its model, not by identity.
_sb_plan_ar1_normal_call(x) = Meta.isexpr(x, :call, 3) && x.args[1] === :~ &&
    Meta.isexpr(x.args[3], :call) && (head = first(x.args[3].args);
        head isa StanBlocks.SlicModel && any(submodel -> isequal(head.model, submodel.model),
            values(_sb_ar1_normal_models)))

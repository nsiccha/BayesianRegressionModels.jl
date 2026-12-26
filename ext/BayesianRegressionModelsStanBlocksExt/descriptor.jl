# Moved from src/descriptor.jl: the definitions that use StanBlocks.

# Resolve the requested highlights against StanBlocks' definition inventory.
# Returns the resolved highlights and the normalized requests (resolved ones
# pinned to their emitted signature), which replay operations re-resolve.
# Only an OPTIONAL request may name a function the program does not define;
# every other lookup goes through `stan_definition`, which raises on an absent
# or ambiguous name.
function _brm_highlights(stan, specs)
    entries = specs isa Union{Symbol,AbstractString,Pair,BRMHighlight,BRMHighlightSpec} ?
              (specs,) : specs
    selected = BRMHighlight[]
    requested = BRMHighlightSpec[]
    seen = Set{Symbol}()
    for entry in entries
        spec = _brm_highlight_spec(entry)
        spec.name in seen && error(
            "brm_descriptor: definition `$(spec.name)` is selected more than once in " *
            "`highlights`; each highlight must be unique.")
        push!(seen, spec.name)
        if spec.optional && !any(def -> def.name === spec.name, stan.definitions)
            push!(requested, spec)
            continue
        end
        definition = StanBlocks.stan_definition(stan, spec.name; spec.signature)
        closure = StanBlocks.stan_definition_closure(stan, definition)
        push!(selected, BRMHighlight(spec.name, spec.caption, definition, closure))
        push!(requested, BRMHighlightSpec(spec.name, spec.caption,
                                          definition.signature, spec.optional))
    end
    Tuple(selected), Tuple(requested)
end

# Consumer submodels. A call-site head is a consumer submodel when it resolves
# to a SLIC submodel value defined outside BRM: BRM's own building blocks and
# the templates they configure keep this module as their namespace (the same
# test `brm_description` applies to included submodels). BRM defines no named
# submodel functions, so every `SubmodelFn` is a consumer's.
_brm_consumer_submodel(f::StanBlocks.SlicModel) = f.mod !== @__MODULE__

_brm_consumer_submodel(::StanBlocks.SubmodelFn) = true

# The plan retains a COPY of a submodel value spliced into the emitted body, so
# its module binding is found by content, not identity.
_brm_same_submodel(a::StanBlocks.SlicModel, b::StanBlocks.SlicModel) =
    a.mod === b.mod && isequal(a.model, b.model) && isequal(a.data, b.data) &&
    isequal(a.observations, b.observations) && isequal(a.derived, b.derived)

function _brm_bound_submodel_name(value::StanBlocks.SlicModel)
    scope = value.mod
    for name in names(scope; all=true)
        isdefined(scope, name) || continue
        bound = getfield(scope, name)
        bound isa StanBlocks.SlicModel && _brm_same_submodel(bound, value) && return name
    end
    nothing
end

# The body as Julia prints it, one top-level statement per line, without
# location nodes. Rendered from a copy: the retained snapshot stays untouched.
function _brm_submodel_source(model::StanBlocks.SlicModel)
    body = Base.remove_linenums!(_sb_plan_copy(model.model))
    statements = Meta.isexpr(body, :block) ? body.args : Any[body]
    join((sprint(print, statement) for statement in statements), "\n")
end

# A submodel's own `~` sites, collected exactly as the plan collects the model
# body. Its keyword inputs and bound data are its data scope, so an observation
# slot reads as an observation.
function _brm_submodel_declarations(model::StanBlocks.SlicModel, inputs)
    scope = Dict{Symbol,Symbol}(k => k for k in
        Iterators.flatten((keys(inputs), keys(model.data))))
    declarations = GenerativeDeclaration[]
    _sb_plan_collect!(declarations, model.model, scope, (), Set{Symbol}(),
                      Set{Symbol}(), Set())
    Tuple(declarations)
end

_brm_output_leaves!(found, x::StanBlocks.StanExpr, candidates) =
    _brm_output_leaves!(found, StanBlocks.expr(x), candidates)

_brm_output_leaves!(found, x::StanBlocks.CanonicalExpr, candidates) =
    foreach(a -> _brm_output_leaves!(found, a, candidates), x.args)

"""
    brm_descriptor(sb::SBBRMI; name=nothing, operations=Dict(), titles=Dict(), highlights=())
    brm_descriptor(plan::GenerativePlan; …)
    brm_descriptor(builder::Function, df; mod=@__MODULE__, cv_groups=Set(), held_out=(), …)

Derive the one authoritative executable semantic descriptor for a `@brm`
declaration. See [`BRMDescriptor`](@ref) for the fields.

The `builder` form is the one to prefer — it keeps the `@brm` builder, so the
descriptor can also offer `:replay` (rebuild the declaration for genuinely new
groups):

```julia
builder = @brm begin
    sigma ~ Exponential(1)
    mu ~ 1 + x + (1 | subject)
    y ~ Normal(mu, sigma)
end
d = brm_descriptor(builder, df; mod=@__MODULE__, name=:my_model)
```

# The derived operations

Each is offered exactly when the declaration supports it. Nothing is listed by
hand, so an operation that appears can be executed.

| operation | origin | offered when |
| --- | --- | --- |
| `:transpile` | `:stan` | always |
| `:instantiate` | `:stan` | always |
| `:fit` | `:stan` | the traced model has ≥1 parameter, ≥1 likelihood term and, from StanBlocks 0.2.110, no hold-out (`held_out=`, a forecast's omitted response, a `maybecv` mark) |
| `:predict` | `:stan` | the Stan program emits ≥1 posterior-predictive draw **and** ≥1 BRM observation resolves to it |
| `:pointwise_loglik` | `:stan` | the Stan program emits ≥1 pointwise log-likelihood |
| `:replay` | `:brm` | the descriptor was built from a `@brm` builder (rebuild on a new dataframe, e.g. new subjects) |
| `:reprocess` | `:brm` | the declaration has no random-effect block, or every random-effect block has frozen same-group preprocessing (plain/`|ID|`/stratified `gr(g, by=b)`/grouped-HSGP group indices or typed `mm(...)`) |

`:replay` / `:reprocess` take the new dataframe positionally and return a NEW
`BRMDescriptor`; their `inputs` are the dataframe columns in `d.columns`, not
Stan data keys. `:reprocess` forwards both `freeze_constants=` and the checked
new-population `resample_groups=` CV/GQ re-emission described by
[`reprocess`](@ref). Both forward `held_out=`: the default keeps the
descriptor's hold-outs, and a value replaces them (`held_out=()` holds nothing
out), as for [`reprocess`](@ref) and [`generative_plan`](@ref).

The builder form's `held_out` keyword names one response or a collection of
responses — a strict subset; holding out every observation is refused. A
partial selection removes only those likelihoods, and the parameters a held-out
likelihood reads stay parameters: the program predicts or scores the held-out
responses given a fit. From StanBlocks 0.2.110 it offers `:predict` and
`:pointwise_loglik` but no `:fit`, although other observations stay; fit the
model without `held_out`. To not condition on a response, omit its column
instead. For prior draws there is no separate operation: keep the
model identical, omit the response column from the data, and sample the
`:instantiate` problem (fixed_param) — the program lowers to generated
quantities automatically.

# Extension points

These three keywords let a consumer extend presentation and operations rather
than fork the descriptor:

- `operations` — a `name => …` mapping applied AFTER derivation:
  * a callable `(d; kwargs...) -> result` adds a new operation (or replaces an
    existing one's `run`), recorded with `origin = :override`;
  * a full `BRMOperation` replaces the entry outright;
  * `nothing` **suppresses** a derived operation (hide a button the surface
    should not show).
- `titles` — a `name => String` mapping relabelling any operation.
- `highlights` — an ordered collection of included Stan definition names,
  `name => caption` pairs, or [`brm_highlight`](@ref) specs. Names resolve
  through StanBlocks' authoritative definition inventory and fail closed when
  absent, except an entry built with `brm_highlight(...; optional=true)`, which
  is skipped when the program defines no function of that name. Order and
  captions are presentation metadata only and do not change `d.id` or the
  executable model.

Overriding a name the model does not offer is allowed (that is how you *add*
one); suppressing a name that was never derived is a loud error, because it
means the caller is holding a stale operation list — exactly the parallel
registry this type exists to remove.

# Failing closed

Five cases raise rather than degrade, because each is unrecoverable in a
consumer that keys on names:

1. **A declaration target that is also a Stan data input.** Every consumer
   keys on the name (form field, result target, BridgeStan lookup), so this
   cannot be auto-resolved. Rename the binding.
2. **Two declarations resolving to the same Stan output.** Ambiguous
   provenance; the descriptor refuses to pick one.
3. **`brm_operation(d, name)` for an operation the model does not offer** —
   errors and names the operations it *does* offer, so the discovery never
   moves into the consumer.
4. **Suppressing an operation that was not derived** (see above).
5. **Selecting an absent required or a duplicate Stan definition highlight.**
   BRM accepts only names that StanBlocks reports in the executable definition
   inventory. Only an entry marked `optional=true` through
   [`brm_highlight`](@ref) may be absent; it is then skipped.

One case deliberately does **not** raise, because it is a legitimate model:
an observation whose predictive draw the Stan program does not emit is
recorded in `d.unpredictable` and simply excluded from `:predict`'s outputs.
If that leaves no draws at all, `:predict` is not offered. The consumer never
sees a predict button that would fail — which is the point.
"""
function brm_descriptor(plan_or_sb::Union{GenerativePlan,SBBRMI};
                        name::Union{Nothing,Symbol}=nothing,
                        operations=Dict{Symbol,Any}(),
                        titles=Dict{Symbol,String}(),
                        highlights=())
    plan = _brm_plan_of(plan_or_sb)
    stan = isnothing(name) ? Base.invokelatest(StanBlocks.stan_descriptor, plan.model) :
                             Base.invokelatest(StanBlocks.stan_descriptor, plan.model; name)
    _brm_descriptor(plan, stan, operations, titles, highlights)
end

# A supplied BRMOperation can keep origin=:stan while replacing its callable.
# Batch draws only when we know the runner accepts one seed per column.
_brm_stan_predict(d; kwargs...) = StanBlocks.stan_execute(d.stan, :predict; kwargs...)

function _brm_predictive_matrices(predict::typeof(_brm_stan_predict), d, draws,
                                  problem, seed, outputs)
    seeds = seed:Base.checked_add(seed, size(draws, 1) - 1)
    values = predict(d; problem, draws=permutedims(draws), seed=seeds)
    [permutedims(getproperty(values, output.name)) for output in outputs]
end

function _brm_derive_operations(plan, stan, outputs, columns)
    ops = BRMOperation[]
    predictive = Symbol[o.name for o in outputs if o.role === :posterior_predictive]
    for so in stan.operations
        # `:predict` is only real if a BRM observation actually resolves to a
        # draw the program emits. `unpredictable` observations are already
        # excluded from `predictive`.
        so.name === :predict && isempty(predictive) && continue
        run = if so.name === :predict
            _brm_stan_predict
        else
            (d; kwargs...) -> StanBlocks.stan_execute(d.stan, so.name; kwargs...)
        end
        push!(ops, BRMOperation(so.name, so.title, Tuple(so.inputs),
                                Tuple(so.outputs), :stan, run))
    end

    if !isnothing(plan.builder)
        push!(ops, BRMOperation(
            :replay, "Rebuild the declaration on a new dataframe", columns, (), :brm,
            (d, new_df; highlights=d.highlight_specs,
             held_out=d.plan.held_out, kwargs...) -> brm_descriptor(
                generative_plan(d.plan, new_df; held_out); highlights, kwargs...)))
    end
    if _brm_reprocess_supported(plan, outputs)
        push!(ops, BRMOperation(
            :reprocess, "Re-run preprocessing on a new dataframe", columns, (), :brm,
            (d, new_df; freeze_constants::Bool=true, highlights=d.highlight_specs,
             resample_groups=(), condition_groups=(;), held_out=d.plan.held_out, kwargs...) ->
                brm_descriptor(
                    reprocess(d.plan, new_df; freeze_constants, resample_groups, condition_groups, held_out);
                    highlights, kwargs...)))
    end
    ops
end

# What one value of a ragged response's `_likelihood` twin covers, as
# `(per, entries)`: `entries` values for each `:reading`, `:vector` or `:member`.
# StanBlocks sizes the twin by the table of the data it has a value for, the
# readings (field 1), the vectors (2) or the outer groups of vectors (3), times
# the number of entries the model observes of each.
function _brm_loglik_layout(o::StanBlocks.ModelOutput)
    size = only(o.size)
    entries = 1
    if size isa StanBlocks.CanonicalExpr && StanBlocks.head(size) === (*)
        entries, size = _brm_stan_literal(size.args[1]), StanBlocks.expr(size.args[2])
    end
    if entries isa Int && size isa StanBlocks.CanonicalExpr &&
       StanBlocks.head(size) === StanBlocks.builtin.num_elements
        table = StanBlocks.expr(only(size.args))
        field = table isa StanBlocks.CanonicalExpr && StanBlocks.head(table) === getfield ?
            _brm_stan_literal(table.args[2]) : nothing
        field in (1, 2, 3) && return (:reading, :vector, :member)[field], entries
    end
    error("brm_descriptor: cannot tell which values of log-likelihood output `$(o.name)` " *
          "belong to which member of its collection; StanBlocks declares its size as `$(only(o.size))`.")
end
_brm_stan_literal(x) = (value = StanBlocks.expr(x); value isa Integer ? Int(value) : nothing)

# The names a submodel body binds at its top level, in body order: its `~`
# declarations, `=` assignments and bare `x::T` declarations, each LHS read
# through the planner's own rule (`_sb_plan_param_names`), so a typed
# `x::ordered[3] ~ …` binds `x` exactly as `x ~ …` does. `nothing` for a named
# submodel function, whose body is selected by dispatch at trace time.
function _brm_submodel_bound_names(s::BRMSubmodel)
    s.model isa StanBlocks.SlicModel || return nothing
    body = s.model.model
    statements = Meta.isexpr(body, :block) ? body.args : Any[body]
    names = Symbol[]
    for st in statements
        if Meta.isexpr(st, :(=), 2)
            append!(names, _sb_plan_param_names(st.args[1]))
        elseif Meta.isexpr(st, :call, 3) && st.args[1] === :~
            append!(names, _sb_plan_param_names(st.args[2]))
        elseif Meta.isexpr(st, :(::), 2)
            append!(names, _sb_plan_param_names(st))
        end
    end
    unique!(names)
end

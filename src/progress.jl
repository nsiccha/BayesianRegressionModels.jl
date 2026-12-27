# Progress reporting through Treebars. A `progress` argument is `nothing` (no
# reporting), a Treebars node (the call builds its own node under it) or a
# Treebars backend symbol such as `:state` (the call starts a new root). These
# functions run their function without reporting for `nothing`, and with
# Treebars' own wrappers otherwise.

# `f(node)` under a new node `description` below `progress`.
_brm_with_progress(f, ::Nothing; description) = f(nothing)
_brm_with_progress(f, progress::Union{ProgressNode,Symbol}; description) =
    Treebars.with_progress(f, progress; description)
_brm_with_progress(f, progress; description) = throw(ArgumentError(
    "progress: expected nothing, a Treebars node, or a Treebars backend symbol " *
    "such as :state; got $(repr(progress))"))

# `f(node)` under a new node `description` below `progress` that counts `n`
# steps; `_brm_update_progress!(node, k)` reports the first `k` of them done.
_brm_with_counter(f, ::Nothing, n; description) = f(nothing)
_brm_with_counter(f, parent::ProgressNode, n::Integer; description) =
    Treebars.with_progress(f, parent, n; description)

# The node a model's preparations on first use report under
# (`_brm_nlme_cell_state`): such a use happens deep inside an estimator, which
# cannot pass a node along, so a fit sets the phase it runs the estimator in for
# its task. A task the estimator spawns, or a direct estimator call, reports
# nothing.
_brm_cell_progress() = get(task_local_storage(), :brm_cell_progress, nothing)
_brm_with_cell_progress(f, node) =
    node === nothing ? f() : task_local_storage(f, :brm_cell_progress, node)

# `f(phases)` with one pending phase per label of `labels`, a NamedTuple of
# descriptions; `phases` has the same keys.
_brm_with_phases(f, ::Nothing, labels::NamedTuple) = f(map(_ -> nothing, labels))
_brm_with_phases(f, node::ProgressNode, labels::NamedTuple) =
    Treebars.with_prepared_phases(f, node, labels)

# `f(phase)` while `phase` runs.
_brm_enter_phase(f, ::Nothing) = f(nothing)
_brm_enter_phase(f, phase::ProgressNode) = Treebars.with_prepared_progress(f, phase)

# The running message of `node`.
_brm_update_progress!(::Nothing, message) = nothing
_brm_update_progress!(node::ProgressNode, message) =
    (Treebars.update_progress!(node, message); nothing)

_brm_throw_if_interrupted(::Nothing) = nothing
_brm_throw_if_interrupted(node::ProgressNode) = Treebars.throw_if_interrupted(node)
_brm_interrupt_requested(::Nothing) = false
_brm_interrupt_requested(node::ProgressNode) = Treebars.interrupt_requested(node)

# A phase whose result already exists: it did no work and was not bypassed.
_brm_reuse_phase!(::Nothing) = nothing
_brm_reuse_phase!(phase::ProgressNode) = (Treebars.reuse_progress!(phase); nothing)

# One of BRM's own preparation steps. Nothing partial exists before it ends, so
# an interrupt requested on the phase or an ancestor stops the call here with
# Treebars' `ProgressInterrupted`.
_brm_run_phase(f, phase) = _brm_enter_phase(phase) do node
    _brm_throw_if_interrupted(node)
    f(node)
end

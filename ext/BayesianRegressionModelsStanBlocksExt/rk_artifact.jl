# Moved from src/rk_artifact.jl: the definitions that use StanBlocks.

"""
    sb_prepare_model(brmi::BRMI; mod, case_id, stan_path)

Compile the SBBRMI Stan model once per case (`SBBRMI` → `stan_code` →
`stan_instantiate` to `stan_path`). Returns
`(; problem, model, stan_names, stan_code, dim)`. Heavy (Stan compile —
the worker holds a compute token); fail-closed (empty codegen is a
loud error). One preparation serves every probe via `sb_probe_numbers`.
"""
function sb_prepare_model(brmi::BRMI; mod::Module,
        case_id::AbstractString, stan_path::AbstractString)
    isempty(case_id) && error("SB numbers: case_id must be non-empty")
    sb = SBBRMI(brmi; mod)
    code = StanBlocks.stan_code(sb.model)
    code isa AbstractString && !isempty(code) || error(
        "SB numbers: case `$(case_id)`: SBBRMI emitted no Stan code")
    problem = StanBlocks.stan_instantiate(sb.model; path=stan_path)
    model = problem.model
    stan_names = Vector{String}(BridgeStan.param_unc_names(model))
    dim = LogDensityProblems.dimension(problem)
    return (;
        problem, model, stan_names, stan_code=String(code), dim)
end

"""
    sb_probe_numbers(prepared, u_rk::AbstractVector{Float64}, sb_map, rk_names;
        case_id, oracle=nothing, fd_step=1e-6, fd_tol=1e-4)

Full-posterior SB reference numbers at one RK-order probe `u_rk` against
a `sb_prepare_model` preparation: value + AD gradient (direct
BridgeStan, `propto=false, jacobian=true`), mapped through `sb_map`
(see `resolve_sb_map`; `stan_u[i] == u_rk[perm[i]]`), cross-checked
against central differences of the same compiled model plus
`oracle(u_rk)` when given. `rk_names` are the RK u-order coordinate
names from the translated layout (the worker supplies them; never
guessed here). Returns `(; value, gradient, stan_value, stan_gradient,
perm, fd_maxdiff, oracle_value, oracle_diff)`. Fail-closed throughout
(dimension mismatch, map skew, non-finite values, and FD disagreement
beyond `fd_tol` are loud errors, never `nothing`).
"""
function sb_probe_numbers(prepared, u_rk::AbstractVector{Float64}, sb_map,
        rk_names::AbstractVector; case_id::AbstractString,
        oracle=nothing, fd_step::Float64=1e-6, fd_tol::Float64=1e-4)
    isempty(case_id) && error("SB numbers: case_id must be non-empty")
    model = prepared.model
    stan_names = prepared.stan_names
    dim = prepared.dim
    length(u_rk) == length(rk_names) == dim || error(
        "SB numbers: case `$(case_id)`: probe has $(length(u_rk)) " *
        "entries / $(length(rk_names)) RK names for a $dim-dimensional " *
        "Stan model")
    perm = resolve_sb_map(sb_map, rk_names, stan_names; case_id)
    u_stan = Vector{Float64}(apply_sb_map(u_rk, perm))
    value = BridgeStan.log_density(model, u_stan;
        propto=false, jacobian=true)
    isfinite(value) || error(
        "SB numbers: case `$(case_id)`: Stan value is not finite ($value)")
    g_stan = Vector{Float64}(undef, dim)
    BridgeStan.log_density_gradient!(model, u_stan, g_stan;
        propto=false, jacobian=true)
    all(isfinite, g_stan) || error(
        "SB numbers: case `$(case_id)`: Stan gradient is not finite")
    fd = _sb_central_diff(u -> BridgeStan.log_density(model, u;
        propto=false, jacobian=true), u_stan, fd_step)
    fd_maxdiff = maximum(abs.(fd .- g_stan))
    fd_maxdiff <= fd_tol || error(
        "SB numbers: case `$(case_id)`: Stan AD gradient disagrees with " *
        "central differences (max|Δ| = $fd_maxdiff > $fd_tol)")
    gradient = unmap_sb_grad(g_stan, perm)
    oracle_value, oracle_diff = _sb_oracle(oracle, u_rk, value, case_id)
    return (;
        value, gradient, stan_value=value, stan_gradient=g_stan,
        perm, fd_maxdiff, oracle_value, oracle_diff)
end

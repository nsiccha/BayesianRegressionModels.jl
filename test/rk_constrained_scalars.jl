# Shared constrained-draw flattener for JAX parity and inference checks
# (`research/jax/reproduce.jl`, `test/rk_jax_inference.jl`, `test/rk_jax_models.jl`).
# Names follow the emitted JAX module's scope path (`ReactiveKernelsPPL.constrain`
# nests by scope, joined with `.`), with linear column-major `[i]` indices on
# array leaves.

flat_names(nt::NamedTuple, prefix = "") = reduce(vcat,
    [v isa NamedTuple ? flat_names(v, prefix * string(k) * ".") : [(prefix * string(k), v)] for (k, v) in pairs(nt)];
    init = Tuple{String,Any}[])

# Scalar constrained quantities per draw from `draws[:, j, c]` (`d × draws × chains`):
# `names`, `values[name][draw, chain]`.
function constrained_scalars(layout, draws)
    d, N, C = size(draws)
    first_draw = flat_names(ReactiveKernelsPPL.constrain(layout, draws[:, 1, 1]))
    names = String[]
    for (name, v) in first_draw
        for i in eachindex(v)
            push!(names, length(v) == 1 && !(v isa AbstractArray) ? name : "$name[$i]")
        end
    end
    values = Dict(n => zeros(N, C) for n in names)
    for c in 1:C, j in 1:N
        k = 0
        for (_, v) in flat_names(ReactiveKernelsPPL.constrain(layout, draws[:, j, c]))
            for x in (v isa AbstractArray ? vec(v) : (v,))
                k += 1
                values[names[k]][j, c] = x
            end
        end
    end
    names, values
end

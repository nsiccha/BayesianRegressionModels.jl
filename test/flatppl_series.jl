# The same state and member lookups are used inside and outside plates.
using Test, BayesianRegressionModels, Distributions
using ReactiveKernels, ReactiveKernelsPPL, ReactiveKernelsFlatPPL
import JSON
const BRM = BayesianRegressionModels
include("keyed_members_fixture.jl")

@kernel function emission(x)
    return BRM._brm_hmm_at(x, 2, 3)
end
@kernel function member(x)
    return BRM.brm_subject_value(x, 3)
end
@kernel function bad_state(x)
    return BRM._brm_hmm_at(x, 3, 1)
end

function save_lookup(dir, name, kernel, x, expected)
    src = ReactiveKernels.flatppl_source(kernel, (; x); name=:lookup)
    @test isempty(src.constants)
    domain = x isa Real ? "reals" : "cartpow(reals, $(x isa Matrix ? collect(size(x)) : length(x)))"
    write(joinpath(dir, "$name.flatppl"), """
        flatppl_compat = "0.1"
        $(src.text)
        point = elementof(cartprod(x = $domain))
        inputs = point
        outputs = $(src((; x="point.x")))
        """)
    (; name, dims=collect(size(x)), expected)
end

function series_model()
    data = (; series=[[0.2, -0.5], [1.0, -0.1, 0.3]], init=[0.6, 0.4],
        transition=[0.8 0.2; 0.4 0.6], s=0.6, k=2)
    @brm data begin
        @plate for j in eachindex(series)
            series[j] ~ HiddenMarkov(init, transition, Normal.(mu, s))
        end
        mu[1:k] .~ Normal.(0.0, 1.0)
    end
end

function save_series(dir, name, model)
    rk = RKBRMI(model)
    plan = rk_bound_plan(rk)
    names = collect(string.(coordinate_names(rk.model.layout)))
    @test length(names) == 2
    for program in (:density, :generative)
        dest = joinpath(dir, string(name, "_", program))
        write_flatppl(rk.model, plan, dest; program)
        @test isfile(joinpath(dest, "main.flatppl"))
    end
    query = prepare_query(rk.model, plan, :sampler)
    score(u) = Base.invokelatest(query, u)
    rows = map(([0.0, 0.0], [0.43, -0.23], [-0.51, 0.25])) do u
        value = score(u)
        h = 1e-4
        gradient = map(eachindex(u)) do j
            at(delta) = score(u .+ delta .* (eachindex(u) .== j))
            (at(-2h) - 8at(-h) + 8at(h) - at(2h)) / (12h)
        end
        @test isfinite(value) && all(isfinite, gradient)
        (; u, value, gradient)
    end
    (; name, names, rows)
end

const CHECK_SERIES = raw"""
import json, sys
from pathlib import Path
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import numpy as np
from flatppl import Context

root = Path(sys.argv[1])
ref = json.loads((root / "reference.json").read_text())
def load(path):
    return Context().load(path).compile(dtype="float64", target="cpu")

for row in ref["lookups"]:
    fn = load(root / (row["name"] + ".flatppl"))
    dims = tuple(row["dims"])
    x = np.arange(1., np.prod(dims) + 1).reshape(dims, order="F")
    value, grad = jax.value_and_grad(fn)({"x": jnp.asarray(x)})
    assert float(value) == row["expected"]
    np.testing.assert_array_equal(grad["x"], x == row["expected"])

for case in ref["models"]:
    for mode in ("density", "generative"):
        bundle = root / (case["name"] + "_" + mode)
        fn = load(bundle / "main.flatppl")
        if mode == "density":
            def score(u):
                return fn({"unconstrained": u})
        else:
            # All sites here are unconstrained real vectors. Match each vector
            # to its block in the native coordinate order, including singletons.
            sites = json.loads((bundle / "map.json").read_text())["sites"]
            indices = {k: [i for i, n in enumerate(case["names"]) if n.startswith(v + ".")]
                       for k, v in sites.items()}
            assert sorted(i for block in indices.values() for i in block) == [0, 1]
            def score(u):
                return fn({k: u[jnp.array(ix)] for k, ix in indices.items()})
        for row in case["rows"]:
            value, grad = jax.value_and_grad(score)(jnp.array(row["u"]))
            np.testing.assert_allclose(value, row["value"], rtol=0, atol=1e-9)
            np.testing.assert_allclose(grad, row["gradient"], rtol=0, atol=1e-9)
"""

@testset "FlatPPL state and member reads" begin
    # (3,1) would still be in bounds as a linear index into a 2 by 2 matrix.
    # Neither a missing state nor a missing timestep may wrap into another axis.
    @test_throws ArgumentError ReactiveKernels.flatppl_source(bad_state, (; x=ones(2, 2)))
    @test_throws ArgumentError ReactiveKernels.flatppl_source(emission, (; x=ones(2, 2)))
    @test_throws ArgumentError ReactiveKernels.flatppl_source(member, (; x=ones(2)))
    mktempdir() do dir
        lookups = NamedTuple[]
        for (name, x) in pairs((; scalar=1.0, single=[1.0], pair=[1.0, 2.0],
                column=reshape([1., 2.], 2, 1), row=reshape([1., 2., 3.], 1, 3),
                both=ones(1, 1), full=reshape(collect(1.:6.), 2, 3)))
            push!(lookups, save_lookup(dir, name, emission, x, BRM._brm_hmm_at(x, 2, 3)))
        end
        for (name, x) in pairs((; constant=1.0, one=[1.0], three=[1., 2., 3.]))
            push!(lookups, save_lookup(dir, name, member, x, BRM.brm_subject_value(x, 3)))
        end
        models = [save_series(dir, name, model) for (name, model) in
            pairs((; hidden_markov=series_model(), KeyedMembers.examples()...))]
        python = get(ENV, "BRM_FLATPPL_PYTHON", "")
        if isempty(python)
            @info "Set BRM_FLATPPL_PYTHON to compare state and member lookups, scores and gradients"
        else
            write(joinpath(dir, "reference.json"), JSON.json((; models, lookups)))
            script = joinpath(dir, "check.py")
            write(script, CHECK_SERIES)
            @test success(pipeline(addenv(`$python $script $dir`, "JAX_PLATFORMS" => "cpu");
                stdout, stderr))
        end
    end
end

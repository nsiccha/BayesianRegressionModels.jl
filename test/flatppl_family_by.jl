# A family_by response only evaluates the law selected for each row.
using Test, BayesianRegressionModels, Distributions
using ReactiveKernels, ReactiveKernelsPPL, ReactiveKernelsFlatPPL
import JSON

const BRM = BayesianRegressionModels
const FLAT_EXT = Base.get_extension(BRM, :BayesianRegressionModelsReactiveKernelsFlatPPLExt)

@testset "NB2 trial parameters in FlatPPL" begin
    for check in (BRM._rk_nb2_mu, BRM._rk_nb2_phi)
        for x in (0.25, 1.0, 3.5)
            @test FLAT_EXT._nb2_parameter_flat(x) == check(x) == x
        end
        for x in (-1.0, 0.0, Inf, -Inf, NaN)
            @test_throws ReactiveKernels.NumericalFailure check(x)
            @test isnan(FLAT_EXT._nb2_parameter_flat(x))
        end
    end
end

# The first row selects Poisson. Its unused NB2 arguments are negative at
# every valid point below. They must affect neither the value nor the gradient.
# At count zero the NB2 mass has a finite limit as the mean goes to zero.
# Only BRM's check rejects that endpoint.
function flat_family_by()
    data = (; y=[1, 0], code=[1, 2], direction=[-1.0, 1.0])
    @brm data begin
        a ~ Normal(0, 1)
        b ~ Normal(0, 1)
        mu = direction .* a
        phi = direction .* b
        y .~ family_by.(code, Poisson(1.0), NegativeBinomial2.(mu, phi))
    end
end

const CHECK_FAMILY_BY = raw"""
import json, sys
from pathlib import Path
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import numpy as np
from flatppl import Context

root = Path(sys.argv[1])
ref = json.loads((root / "reference.json").read_text())
for route in ("density", "generative"):
    bundle = root / route
    meta = json.loads((bundle / "map.json").read_text())
    fn = Context().load(bundle / "main.flatppl").compile(dtype="float64", target="cpu")
    def score(u):
        if route == "density":
            return fn({"unconstrained": u})
        return fn({k: u[ref["names"].index(v)] for k, v in meta["sites"].items()})
    for row in ref["rows"]:
        value, gradient = jax.value_and_grad(score)(jnp.array(row["u"]))
        np.testing.assert_allclose(value, row["value"], rtol=1e-12)
        np.testing.assert_allclose(gradient, row["gradient"], rtol=1e-10, atol=1e-10)
    for u in ([0., 1.], [1., 0.], [-1., 1.], [1., -1.]):
        value = float(score(jnp.array(u)))
        assert np.isnan(value) or value == -np.inf, (route, u, value)
"""

@testset "a row selects Poisson or NB2" begin
    rk = RKBRMI(flat_family_by())
    plan = rk_bound_plan(rk)
    names = collect(coordinate_names(rk.model.layout))
    @test Set(names) == Set((:a, :b))
    score = prepare_query(rk.model, plan, :sampler)
    rows = map(([1.0, 1.0], [0.7, 2.4], [3.1, 0.8])) do u
        a, b = u[findfirst(==(:a), names)], u[findfirst(==(:b), names)]
        p = b / (a + b)
        value = sum(logpdf.(Normal(), u)) + logpdf(Poisson(1.0), 1) +
            logpdf(NegativeBinomial(b, p), 0)
        @test Base.invokelatest(score, u) ≈ value
        # The NB2 term for zero counts is b * log(p).
        gradient = [name == :a ? -a - p : -b + log(p) + 1 - p for name in names]
        (; u, value, gradient)
    end
    mktempdir() do directory
        for program in (:density, :generative)
            dest = joinpath(directory, string(program))
            write_flatppl(rk.model, plan, dest; program)
            @test isfile(joinpath(dest, "main.flatppl"))
        end
        python = get(ENV, "BRM_FLATPPL_PYTHON", "")
        if isempty(python)
            @info "Set BRM_FLATPPL_PYTHON to compare both NB2 exports with Julia"
        else
            write(joinpath(directory, "reference.json"), JSON.json((; names=string.(names), rows)))
            script = joinpath(directory, "check.py")
            write(script, CHECK_FAMILY_BY)
            @test success(pipeline(addenv(`$python $script $directory`, "JAX_PLATFORMS" => "cpu");
                stdout, stderr))
        end
    end
end

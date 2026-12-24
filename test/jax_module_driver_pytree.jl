# test/jax_module_driver_pytree.jl — `jax_module_driver.jl` takes prepared
# values that are JAX pytrees, not one array each.
#
# A `jax_source` module's `prepare_data` passes an array of tuples or records
# as the tuple of its columns (ReactiveKernels `_rk_columns_np`, RK 0.1.252 and
# later), and a padded record's lengths as a tuple with `None` for a number
# field. Such columns differ in shape, so `np.shape` of the whole tuple raises
# `ValueError: ... inhomogeneous shape` (BRM snag `jax-module-drive-2c1ee23a`,
# hit by Bruno's `web-pkpd/test/brm_jax_status.jl`). The driver records each
# array's shape in the value's own structure and evaluates the functions. A
# `StaticInt` (RK's shape-setting `int`, a pytree node with no children) is a
# leaf of shape `[]`, not its value.
#
# The module below is hand-written in that shape, so the file needs only JSON
# and a Python with `jax` (`RK_JAX_PYTHON`), not ReactiveKernels:
#
#     RK_JAX_PYTHON=<jaxenv>/bin/python BRM_JAX_REQUIRE=1 julia --project=test test/jax_module_driver_pytree.jl
using Test, JSON
include(joinpath(@__DIR__, "jax_module_driver.jl"))

const PYTREE_MODULE = raw"""
import numpy as np
import jax
import jax.numpy as jnp

# A shape-setting integer, a pytree node with no children, as RK emits it.
class StaticInt(int):
    pass

jax.tree_util.register_pytree_node(StaticInt, lambda s: ((), int(s)), lambda v, _: StaticInt(v))

DATA = ["n"]
PREPARED = ["design", "design_lengths", "pairs", "y", "n_static"]
INPUTS = ["n"]
DIMENSION = 3
UNTRANSLATED = {}

def prepare_data(n):
    i = np.arange(int(n))
    j10, j4 = np.arange(10), np.arange(4)
    # A vector of records: two vector fields padded to widths 10 and 4, and a
    # number field. Their lengths: one array per vector field, None for the
    # number field.
    design = (((i[:, None] * 10 + j10[None, :]) % 7) / 7.0,
              ((i[:, None] * 4 + j4[None, :]) % 5) / 5.0,
              i / float(n))
    design_lengths = (1 + i % 10, 1 + i % 4, None)
    pairs = (i.astype(np.float64), (i ** 2).astype(np.float64))  # same-shape columns
    return dict(design=design, design_lengths=design_lengths, pairs=pairs, y=np.cos(i),
                n_static=StaticInt(n))

def _masked_sum(x, lengths):
    return jnp.sum(x * (jnp.arange(x.shape[1])[None, :] < lengths[:, None]), axis=1)

def _residual(u, design, design_lengths, pairs, y, n_static):
    a, b, c = design
    la, lb, _ = design_lengths
    p0, p1 = pairs
    eta = u[0] * _masked_sum(a, la) + u[1] * _masked_sum(b, lb) + u[2] * c + 1e-3 * (p0 - 0.5 * p1)
    return y[:n_static] - 0.1 * eta   # a static slice under jit

def log_prior(u, design, design_lengths, pairs, y, n_static):
    return -0.5 * jnp.sum(u ** 2)

def log_likelihood(u, design, design_lengths, pairs, y, n_static):
    return -0.5 * jnp.sum(_residual(u, design, design_lengths, pairs, y, n_static) ** 2)

def log_jacobian(u, design, design_lengths, pairs, y, n_static):
    return jnp.asarray(0.0)

def log_density(u, design, design_lengths, pairs, y, n_static):
    return (log_prior(u, design, design_lengths, pairs, y, n_static)
            + log_likelihood(u, design, design_lengths, pairs, y, n_static))

def constrain(u, design, design_lengths, pairs, y, n_static):
    return u

def dimension(prepared):
    return 3
"""

# The same density in Julia, as an independent reference.
function pytree_reference(n, u)
    i = 0:n-1
    a = [((ii * 10 + j) % 7) / 7 for ii in i, j in 0:9]
    b = [((ii * 4 + j) % 5) / 5 for ii in i, j in 0:3]
    sa = [sum(a[k, 1:1+(i[k]%10)]) for k in 1:n]
    sb = [sum(b[k, 1:1+(i[k]%4)]) for k in 1:n]
    c = i ./ n
    X = hcat(sa, sb, c)
    r = cos.(i) .- 0.1 .* (X * u .+ 1e-3 .* (i .- 0.5 .* i .^ 2))
    prior, lik = -0.5 * sum(abs2, u), -0.5 * sum(abs2, r)
    (; prior, lik, density=prior + lik, grad=-u .+ 0.1 .* (X' * r))
end

@testset "jax_module_driver: prepared values that are pytrees" begin
    if brm_jax_require_python()
        n = 12
        us = [[0.1, -0.2, 0.3], [0.0, 0.5, -0.1]]
        run = brm_jax_run(PYTREE_MODULE, [(; n)], [us])
        d = only(run.datasets)
        # Each leaf's shape, in the value's own structure; `None` stays `nothing`.
        @test d["prepared"]["design"] == [[n, 10], [n, 4], [n]]
        @test d["prepared"]["design_lengths"] == [[n], [n], nothing]
        @test d["prepared"]["pairs"] == [[n], [n]]
        @test d["prepared"]["y"] == [n]   # a lone array keeps its plain shape list
        @test d["prepared"]["n_static"] == []   # a StaticInt is a leaf, not its value
        @test d["dimension"] == 3
        for (u, p) in zip(us, d["points"])
            ref = pytree_reference(n, u)
            for (f, want) in (("log_prior", ref.prior), ("log_likelihood", ref.lik),
                              ("log_density", ref.density), ("log_jacobian", 0.0))
                @test p[f]["eager"] ≈ want rtol = 1e-12
                @test p[f]["jit"] ≈ want rtol = 1e-12
                @test p[f]["jit_args"]["ok"]
                p[f]["jit_args"]["ok"] && @test p[f]["jit_args"]["value"] ≈ want rtol = 1e-12
            end
            @test p["grad"] ≈ ref.grad rtol = 1e-12
            @test p["grad_eager"] ≈ ref.grad rtol = 1e-12
            @test p["grad_args"]["ok"]
            p["grad_args"]["ok"] && @test p["grad_args"]["value"] ≈ ref.grad rtol = 1e-12
            @test p["constrain_eager"] ≈ u
        end
    end
end

@testset "jax_module_driver: a form no caller names is not evaluated" begin
    # A name the driver does not know is refused before Python starts.
    @test_throws "no form \"log_density\"" brm_jax_run(PYTREE_MODULE, [(; n=12)], [[]];
        forms=("log_density",))
    if brm_jax_require_python()
        u = [0.1, -0.2, 0.3]
        # `constrain` cannot run in this module, and nothing here asks for it.
        broken = replace(PYTREE_MODULE, "    return u\n" => "    raise RuntimeError('unread')\n")
        @test broken != PYTREE_MODULE
        run = brm_jax_run(broken, [(; n=12)], [[u]]; forms=BRM_JAX_DENSITY_FORMS)
        p = only(only(run.datasets)["points"])
        ref = pytree_reference(12, u)
        @test Set(keys(p["log_density"])) == Set(("eager", "jit"))
        @test all(v -> isapprox(v, ref.density; rtol = 1e-12), values(p["log_density"]))
        @test p["grad"] ≈ ref.grad rtol = 1e-12
        @test all(f -> isempty(p[f]), ("log_prior", "log_likelihood", "log_jacobian"))
        @test isdisjoint(keys(p), ("grad_eager", "grad_args", "constrain_eager", "constrain_jit"))
        # Without `jax.jit` only at the points named.
        some = only(brm_jax_run(PYTREE_MODULE, [(; n=12)], [[u, 2u, 3u]]; eager_points=(1, 3)).datasets)["points"]
        for (k, p) in enumerate(some)
            @test haskey(p["log_density"], "eager") == haskey(p, "grad_eager") ==
                haskey(p, "constrain_eager") == (k != 2)
            @test p["log_density"]["jit"] ≈ pytree_reference(12, k .* u).density rtol = 1e-12
        end
        # Asked for everything, the same module fails.
        @test_throws "unread" brm_jax_run(broken, [(; n=12)], [[u]])
    end
end

# One group of effects `z` with the log scale `u[0]`, without cells and with one.
const PLAIN_MODULE = raw"""
import jax.numpy as jnp
DATA = ["y"]
PARAMETERS = {"z": {"start": 1, "stop": 3, "dims": (2,)}}
UNTRANSLATED = {}

def prepare_data(y):
    return dict(y=y)

def log_density(u, y):
    return -0.5 * jnp.sum(u ** 2) - 0.5 * jnp.sum((y - u[1:] * jnp.exp(u[0])) ** 2)
"""
const CHARTED_MODULE = PLAIN_MODULE * raw"""
CELLS = ({"name": "z", "level": 1, "target": 0.0},)
_plain = log_density

def endpoints(q, chart, y):
    return {"z": {"location": 0.0, "log_scale": q[0]}}

def to_model(q, chart, y):
    return q.at[1:].set(q[1:] * jnp.exp(-chart["z"] * q[0]))

def from_model(u, chart, y):
    return u.at[1:].set(u[1:] * jnp.exp(chart["z"] * u[0]))

def log_density(q, chart, y):
    return _plain(to_model(q, chart, y), y) - jnp.sum(jnp.broadcast_to(chart["z"], (2,)) * q[0])
"""

@testset "jax_module_driver: a module with cells" begin
    if brm_jax_require_python()
        y = [0.4, -0.2]
        points = [[0.3, 0.5, -1.0], [-0.7, 0.1, 0.2]]
        charts = [Dict("z" => 1.0), Dict("z" => [0.25, 0.75])]
        out = brm_jax_charted_run(CHARTED_MODULE, PLAIN_MODULE, (; y), points, charts)
        @test only(out["CELLS"])["name"] == "z"
        @test out["layout"]["z"] == Dict("start" => 1, "stop" => 3, "dims" => [2])
        for (i, (u, r)) in enumerate(zip(points, out["points"]))
            density = -sum(abs2, u) / 2 - sum(abs2, y .- u[2:3] .* exp(u[1])) / 2
            @test r["plain"] ≈ density rtol = 1e-12
            @test r["at_target"] ≈ density rtol = 1e-12
            @test r["endpoints"]["z"]["log_scale"] == u[1]
            for (j, (chart, cr)) in enumerate(zip(charts, r["charts"]))
                @test cr["q"] ≈ [u[1]; u[2:3] .* exp.(chart["z"] .* u[1])] rtol = 1e-12
                @test cr["to_model"] ≈ u rtol = 1e-12
                @test cr["roundtrip"] ≈ cr["q"] rtol = 1e-12
                @test cr["jit"] ≈ density - sum(chart["z"] .* [1, 1]) * u[1] rtol = 1e-12
                @test cr["ad_directional"] ≈ cr["directional"] rtol = 1e-7
                # Without `jax.jit` once: the first point, the last chart.
                @test haskey(cr, "eager") == ((i, j) == (1, 2))
                haskey(cr, "eager") && @test cr["eager"] ≈ cr["jit"] rtol = 1e-12
            end
        end
    end
end

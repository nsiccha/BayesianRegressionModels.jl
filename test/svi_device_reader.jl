# Assemble one padded, selected row from the exported functions. The
# reference is the model's unpadded indexed query and its Enzyme pullback.
include("jax_module_driver.jl")
using ReactiveKernelsJAX

const _SWEEP_READER_CHECK = raw"""
import jax
import jax.numpy as jnp
import numpy as np
jax.config.update("jax_enable_x64", True)
from field_length import evaluate as length_value
from field_lkj import evaluate as lkj
from field_system import evaluate as solve
from sweep_correlation import evaluate as correlation
from sweep_row import evaluate as coefficients
from sweep_logsd import evaluate as logsd
from sweep_map import evaluate as mapping

def lengths(x, h):
    p = h['place']
    return length_value(h['known'], h['floor'], x[p-1] if p else 0., p != 0)

def channel(x):
    if factor['known'] is not None:
        return jnp.asarray(factor['known'])
    return lkj(x[factor['places']-1], channels)

# Use the explicit spatial derivative even for pairs at the same station.
def read(x, geo, count, c, scale_only):
    s, ds = lengths(x, spatial)
    t, dt = lengths(x, temporal)
    def entry(i, j):
        return correlation(geo['east'], geo['north'], geo['lag'], geo['active'], i, j, s, t)
    ids = jnp.arange(1, len(geo['active']) + 1)
    K, Ks, Kt = jax.vmap(jax.vmap(entry, (None, 0)), (0, None))(ids, ids)

    def row(A, L):
        b, F, _, pivot = solve(A[1:,1:], A[1:,0])
        value = coefficients(b, F, count, L, c)
        return jnp.where((pivot == 1) & (F > 0), value, jnp.nan)

    L = channel(x)
    value = row(K, L)
    def direction(u):
        dK = jnp.zeros_like(K)
        if spatial['place']:
            dK = dK + Ks * ds * u[spatial['place']-1]
        if temporal['place']:
            dK = dK + Kt * dt * u[temporal['place']-1]
        dL = jax.jvp(channel, (x,), (u,))[1]
        f = (lambda A, B: row(A, B)[-1]) if scale_only else row
        return jax.jvp(f, (K, L), (dK, dL))[1]

    J = jax.vmap(direction)(jnp.eye(len(x))).T
    log, slope = logsd(value[-1], J if scale_only else J[-1])
    return value.at[-1].set(log), slope if scale_only else J.at[-1].set(slope)

compiled = jax.jit(read, static_argnums=(4,))
largest = 0.
def check(r, expected, scale, mapped):
    global largest
    if r['values'] is not None:
        values = r['values']
        np.testing.assert_array_equal(np.r_[values[:len(expected)-1],values[-1]], expected[:,0])
        np.testing.assert_array_equal(values[len(expected)-1:-1], 0.)
        np.testing.assert_allclose(jax.jit(mapping)(.3, values[-1]), mapped,
                                   rtol=2e-10, atol=2e-10)
        return
    args = (hyper, r['geometry'], r['count'], r['c'])
    value, J = compiled(*args, False)
    same, partial = compiled(*args, True)
    np.testing.assert_allclose(same, value, rtol=2e-10, atol=2e-10)
    np.testing.assert_allclose(partial, scale[-1,1:], rtol=2e-10, atol=2e-10)
    assert np.isnan(scale[:-1,1:]).all()
    got = np.column_stack((value, J))
    np.testing.assert_array_equal(got[len(expected)-1:-1], 0.)
    actual = np.vstack((got[:len(expected)-1], got[-1]))
    np.testing.assert_allclose(actual, expected, rtol=2e-10, atol=2e-10)
    largest = max(largest, np.max(np.abs(actual - expected)))
"""

function check_exported_rows(native, device, hyper)
    brm_jax_require_python() || return
    reader = device.reader
    width = native.field.f.max_items + 1
    # Cover each actual width and channel, with one common padded shape.
    selected = unique(k -> (length(device.parents[k]), device.layout.channel[k]),
        eachindex(device.parents))
    @test_throws DimensionMismatch reader.row(first(selected); parents=-1)
    mktempdir() do dir
        for (name, args) in (
                (:field_length, (1.0, 0.0, 0.0, true)),
                (:field_lkj, ([0.1], [1, 2])),
                (:field_system, (ones(1,1), [0.1])),
                (:sweep_correlation, ([0.0], [1.0], [1.0], [true], 1, 1, 1.0, 1.0)),
                (:sweep_row, ([0.1], 0.8, 1, [1.0;;], 1)),
                (:sweep_logsd, (0.5, [0.1])),
                (:sweep_map, (0.3, -0.5)))
            signature = BRM._BRM_SVI_KERNEL_DEFINITIONS[name].args[1]
            ports = Tuple(signature.args[2:end])
            source = jax_source(BRM._rk_svi_kernels()[name]; have=ports,
                functions=(evaluate=:result,), types=NamedTuple{ports}(typeof.(args)))
            write(joinpath(dir, string(name, ".py")), source)
        end
        script = joinpath(dir, "check.py")
        open(script, "w") do io
            println(io, _SWEEP_READER_CHECK)
            for name in (:spatial, :temporal, :factor, :channels)
                println(io, name, " = ", _py(reader[name]))
            end
            println(io, "hyper = ", _py(hyper))
            for k in selected
                entry = reader.row(k; parents=width)
                J = native.reader.coefficients(hyper, k, true)
                S = native.reader.coefficients(hyper, k, true; scale_only=true)
                mapped = BRM._svi_sweep_map(0.3, J[end,1])
                println(io, "check(", _py(entry), ", ", _py(J), ", ", _py(S), ", ", _py(mapped), ")")
            end
            println(io, "print('Selected SVI rows', jax.default_backend(), '", length(selected),
                " rows, ", length(hyper), " parameters, max absolute error', largest)")
        end
        @test success(pipeline(`$BRM_JAX_PYTHON $script`; stdout, stderr))
    end
end

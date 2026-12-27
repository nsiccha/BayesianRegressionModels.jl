# The footprint `gmrf` term as a FlatPPL program: the padded density the program
# computes against the native one, and both programs of a model. With
# BRM_FLATPPL_PYTHON naming a Python with `flatppl` and JAX, the written density's
# value and derivatives are also compared with the native ones there.
include(joinpath(@__DIR__, "fitting_packages.jl"))
using Test, BayesianRegressionModels, LinearAlgebra
using ReactiveKernels, ReactiveKernelsPPL, ReactiveKernelsFlatPPL
import JSON
const BRM = BayesianRegressionModels
const FLATPPL_EXT = Base.get_extension(BRM, :BayesianRegressionModelsReactiveKernelsFlatPPLExt)
const RK_EXT = Base.get_extension(BRM, :BayesianRegressionModelsReactiveKernelsExt)

# Positions read at every time, one row per channel. The regular later times share
# conditioning patterns, and the first reads leave patterns to pad.
function flatppl_field(C, npositions, times, neighbors)
    east = [10 * abs(sin(3.7i)) for i in 1:npositions]
    north = [10 * abs(cos(2.3i)) for i in 1:npositions]
    rows = [(east[i], north[i], t, c) for t in times for i in 1:npositions for c in 1:C]
    support = BRM.brm_gmrf_footprint_support(ntuple(k -> getindex.(rows, k), 4)..., neighbors)
    L = C == 1 ? ones(1, 1) : Matrix(cholesky(0.4 .* ones(C, C) + 0.6I).L)
    (; support, L, x=[sin(1.3i) for i in 1:support.geometry.ncoordinates])
end
const FLATPPL_FIELDS = (; shared=flatppl_field(2, 7, [0.0, 1.0, 2.0, 3.0, 9.0], 3),
    no_parents=flatppl_field(3, 1, [0.0], 2))
# The last three lie outside the support of a field with neighbours: correlations
# that all round to one, and a zero and an infinite length.
const FLATPPL_LENGTHS = ((2.5, 3.0), (0.4, 0.2), (30.0, 8.0), (1e12, 1e12), (0.0, 1.0), (1.0, Inf))

@testset "the padded density is the native one: $name" for (name, fx) in pairs(FLATPPL_FIELDS)
    f = fx.support.geometry
    name === :shared && @test length(f.pattern_ptr) - 1 < length(f.position)
    density = FLATPPL_EXT._gmrf_vecchia_table_density
    for (spatial, temporal) in FLATPPL_LENGTHS
        native = BRM._brm_vecchia_logdensity(fx.x, spatial, temporal, fx.L, f)
        @test density(fx.x, spatial, temporal, fx.L, f) ≈ native rtol=1e-12
    end
    @test BRM._brm_vecchia_logdensity(fx.x, 0.0, 1.0, fx.L, f) == -Inf
end

# The reads the emitted model makes of the fitted column.
@kernel function flatppl_field_density(field, spatial, temporal, L, fitted)
    support = fitted[1]
    geometry = support.geometry
    return RK_EXT._gmrf_vecchia_density(field, spatial, temporal, L, geometry)
end

# The FlatPPL set and the JSON value of one table. Integer cells are read as the
# record `ReactiveKernels.flatppl_segments` makes of them.
flatppl_column(x::Vector{Float64}) = ("cartpow(reals, $(length(x)))", x)
flatppl_column(x::Vector{Int}) = ("cartpow(integers, $(length(x)))", x)
flatppl_column(x::Vector{Bool}) = ("cartpow(booleans, $(length(x)))", x)
function flatppl_column(x::Vector{Vector{Int}})
    s = ReactiveKernels.flatppl_segments(x)
    fields = [k => flatppl_column(getproperty(s, k)) for k in (:values, :starts, :ends, :cells)]
    ("cartprod($(join(["$k = $domain" for (k, (domain, _)) in fields], ", ")))",
        Dict(string(k) => value for (k, (_, value)) in fields))
end

function write_flatppl_field(directory, name, fx)
    fitted = [fx.support]
    src = ReactiveKernels.flatppl_source(flatppl_field_density,
        (; field=fx.x, spatial=2.5, temporal=3.0, fx.L, fitted); name=:density)
    # The arrays are data. FlatPPL fixes array sizes when it compiles, so the
    # program gives the footprint's sizes as numbers.
    tables = pairs(ReactiveKernelsFlatPPL.translate_input(fx.support.geometry))
    arrays = [k => flatppl_column(v) for (k, v) in tables if !(v isa Int)]
    data = Dict(string(k) => value for (k, (_, value)) in arrays)
    geometry = join([v isa Int ? "$k = $v" : "$k = bound.tables.$k" for (k, v) in tables], ", ")
    domain = "cartprod($(join(["$k = $d" for (k, (d, _)) in arrays], ", ")))"
    fields = join(["tables = $domain"; ["$(first(c)) = reals" for c in src.constants]], ", ")
    C = size(fx.L, 1)
    write(joinpath(directory, "$name.flatppl"), """
        flatppl_compat = "0.1"
        bound = load_data("$name.json", cartprod($fields))
        $(src.text)
        point = elementof(cartprod(field = cartpow(reals, $(length(fx.x))), spatial = reals,
            temporal = reals, L = cartpow(reals, [$C, $C])))
        inputs = point
        outputs = $(src((field="point.field", spatial="point.spatial", temporal="point.temporal",
            L="point.L", fitted="record(v1 = record(geometry = record($geometry)))")))
        """)
    write(joinpath(directory, "$name.json"), JSON.json(merge(Dict{String,Any}("tables" => data),
        Dict{String,Any}(src.constants))))
    text(x) = isfinite(x) ? x : string(x)
    points = map(FLATPPL_LENGTHS) do (spatial, temporal)
        native = BRM._brm_vecchia_gradient(fx.x, spatial, temporal, fx.L, fx.support.geometry)
        (; spatial=text(spatial), temporal=text(temporal), value=text(native.value),
            gradient=(; native.field, spatial=native.spatial_length, temporal=native.temporal_length,
                L=collect(eachrow(native.L))))
    end
    write(joinpath(directory, "$name.native.json"),
        JSON.json((; field=fx.x, L=collect(eachrow(fx.L)), points)))
    src.text
end

const FLATPPL_CHECK = raw"""
import json, sys
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp, numpy as np
from flatppl import Context
for name in sys.argv[2:]:
    native = json.load(open(f"{sys.argv[1]}/{name}.native.json"))
    density = jax.value_and_grad(Context().load(f"{sys.argv[1]}/{name}.flatppl").compile(
        dtype="float64", target="cpu"))
    for p in native["points"]:
        value, gradient = density(dict(field=jnp.array(native["field"]), L=jnp.array(native["L"]),
            spatial=jnp.float64(float(p["spatial"])), temporal=jnp.float64(float(p["temporal"]))))
        expected = float(p["value"])
        if not np.isfinite(expected):
            assert float(value) == expected, (name, p["spatial"], float(value))
            continue
        np.testing.assert_allclose(float(value), expected, rtol=1e-11)
        for k, want in p["gradient"].items():
            np.testing.assert_allclose(np.asarray(gradient[k]), want, atol=1e-10, rtol=1e-10)
"""

@testset "the density as FlatPPL text" begin
    mktempdir() do directory
        for (name, fx) in pairs(FLATPPL_FIELDS)
            @test occursin("bessel_k", write_flatppl_field(directory, name, fx))
        end
        python = get(ENV, "BRM_FLATPPL_PYTHON", "")
        if isempty(python)
            @info "BRM_FLATPPL_PYTHON is unset: the FlatPPL values were not computed"
        else
            script = joinpath(directory, "check.py")
            write(script, FLATPPL_CHECK)
            names = collect(string.(keys(FLATPPL_FIELDS)))
            @test success(pipeline(addenv(`$python $script $directory $names`, "JAX_PLATFORMS" => "cpu");
                stdout, stderr))
        end
    end
end

@testset "both programs of a model" begin
    rows = [(10 * abs(sin(3.7i)), 10 * abs(cos(2.3i)), t) for t in (0.0, 1.0, 2.0) for i in 1:4]
    data = (; x=getindex.(rows, 1), z=getindex.(rows, 2), time=getindex.(rows, 3),
        y=[0.3 * sin(i) for i in eachindex(rows)])
    model = @brm data begin
        field ~ 0 + gmrf((x, z), time; neighbors=3)
        y .~ Normal.(field, 0.5)
    end
    rk = RKBRMI(model)
    plan = rk_bound_plan(rk)
    generative = flatppl_model(rk.model, plan)
    density = ReactiveKernels.flatppl_source(rk.model, plan)
    for program in (generative, density)
        @test occursin("bessel_k", program.code)
        support = only(filter(x -> x isa Dict && haskey(x, "geometry"), collect(values(program.data))))
        @test length(support["geometry"]["pattern"]) == length(rows)
    end
end

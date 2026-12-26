# Model-level parity of an RKBRMI backend and its Python/JAX module, shared by
# `rk_jax_models.jl` and `rk_jax_delays.jl`: `jax_source(rk.model,
# rk_bound_plan(rk))` run in a real Python process (`jax_module_driver.jl`;
# brm-use references/reactivekernels.md, "A Python/JAX module").
#
# For each model, at several points of the unconstrained space:
# - `log_density`, `log_prior`, `log_likelihood` and `log_jacobian` under `jax.jit`
#   with the prepared data closed over, and `log_density` with them traced as
#   arguments, against RKPPL's native `:sampler`, `:prior`, `:likelihood` and
#   `:log_jacobian` queries. At the first point the four also run without `jax.jit`,
#   which fails on other code (Python control flow), not at other points;
# - `jax.grad` of `log_density` in both compiled forms against the native Enzyme
#   gradient of `rk_logdensity_problem`;
# - `constrain` against the native constrained values, and `values=` outputs
#   against the native value query.
#
# Tolerances. Both sides compute in float64 (the module enables x64 itself,
# which the driver checks) with the same operations; they differ only in
# summation order and fused operations, so values agree to a few ulp times the
# number of summands (measured ≤ 4e-16 relative) and gradients, both exact AD,
# to the same order (measured ≤ 3e-14). `rtol = 1e-12` for values and `1e-10`
# for gradients leave two orders of margin without hiding a modelling
# difference, which shows at 1e-3 or larger.
include(joinpath(@__DIR__, "fitting_packages.jl"))
include(joinpath(@__DIR__, "testset_filter.jl"))
using Test, Random, LinearAlgebra
using BayesianRegressionModels, Distributions
using ReactiveKernels, ReactiveKernelsPPL, ReactiveKernelsJAX
using Enzyme, ADTypes, LogDensityProblems

include("jax_module_driver.jl")

# The module contract tested here is RK's JAX lowering as it landed on RK main
# (`ddc30859`, RK 0.1.130 / RKPPL 0.1.140): CDF-based laws and derivative-rule
# primals translate, a module is generic in sizes (`prepare_data(**raw)`,
# `m.dimension(prepared)`, `(unconstrained, **prepared)`, integer sizes static
# under `jax.jit(f)(u, **prepared)`), an observed `@scan` runs per group and
# `constrain` nests by scope, as native `constrain` does. RK 0.1.132 (`88813eb3`)
# also translates multi-axis and level-correlated HSGP terms. RK 0.1.678
# handles differently typed grouping columns in a joint HSGP projection.
pkgversion(ReactiveKernels) >= v"0.1.678" && pkgversion(ReactiveKernelsPPL) >= v"0.1.140" ||
    error("test/rk_jax_parity.jl needs ReactiveKernels 0.1.678 and ReactiveKernelsPPL " *
        "0.1.140 or later (run test/setup_env.jl)")

# A binding's own layout: a forecast replay shares the fit's graph but binds the
# design's missing entries, so its coordinates differ from `rk.model.layout`'s.
const RK_EXT = Base.get_extension(BayesianRegressionModels, :BayesianRegressionModelsReactiveKernelsExt)
bound_layout(rk) = RK_EXT._rk_bound_layout(rk)
points(rk) = [0.3 .* randn(Xoshiro(100 + k), bound_layout(rk).total) for k in 1:3]

# Native references at `us` of the program `built` bound as `plan`;
# `value_and_gradient(u)` is its log density with the native gradient.
function native_reference(built, plan, layout, value_and_gradient, us; values = ())
    queries = Dict(p => prepare_query(built, plan, p) for p in (:sampler, :prior, :likelihood, :log_jacobian))
    value_queries = Dict(v => prepare_query(built, plan, (v,)) for v in values)
    map(us) do u
        lp, g = value_and_gradient(u)
        (; densities = Dict(p => Base.invokelatest(q, u) for (p, q) in queries), lp, g,
           constrained = ReactiveKernelsPPL.constrain(layout, u),
           values = Dict(v => Base.invokelatest(q, u) for (v, q) in value_queries))
    end
end
function native_reference(rk::RKBRMI, us; values = ())
    problem = rk_logdensity_problem(rk; ad_backend = AutoEnzyme(; mode = Enzyme.Reverse))
    native_reference(rk.model, rk_bound_plan(rk), bound_layout(rk),
        u -> LogDensityProblems.logdensity_and_gradient(problem, u), us; values)
end

# The module's `constrain` names a submodel's parameter `<submodel>.<name>`.
include("rk_constrained_scalars.jl")

const FUNCTIONS = (("log_density", :sampler), ("log_prior", :prior),
    ("log_likelihood", :likelihood), ("log_jacobian", :log_jacobian))
# What `check_parity` reads, with the functions `by_argument` compiled for prepared
# data traced as arguments. `log_density` contains the other three.
parity_forms(by_argument) = ("grad", "grad_args", "constrain_eager", "constrain_jit",
    ("$f.$form" for (f, _) in FUNCTIONS for form in ("eager", "jit"))...,
    ("$f.jit_args" for f in by_argument)...)
# Run module `src` on every dataset at its points, `uncompiled` of them without
# `jax.jit` too.
run_parity(src, datasets, uss; uncompiled = 1:1, by_argument = ("log_density",)) =
    brm_jax_run(src, datasets, uss; forms = parity_forms(by_argument), eager_points = uncompiled)

# The module's `constrain`, keyed `<scope>.<name>` as `flat_names` keys the
# native values (nested by scope).
flat_constrain(d::AbstractDict, prefix = "") = reduce(merge,
    (v isa AbstractDict ? flat_constrain(v, prefix * k * ".") : Dict(prefix * k => v) for (k, v) in d);
    init = Dict{String,Any}())

# `untranslated`: the preparation steps the module leaves to Julia. The run gets
# Julia's value for them (`brm_jax_inputs`), so an unnamed one would go unseen.
function check_translated(run, untranslated = ())
    @test Set(keys(run.module_constants["UNTRANSLATED"])) == Set(String.(untranslated))
end

# Compare dataset `k` of a Python run with its native `reference`, one entry per point.
function check_points(run, k, reference; uncompiled = 1:1, by_argument = ("log_density",))
    for (j, n) in enumerate(reference)
        p = run.datasets[k]["points"][j]
        @test n.lp ≈ n.densities[:sampler] rtol = 1e-12
        for (f, preset) in FUNCTIONS
            j in uncompiled && @test p[f]["eager"] ≈ n.densities[preset] rtol = 1e-12 atol = 1e-12
            @test p[f]["jit"] ≈ n.densities[preset] rtol = 1e-12 atol = 1e-12
            f in by_argument || continue
            # The prepared data traced as arguments: one executable for every
            # dataset of these shapes.
            @test p[f]["jit_args"]["ok"]
            if p[f]["jit_args"]["ok"]
                @test p[f]["jit_args"]["value"] ≈ n.densities[preset] rtol = 1e-12 atol = 1e-12
            end
        end
        @test p["grad_args"]["ok"]
        if p["grad_args"]["ok"]
            @test vec(collect(p["grad_args"]["value"])) ≈ n.g rtol = 1e-10 atol = 1e-10
        end
        @test vec(collect(p["grad"])) ≈ n.g rtol = 1e-10 atol = 1e-10
        cjit = flat_constrain(p["constrain_jit"])
        for (name, value) in flat_names(n.constrained)
            @test vec(collect(cjit[name])) ≈ vec(collect(Float64.(value))) rtol = 1e-12 atol = 1e-12
        end
        if j in uncompiled
            ceager = flat_constrain(p["constrain_eager"])
            for (name, value) in flat_names(n.constrained)
                @test vec(collect(ceager[name])) ≈ vec(collect(Float64.(value))) rtol = 1e-12 atol = 1e-12
            end
        end
        for (v, value) in n.values
            @test vec(collect(cjit[String(v)])) ≈ vec(collect(Float64.(value))) rtol = 1e-12 atol = 1e-12
        end
    end
end

function check_parity(rk, run, k, us; values = (), untranslated = (), checks...)
    check_translated(run, untranslated)
    check_points(run, k, native_reference(rk, us; values); checks...)
end

# Every definition BRM emits into the program carries a docstring (the program is
# readable and documented by itself; a component's is its author's, so a component
# checked here needs one), and RKPPL keeps each submodel's as its
# definition record, which RK's JAX export turns into the Python function's docstring.
# `undocumented` matches the names of the definitions that have none yet: by default the
# scalar law an observation provider supplies (`_rk_observation_source!`), as BRM's own
# does for the censored delays, and its weighted form (`…_scalar_logdensity_weighted`).
function check_documented(rk; undocumented = r"_scalar_logdensity")
    emitted = BayesianRegressionModels._rk_emit_ast(rk.plan)
    records = rkppl_documentation(rk_bound_plan(rk))
    for definition in emitted.defs
        source = BayesianRegressionModels._rk_source_definition(definition)
        if occursin(undocumented, String(source.name))
            @test_broken BayesianRegressionModels._brm_is_doc(definition)
            continue
        end
        @test BayesianRegressionModels._brm_is_doc(definition)
        @test !isempty(strip(definition.args[3]))
        source.kind === :rkppl || continue
        @test any(r -> r.definition === source.name && r.markdown == definition.args[3],
            records)
    end
end

function check_model(rk; values = (), us = points(rk), untranslated = (), uncompiled = 1:1,
        documentation...)
    check_documented(rk; documentation...)
    src = jax_source(rk.model, rk_bound_plan(rk); values)
    @test src isa JAXSource
    brm_jax_require_python() || return src
    run = run_parity(src, [brm_jax_inputs(rk, src)], [us]; uncompiled)
    @test run.x64_after_import   # the module enables float64 itself
    check_parity(rk, run, 1, us; values, untranslated, uncompiled)
    src
end

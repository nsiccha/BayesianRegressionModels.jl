# Shared acceptance for a complete printed model, its definitions, ordinary
# callable bindings and data. No translated-plan modifications are replayed.
import ReactiveKernelsPPL

function check_rk_source_roundtrip(backend; ad_backend=nothing, want=())
    brm = BayesianRegressionModels
    ext = Base.get_extension(brm, :BayesianRegressionModelsReactiveKernelsExt)
    emitted = brm._rk_emit_ast(backend.plan)
    # The model as written, and the standard overlay of its law blocks.
    retype(x) = Meta.parse(sprint(Base.show_unquoted, x))
    laws = Dict{Symbol,Any}(name => brm._RKLawOverlay(Any[retype(s) for s in overlay.statements])
        for (name, overlay) in emitted.laws)
    retyped = brm._RKEmittedProgram(
        [retype(definition) for definition in emitted.defs],
        retype(emitted.main), emitted.bindings, Dict{Symbol,Any}(), laws)
    original = ext._rk_translated_plan(backend.plan)
    translated = ext._rk_translate_from_emitted(backend.plan, retyped)
    rebuilt = Base.invokelatest(ReactiveKernelsPPL.build_kernel, translated)
    @test ReactiveKernelsPPL.coordinate_names(rebuilt.layout) ==
        ReactiveKernelsPPL.coordinate_names(backend.model.layout)
    N = backend.model.layout.total
    probes = (zeros(N), fill(0.13, N), N <= 1 ? fill(-0.2, N) :
        collect(range(-0.2, 0.3; length=N)))
    # A held-out program reads a fit's draws and has no density (brm-use
    # "Response likelihood hold-out").
    presets = isempty(brm._rk_held_out_names(backend.plan)) ?
        (:sampler, :prior, :likelihood) : (:prior,)
    for u in probes, preset in presets
        before = copy(u)
        a = Base.invokelatest(
            ReactiveKernelsPPL.prepare_query(backend.model, original, preset), u)
        b = Base.invokelatest(
            ReactiveKernelsPPL.prepare_query(rebuilt, translated, preset), u)
        @test isequal(a, b)
        @test isequal(u, before)
    end
    if !isempty(want)
        qa = ReactiveKernelsPPL.prepare_query(backend.model, original, want)
        qb = ReactiveKernelsPPL.prepare_query(rebuilt, translated, want)
        for u in probes
            @test isequal(Base.invokelatest(qa, u), Base.invokelatest(qb, u))
        end
    end
    if ad_backend !== nothing
        qa = ReactiveKernelsPPL.prepare_sampler(backend.model, original, first(probes);
            backend=ad_backend)
        qb = ReactiveKernelsPPL.prepare_sampler(rebuilt, translated, first(probes);
            backend=ad_backend)
        for u in probes
            ga, gb = similar(u), similar(u)
            va, _ = ReactiveKernelsPPL.sampler_value_and_gradient!(qa, ga, u)
            vb, _ = ReactiveKernelsPPL.sampler_value_and_gradient!(qb, gb, u)
            @test isequal(va, vb)
            @test ga ≈ gb atol=2e-13 rtol=2e-13
            @test all(isfinite, ga)
        end
    end
    return backend
end

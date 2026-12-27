using Test, BayesianRegressionModels, Distributions, ReactiveKernels, ReactiveKernelsPPL
const DOC_NATIVE_BRM = BayesianRegressionModels
const DOC_NATIVE_EXT = Base.get_extension(DOC_NATIVE_BRM, :BayesianRegressionModelsReactiveKernelsExt)

@testset "BRM authored records lower through ordinary RKPPL wrappers" begin
    source = quote
        "Global slope."
        theta ~ Normal(0, 1)
        "Expected response."
        mu = theta .* x
        "Measured response."
        y .~ Normal.(mu, 1)
    end
    data = (; x=[-.4, .2, .8], y=[.1, .3, .7])
    model = brm(source; mod=@__MODULE__)(data)
    plan = DOC_NATIVE_BRM._brm_rk_plan(model)
    plain = DOC_NATIVE_BRM._rk_emit_ast(plan)
    documented = DOC_NATIVE_BRM._rk_emit_ast(plan; documentation=brm_documentation(model))
    @test DOC_NATIVE_BRM._rk_program_statements(documented) ==
        DOC_NATIVE_BRM._rk_program_statements(plain)
    bound = DOC_NATIVE_EXT._rk_translate_from_emitted(plan, documented)
    control = DOC_NATIVE_EXT._rk_translate_from_emitted(plan, plain)
    records = rkppl_documentation(bound)
    @test [(d.path, d.markdown) for d in records] ==
        [((:theta,), "Global slope."), ((:mu,), "Expected response."),
         ((:y,), "Measured response.")]
    @test all(d -> d.line > 0 && d.file !== nothing, records)
    built, original = build_kernel(bound), build_kernel(control)
    @test coordinate_names(built.layout) == coordinate_names(original.layout)
    for u in ([0.0], [.13], [-.2]), preset in (:sampler, :prior, :likelihood)
        @test isequal(Base.invokelatest(prepare_query(built, bound, preset), u),
            Base.invokelatest(prepare_query(original, control, preset), u))
    end
    parsed = DOC_NATIVE_BRM._RKEmittedProgram(
        [Meta.parse(sprint(Base.show_unquoted, d)) for d in documented.defs],
        Meta.parse(sprint(Base.show_unquoted, documented.main)), documented.bindings)
    replay = DOC_NATIVE_EXT._rk_translate_from_emitted(plan, parsed)
    @test [(d.path, d.markdown) for d in rkppl_documentation(replay)] ==
        [(d.path, d.markdown) for d in records]
    backend = RKBRMI(model)
    @test [(d.path, d.markdown) for d in rkppl_documentation(rk_bound_plan(backend))] ==
        [(d.path, d.markdown) for d in records]
    artifact = DOC_NATIVE_BRM.emit_rk_artifact(model; case_id="authored-native")
    @test [(d.path, d.markdown) for d in rkppl_documentation(rk_translate_artifact(artifact))] ==
        [(d.path, d.markdown) for d in records]
end

@testset "Plate-local BRM prose follows explicit emitted names" begin
    source = quote
        "Global slope."
        theta ~ Normal(0, 1)
        @plate for i in eachindex(x)
            "Cell mean."
            mean_i = theta*x[i]
            "Cell output."
            expected[i] = mean_i
            "Cell response."
            y[i] ~ Normal(mean_i, 1)
        end
    end
    data = (; x=[-.4, .2, .8], y=[.1, .3, .7])
    model = brm(source; mod=@__MODULE__)(data)
    artifact = DOC_NATIVE_BRM.emit_rk_artifact(model; case_id="authored-plate")
    control = DOC_NATIVE_BRM.emit_rk_artifact(
        brm(DOC_NATIVE_BRM._brm_strip_docs(source); mod=@__MODULE__)(data);
        case_id="plain-plate")
    @test DOC_NATIVE_BRM._brm_strip_docs(artifact.ast) == control.ast
    # BRM documents its own definitions in both (`@_rk_definition_doc`); only
    # the authored prose differs.
    @test DOC_NATIVE_BRM._brm_strip_docs(Expr(:block, artifact.defs...)) ==
        DOC_NATIVE_BRM._brm_strip_docs(Expr(:block, control.defs...))
    records = rkppl_documentation(rk_translate_artifact(artifact))
    @test Set(d.markdown for d in records) ==
        Set(["Global slope.", "Cell mean.", "Cell output.", "Cell response."])
    @test count(d -> d.markdown == "Cell mean.", records) == 1
end

@testset "Outer Julia documentation reaches reusable RKPPL definitions" begin
    declaration = :(theta ~ Normal(0, 1))
    local_doc = BRMDocumentation((:theta,), :theta, "Component prior.",
        declaration, :authored_component, 11)
    definition = :(piece() = begin $declaration; return theta; end)
    definition.args[2] = DOC_NATIVE_BRM._rk_documentation_block(
        definition.args[2], (local_doc,))
    header = BRMDocumentation((), :piece, "Reusable component.",
        definition, :authored_component, 9)
    documented = DOC_NATIVE_BRM._brm_documented_statement(definition, (header,))
    main = :(begin q ~ piece(); y .~ Normal.(q, 1); end)
    program = DOC_NATIVE_BRM._RKEmittedProgram([documented], main)
    model = DOC_NATIVE_EXT._rk_captured_model(DOC_NATIVE_EXT._RKProgram(program))
    data = (; y=[.1, .3])
    bound = bind_data(lower_rkppl(model, data; conditioned=(:y,)), data)
    records = rkppl_documentation(bound)
    @test any(d -> d.path == (:q,) && d.markdown == "Reusable component.", records)
    @test any(d -> d.path == (:q, :theta) && d.markdown == "Component prior.", records)
    @test any(d -> d.definition == :piece && d.origin == (:theta,), records)
    @test any(d -> d.file == :authored_component && d.line == 11, records)
end

module DocNativeMembers
using BayesianRegressionModels, Distributions
"A record's level."
@brm function documented(entry)
    bias ~ Normal(0, 1)
    if entry.scaled
        value = bias .* entry.level
    else
        value = bias .+ entry.level
    end
    return (; value)
end
members(component) = brm(:(begin
    for entry in records
        channel[entry.id] ~ $component(entry)
    end
    y .~ Normal.(sum(channel.value), 1)
end); mod=@__MODULE__)
end

@testset "A keyed collection's members keep their component's docstring" begin
    record(id, scaled) = (; id, scaled, level=0.4)
    data = (; records=[record(:a, true), record(:b, false)], y=[.1, .3])
    model = DocNativeMembers.members(:documented)(data)
    rk = RKBRMI(model)
    # One definition for each branch some record takes.
    members = filter(DOC_NATIVE_BRM._rk_emit_ast(rk.plan).defs) do definition
        occursin("_member_", String(DOC_NATIVE_BRM._rk_source_definition(definition).name))
    end
    @test length(members) == 2
    @test all(d -> DOC_NATIVE_BRM._brm_is_doc(d) && d.args[3] == "A record's level.", members)
    @test count(d -> d.markdown == "A record's level.", brm_documentation(model)) == 2
    # A docstring is not part of what a stored fit or checkpoint is compared by:
    # the same component without one, as earlier versions emitted it.
    component = DocNativeMembers.documented
    bare = DOC_NATIVE_BRM._brm_component(DOC_NATIVE_BRM._brm_undoc(component.source), component.scope)
    Core.eval(DocNativeMembers, :(documented = $bare))
    older = RKBRMI(DocNativeMembers.members(:documented)(data))
    @test !any(DOC_NATIVE_BRM._brm_is_doc, filter(DOC_NATIVE_BRM._rk_emit_ast(older.plan).defs) do definition
        occursin("_member_", String(DOC_NATIVE_BRM._rk_source_definition(definition).name))
    end)
    @test DOC_NATIVE_BRM._brm_rk_binding_parts(older) == DOC_NATIVE_BRM._brm_rk_binding_parts(rk)
    @test rk_bound_data(RKBRMI(model, brm_fitted_state(older))) == rk_bound_data(rk)
end

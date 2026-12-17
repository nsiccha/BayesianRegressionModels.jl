using Test, BayesianRegressionModels, Distributions
using ReactiveKernels, ReactiveKernelsPPL

const BRM = BayesianRegressionModels

likelihood_query(backend) = prepare_query(backend.model, BRM.rk_bound_plan(backend), :likelihood)

@testset "assignment axes follow dependency order" begin
    data = (; x=[-0.8, 0.3, 1.2], y=[0.1, -0.2, 0.7])
    model = (@brm begin
        shift ~ Normal(0, 1)
        first_value = x .+ shift
        second_value = 2 * first_value
        y .~ Normal.(second_value, 1)
    end)(data)
    # Fragment composition can retain declarations in a different order from
    # their dependencies. Keep the resolved references, reverse the storage.
    names = reverse(keys(model.operations))
    reordered = BRMI(NamedTuple{names}(
        Tuple(getproperty(model.operations, name) for name in names)))
    prepared = BRM._brm_prepare_model(reordered)
    assignments = Dict(value.name => value for value in prepared.assignments)
    @test findfirst(==(:first_value), prepared.order) <
          findfirst(==(:second_value), prepared.order)
    first_reference = only(filter(value -> value isa BRM._BRMPreparedRef,
        assignments[:second_value].expression.args))
    @test first_reference.axis === :observation

    # The reordered model still evaluates in dependency order.
    rk = RKBRMI(reordered)
    shift = 0.25
    mean = 2 .* (data.x .+ shift)
    @test Base.invokelatest(likelihood_query(rk), [shift]) ≈
          sum(logpdf.(Normal.(mean, 1), data.y))
end

@testset "response assignments keep their own row axes through replay" begin
    data = (; x=[-0.5, 0.8], z=[-1.0, 0.2, 0.7, 1.4],
        y_a=[0.1, -0.2], y_b=[0.4, -0.3, 0.6, 1.1])
    builder = @brm begin
        shift ~ Normal(0, 1)
        mean_a = x .+ shift
        mean_b = 2 * z .- shift
        y_a .~ Normal.(mean_a, 1)
        y_b .~ Normal.(mean_b, 1)
    end
    backend = RKBRMI(builder(data))
    shift = 0.3
    held_out = (; x=[-0.9, 0.1, 1.0], z=[0.6],
        y_a=[0.2, 0.4, -0.1], y_b=[0.5])
    for (model, rows) in ((backend, data), (reprocess(backend, held_out), held_out))
        expected_a = logpdf.(Normal.(rows.x .+ shift, 1), rows.y_a)
        expected_b = logpdf.(Normal.(2 .* rows.z .- shift, 1), rows.y_b)
        @test model.model.layout.total == 1
        @test Base.invokelatest(likelihood_query(model), [shift]) ≈
              sum(expected_a) + sum(expected_b)
    end
end

@testset "a data assignment reads an omitted response" begin
    rows = (; subject=[1, 1, 2, 2, 3, 3], x=[0., 0.2, 0.4, 0.6, 0.8, 1.],
        y=[0., 1., 0., 1., 0., 1.])
    builder = @brm begin
        mu ~ 1 + x + (1 | subject)
        difference = y .- x
        y .~ Normal.(mu, 1)
    end
    fit = RKBRMI(builder(rows))
    state = brm_fitted_state(fit)
    u = collect(range(-0.6, 0.8; length=fit.model.layout.total))
    function predictions(model)
        bound = rk_bound_data(model)
        query = ReactiveKernels.prepare(model.model.spec;
            have=(:unconstrained, keys(bound)...), want=(:mu, :ranef_mu_subject), bound)
        Base.invokelatest(query, u)
    end
    # Compare both the original rows and a different prediction design to
    # the corresponding replay with responses.
    for data in (rows, (; subject=[3, 1, 3], x=[0.1, 0.3, 0.9], y=[4., 3., 2.]))
        design = (; data.subject, data.x)
        control = reprocess(fit, data)
        expected = predictions(control)
        for replay in (reprocess(fit, design), RKBRMI(builder(design), state))
            @test BRM._rk_layout_coordinate_names(replay) == state.coordinates
            program = BRM._rk_retained_program(replay)
            @test BRM._rk_replay_statements(program, replay.plan) == state.program
            @test !haskey(BRM._rk_source_data_columns(replay, program), :y)
            @test predictions(replay) == expected
            err = try
                likelihood_query(replay)
                nothing
            catch e
                e
            end
            @test err isa ReactiveKernelsPPL.ContractValidationError
            @test occursin("`y`", sprint(showerror, err))
            @test Base.invokelatest(likelihood_query(reprocess(replay, data)), u) ≈
                  Base.invokelatest(likelihood_query(control), u)
        end
    end

    # A second predictor really needs the column while building its design.
    required = @brm begin
        difference = y .- x
        mu ~ 1 + x + (1 | subject)
        eta ~ 1 + difference
        y .~ Normal.(mu, 1)
        z .~ Normal.(eta, 1)
    end
    data = merge(rows, (; z=copy(rows.x)))
    design = (; data.subject, data.x, data.z)
    fit = RKBRMI(required(data))
    state = brm_fitted_state(fit)
    @test_throws "omits response `y`" reprocess(fit, design)
    @test_throws "omits response `y`" RKBRMI(required(design), state)
end

@testset "replay keeps column, scalar and model assignments distinct" begin
    data = (; x=[-0.7, 0.1, 0.8], y=[0.1, 0.5, 0.4])
    design = (; data.x)
    # A reduction stays a scalar model value. The column that reads it is
    # data. The read below the likelihood already referred to the model's y.
    builder = @brm begin
        mu ~ 1 + x
        q = exp.(mu)
        total = sum(y)
        difference = y .- total
        squared = difference .* difference
        y .~ Normal.(mu, 1)
        residual = y .- x
    end
    fit = RKBRMI(builder(data))
    state = brm_fitted_state(fit)
    # The program keeps the entire chain. RKPPL reports which definitions
    # are unused by the likelihood, and the saved types drive replay without y.
    roles = authored_roles(rk_bound_plan(fit))
    @test issubset((:difference, :squared), roles.unreached)
    @test state.fits[(:data_assignment, :total)] === :scalar
    @test state.fits[(:data_assignment, :difference)] === eltype(data.y)
    @test state.fits[(:data_assignment, :squared)] === eltype(data.y)
    @test !haskey(state.fits, (:data_assignment, :residual))

    rows = (; x=[0.1, -0.2], y=[4.0, 9.0])
    u = zeros(fit.model.layout.total, 1)
    for replay in (reprocess(fit, rows), RKBRMI(builder(rows), state))
        out = rk_draw_values(replay, u, (:total, :difference, :squared, :residual))
        difference = rows.y .- sum(rows.y)
        @test only(out.total) ≈ sum(rows.y)
        @test only(out.difference) ≈ difference
        @test only(out.squared) ≈ difference .^ 2
        @test only(out.residual) ≈ rows.y .- rows.x
    end
    for replay in (reprocess(fit, design), RKBRMI(builder(design), state))
        program = BRM._rk_retained_program(replay)
        @test BRM._rk_replay_statements(program, replay.plan) == state.program
        @test !haskey(BRM._rk_source_data_columns(replay, program), :y)
        @test BRM._rk_layout_coordinate_names(replay) == state.coordinates
    end
end

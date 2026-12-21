using Test
using BayesianRegressionModels
using StanBlocks
using Distributions

const BRM = BayesianRegressionModels

@testset "shared source program preserves typed calls and declaration dependencies" begin
    df = (; x=[-1.0, 0.0, 1.0], y=[0.1, -0.2, 0.3])
    brmi = (@brm begin
        location ~ Normal(0, 1)
        spread ~ LogNormal(location, 0.3)
        mean ~ 1 + x
        shifted = mean .+ location
        effect(mean, x) ~ Cauchy(0, 2)
        y .~ Normal.(shifted, spread)
    end)(df)
    program = BRM._brm_prepare_program(brmi)
    byname = Dict(op.name => op for op in program.operations)
    @test Set(keys(byname)) == Set(keys(brmi.operations))
    @test byname[:location].role === :parameter
    @test byname[:mean].role === :predictor
    @test byname[:shifted].role === :assignment
    @test byname[:y].role === :observation
    @test byname[:spread].dependencies == (:location,)
    @test Set(byname[:y].dependencies) == Set((:shifted, :spread))
    positions = Dict(name => i for (i, name) in pairs(program.order))
    @test positions[:location] < positions[:spread] < positions[:y]
    @test positions[:mean] < positions[:shifted] < positions[:y]
    @test program.context.data[:x] == df.x
    @test program.context.target_obs[:mean] === :y
    @test getf(last(getargs(byname[:spread].expression))) === LogNormal

    model = BRM._brm_prepare_model(brmi; program)
    @test Tuple(node.name for node in model.parameters) == (:location, :spread)
    @test Tuple(node.name for node in model.predictors) == (:mean,)
    @test Tuple(node.name for node in model.assignments) == (:shifted,)
    @test Tuple(node.name for node in model.observations) == (:y,)
    @test only(model.predictors).expression === last(getargs(byname[:mean].expression))
    @test only(model.observations).distribution.args[1].axis === :observation
    @test only(model.observations).distribution.args[2].axis === :scalar
end

@testset "broadcast laws keep scalar data shared through assignments" begin
    for (s, axis) in ((0.25, :scalar), ([0.25, 0.5, 0.75], :observation))
        data = (; s, y=[0.1, 0.4, 0.6])
        model = @brm data begin
            width = 2 * s
            y .~ Normal.(s, width)
        end
        prepared = BRM._brm_prepare_model(model)
        location, scale = only(prepared.observations).distribution.args
        free = BRM.NamedColumn(:s, BRM.DataColumn(s))
        @test BRM._brm_prepare_expr(free).axis === axis
        @test location.axis === axis
        @test scale.axis === axis
        @test BRM._brm_eval_prepared_expr(location, data, 2) == (s isa Number ? s : s[2])
    end
end

@testset "preparation types are shared across declaration and predictor widths" begin
    data = (; x=[-1.0, 0.0, 1.0], y=[0.1, -0.2, 0.3])
    narrow = (@brm begin
        mu ~ 1
        y .~ Normal.(mu, 1)
    end)(data)
    wide = (@brm begin
        mu ~ 1 + x
        sigma ~ Exponential(1)
        y .~ Normal.(mu, sigma)
    end)(data)
    a, b = BRM._brm_prepare_program(narrow), BRM._brm_prepare_program(wide)
    @test length(a.operations) < length(b.operations)
    @test typeof(a) === typeof(b)
    @test typeof(a.operations) === typeof(b.operations)
    @test typeof(a.order) === typeof(b.order)
    d1 = BRM._brm_prepare_predictor_geometry(narrow, a.context, :mu).design
    d2 = BRM._brm_prepare_predictor_geometry(wide, b.context, :mu).design
    @test typeof(d1) === typeof(d2)
    @test d1.matrix == ones(3, 1)
    @test d2.matrix == hcat(ones(3), data.x)
end

@testset "wide programs propagate the response axis back through assignments" begin
    data = (; y=[0.1, 0.2])
    model = @brm data begin
        mu ~ 1
        shifted = mu .+ 0.25
        doubled = 2 .* shifted
        y .~ Normal.(doubled, 1)
    end
    # Pad the operation list without generating a huge formula. At this width
    # Julia 1.10 overflows inferring reverse(::NTuple{1518,Symbol}).
    entries = BRM._brm_operation_entries(model)
    for i in length(entries)+1:1518
        key = Symbol(:input_, i)
        push!(entries, key => BRM.NamedColumn(key, BRM.DataColumn(data.y)))
    end
    program = BRM._brm_prepare_program(BRMI((; entries...)))
    @test program.order isa Vector{Symbol}
    @test length(program.order) == 1518
    @test program.context.target_obs[:mu] === :y
end

@testset "unweighted matrix observations bypass vector weight validation" begin
    counts = [2 1 0; 0 2 1; 1 0 2]
    expected_counts = copy(counts)
    totals = vec(sum(counts; dims=2))
    probabilities = [0.5, 0.3, 0.2]
    brmi = (@brm begin
        counts ~ Multinomial(totals, probabilities)
    end)((; counts, totals, probabilities))

    prepared = BRM._brm_prepare_model(brmi)
    @test only(prepared.observations).response == expected_counts
    @test isnothing(only(prepared.observations).weight)
    emitted = SBBRMI(brmi; mod=@__MODULE__)
    @test occursin("multinomial", lowercase(StanBlocks.stan_code(emitted)))

    weighted_vector = (@brm begin
        y .~ weighted.(Normal(0, 1), aweights(w))
    end)((; y=zeros(3), w=ones(3)))
    weighted_rhs = last(getargs(parent(weighted_vector.operations.y)))
    @test_throws "must be a one-dimensional observation vector" BRM._brm_observation_weight_plan(
        weighted_rhs, :counts, expected_counts; prefix="test")
end

@testset "missing responses remain observations in the common graph" begin
    brmi = (@brm begin
        sigma ~ Exponential(1)
        mu ~ 1 + x
        mi(y) .~ Normal.(mu, sigma)
    end)((; x=[0., 1.], y=Union{Missing,Float64}[0.1, missing]))
    model = BRM._brm_prepare_model(brmi)
    @test only(operation for operation in model.program.operations
               if operation.name === :y).role === :observation
    @test Tuple(node.name for node in model.parameters) == (:sigma,)
    @test only(model.observations).missing_response.missing_indices == [2]
end

@testset "joint observations retain declaration and data identities" begin
    data = (; y1=[0.1, 0.2], y2=[0.3, 0.4])
    brmi = (@brm begin
        [y1, y2] ~ MvNormal([0.0, 0.0], [1.0, 1.0])
    end)(data)
    model = BRM._brm_prepare_model(brmi)
    observation = only(model.observations)
    declaration = only(op for op in model.program.operations
                       if op.role === :observation)
    @test observation.name === declaration.name
    @test observation.name !== BRM._brm_observation_name(observation.lhs)
    @test observation.response == [[0.1, 0.3], [0.2, 0.4]]
end

@testset "resolved prior dependencies order their owning sample sites" begin
    brmi = (@brm begin
        mu ~ 1 + x
        hyper ~ Normal(0, 1)
        y .~ Normal.(mu, 1)
    end)((; x=[-1.0, 0.0, 1.0], y=[0.1, 0.2, 0.3]))
    program = BRM._brm_prepare_program(brmi)
    prior = ExprColumn(Normal, brmi.operations.hyper, 1.0)
    prepared = BRM._brm_with_prior_dependencies(program, (:mu => (prior,),))
    @test findfirst(==(:hyper), prepared.order) < findfirst(==(:mu), prepared.order)
    @test prepared.context === program.context
    @test length(prepared.operations) == length(program.operations)
    self_prior = ExprColumn(Normal, brmi.operations.mu, 1.0)
    @test_throws "cyclic model declarations" BRM._brm_with_prior_dependencies(
        program, (:mu => (self_prior,),))
    @test BRM._brm_prior_value_dependencies(program, (:hyper,)) == (:hyper,)
    @test BRM._brm_prior_value_dependencies(program, (:x,)) == ()
    @test_throws "model-level prior references" BRM._brm_prior_value_dependencies(
        program, (:mu,))
    @test_throws "unknown model value" BRM._brm_prior_value_dependencies(
        program, (:absent,))
    refs = BRM._brm_operation_references!(Set{Symbol}(), Dict(:scale => (; prior)))
    @test refs == Set((:hyper,))
end

@testset "stable dependency order and cycle diagnostics" begin
    op(name, deps) = BRM._BRMPreparedOperation(name, :assignment, nothing, deps)
    @test BRM._brm_operation_order((op(:c, (:b,)), op(:a, ()), op(:b, (:a,)))) ==
          [:a, :b, :c]
    @test BRM._brm_operation_order((op(:a, ()), op(:b, ()))) == [:a, :b]
    @test_throws "cyclic model declarations" BRM._brm_operation_order((
        op(:a, (:b,)), op(:b, (:a,))))

    # A newly ready earlier declaration precedes an already ready later one.
    operations = [op(:a, (:b, :b)), op(:b, ()), op(:c, ())]
    original = copy(operations)
    @test BRM._brm_operation_order(operations) == [:b, :a, :c]
    @test operations == original
    @test BRM._brm_operation_order(BRM._BRMPreparedOperation[]) == Symbol[]
    @test_throws ErrorException("BRM preparation: cyclic model declarations: a, b, d") BRM._brm_operation_order((
        op(:a, (:b,)), op(:b, (:a,)), op(:c, ()), op(:d, (:a,))))
    @test_throws ErrorException("BRM preparation: cyclic model declarations: a") BRM._brm_operation_order((
        op(:a, (:missing,)), op(:b, ())))

    # Enumerate every directed graph on four distinct declarations. The first
    # valid permutation is an independent oracle for the stable source order.
    permutations = sort!([(a, b, c, d) for a in 1:4 for b in 1:4 for c in 1:4 for d in 1:4
                          if length(Set((a, b, c, d))) == 4])
    positions = [invperm(collect(p)) for p in permutations]
    edges = [(i, j) for i in 1:4 for j in 1:4 if i != j]
    names = (:a, :b, :c, :d)
    for mask in 0:(2^length(edges) - 1)
        selected = [edge for (k, edge) in enumerate(edges) if !iszero(mask & (1 << (k - 1)))]
        graph = [op(names[i], Tuple(names[j] for (reader, j) in selected if reader == i)) for i in 1:4]
        first_valid = findfirst(p -> all(p[j] < p[i] for (i, j) in selected), positions)
        if isnothing(first_valid)
            @test_throws "cyclic model declarations" BRM._brm_operation_order(graph)
        else
            @test BRM._brm_operation_order(graph) == [names[i] for i in permutations[first_valid]]
        end
    end

    names = [Symbol(:node_, i) for i in 1:4096]
    chain = [op(names[i], i == 1 ? () : (names[i - 1],)) for i in reverse(eachindex(names))]
    @test BRM._brm_operation_order(chain) == names
end

# test/vector_literals.jl — a list `[a, b]` in a model-scope value is Julia's:
# of two vectors it holds those two vectors. RKBRMI wrote it as `vcat.(a, b)`,
# one short vector per row, whenever an entry read a data column, so
# `reduce(vcat, [a, b])` interleaved the two and the density was another
# model's with no error.
#
# Model code means what Julia makes of it, and a backend that cannot run that
# meaning says so when the model is built (user decision
# `BayesianRegressionModels/decisions` 0qvzfus). RKBRMI runs every form here.
# Stan's `[a, b]` holds numbers, so SBBRMI refuses a list of arrays.
#
# The weights of a mixture are the one place where a list per row is meant, and
# there the law says so: `MixtureModel.(laws, vcat.(1 .- w, w))` has a list per
# row, and `MixtureModel(laws, [1 - w, w])` and `Ref([1 - w, w])` have one for
# all rows, whatever data `w` was computed from.
#
# Oracle: the same expressions in plain Julia, for the density and, by central
# differences, its gradient.
#
# Run: julia --startup-file=no --project=test test/vector_literals.jl

include(joinpath(@__DIR__, "rk_consumer_support.jl"))

# Columns and design matrix of three rows; `y6` is as long as two columns.
const LIST_DATA = (; x1=[1.0, 2.0, 0.5], x2=[-0.3, 0.7, 1.1], X=[1.0 -0.3; 2.0 0.7; 0.5 1.1],
    p=2, y2=[0.4, -0.6], y3=[0.4, -1.2, 2.5], y6=[0.1, -0.2, 0.3, 0.4, 0.8, -0.5])
const LIST_POINT = [0.3, -0.2]

# The response's log density and the standard normal one of both coordinates.
list_normal(mean, y) = sum(logpdf.(Normal.(mean, 1.0), y))
list_oracle(f) = u -> sum(logpdf.(Normal(), u)) + f(u)

function check_rk_list(build, oracle; data=LIST_DATA, u=LIST_POINT)
    backend, problem = consumer_problem(build(data))
    @test LogDensityProblems.dimension(problem) == length(u)
    check_consumer_point(problem, copy(u), list_oracle(oracle))
    backend
end
function check_stan_list(build, oracle, name; data=LIST_DATA, u=LIST_POINT)
    stan = consumer_stan(build(data), "vector_literals_" * name)
    @test BridgeStan.param_unc_num(stan.model) == length(u)
    value, gradient = BridgeStan.log_density_gradient(stan.model, u; propto=false)
    full = list_oracle(oracle)
    @test value ≈ full(u) atol=1e-10
    step = 1e-5
    @test gradient ≈ [(full(u .+ step .* (eachindex(u) .== j)) -
        full(u .- step .* (eachindex(u) .== j))) / 2step for j in eachindex(u)] atol=1e-7
end
list_refusal(f) = try
    f(); nothing
catch e
    e
end
function check_stan_refuses(build, list)
    e = list_refusal(() -> SBBRMI(build(LIST_DATA); mod=@__MODULE__))
    @test e isa ArgumentError
    @test occursin("`$list` is a list of whole arrays", sprint(showerror, e))
end
list_program(backend) = string(BRM._rk_emit_ast(backend.plan).main)

# The forms of the report: two vectors of the observations' length, joined.
joined_inline(d) = @brm d begin
    v[1:p] .~ Normal.(0.0, 1.0)
    f = reduce(vcat, [X[:, 1] .* v[1], X[:, 2] .* v[2]])
    y6 .~ Normal.(f, 1.0)
end
joined_named(d) = @brm d begin
    v[1:2] .~ Normal.(0.0, 1.0)
    a = x1 .* v[1]
    b = x2 .* v[2]
    f = reduce(vcat, [a, b])
    y6 .~ Normal.(f, 1.0)
end
stacked(d) = @brm d begin
    v[1:p] .~ Normal.(0.0, 1.0)
    M = stack([X[:, 1] .* v[1], X[:, 2] .* v[2]])
    f = vec(M)
    y6 .~ Normal.(f, 1.0)
end
joined_columns(d) = @brm d begin
    v[1:p] .~ Normal.(0.0, 1.0)
    M = reduce(hcat, [X[:, 1] .* v[1], X[:, 2] .* v[2]])
    f = vec(M)
    y6 .~ Normal.(f, 1.0)
end
summed(d) = @brm d begin
    v[1:p] .~ Normal.(0.0, 1.0)
    f = sum([X[:, 1] .* v[1], X[:, 2] .* v[2]])
    y3 .~ Normal.(f, 1.0)
end
concatenated(d) = @brm d begin
    v[1:p] .~ Normal.(0.0, 1.0)
    f = vcat(X[:, 1] .* v[1], X[:, 2] .* v[2])
    y6 .~ Normal.(f, 1.0)
end
comprehended(d) = @brm d begin
    v[1:p] .~ Normal.(0.0, 1.0)
    f = reduce(vcat, [X[:, j] .* v[j] for j in 1:p])
    y6 .~ Normal.(f, 1.0)
end
# Columns by name, a list kept as a value, a list of data alone and one of
# predictors; an intercept-only predictor has one value per row as well.
named_columns(d) = @brm d begin
    v[1:p] .~ Normal.(0.0, 1.0)
    y6 .~ Normal.(reduce(vcat, [x1 .* v[1], x2 .* v[2]]), 1.0)
end
kept(d) = @brm d begin
    v[1:p] .~ Normal.(0.0, 1.0)
    parts = [x1 .* v[1], x2 .* v[2]]
    f = parts[2] .- parts[1]
    y3 .~ Normal.(f, 1.0)
end
data_list(d) = @brm d begin
    v[1:p] .~ Normal.(0.0, 1.0)
    f = reduce(vcat, [x1, x2]) .* v[1] .+ v[2]
    y6 .~ Normal.(f, 1.0)
end
predictors(d) = @brm d begin
    a ~ 1
    b ~ 0 + x2
    effect(a, Intercept) ~ Normal(0, 1)
    effect(b, :) ~ Normal(0, 1)
    y3 .~ Normal.(a, 1.0)
    f = reduce(vcat, [a, b])
    y6 .~ Normal.(f, 1.0)
end

const LIST_JOINED = v -> list_normal(reduce(vcat, [LIST_DATA.X[:, 1] .* v[1], LIST_DATA.X[:, 2] .* v[2]]),
    LIST_DATA.y6)
const LIST_INLINE = "[X[:, 1] .* v[1], X[:, 2] .* v[2]]"

@stestset "a list of vectors holds the vectors" begin
    # Positive control: the list read entry by entry is another model.
    interleaved = v -> list_normal(reduce(vcat, vcat.(LIST_DATA.x1 .* v[1], LIST_DATA.x2 .* v[2])),
        LIST_DATA.y6)
    @test !isapprox(interleaved(LIST_POINT), LIST_JOINED(LIST_POINT); atol=0.1)
    for (build, list) in ((joined_inline, LIST_INLINE), (joined_named, "[a, b]"),
            (stacked, LIST_INLINE), (joined_columns, LIST_INLINE),
            (named_columns, "[x1 .* v[1], x2 .* v[2]]"))
        check_rk_list(build, LIST_JOINED)
        check_stan_refuses(build, list)
    end
    check_rk_list(summed, v -> list_normal(sum([LIST_DATA.x1 .* v[1], LIST_DATA.x2 .* v[2]]),
        LIST_DATA.y3))
    check_stan_refuses(summed, LIST_INLINE)
    check_rk_list(kept, v -> list_normal(LIST_DATA.x2 .* v[2] .- LIST_DATA.x1 .* v[1], LIST_DATA.y3))
    check_stan_refuses(kept, "[x1 .* v[1], x2 .* v[2]]")
    check_rk_list(data_list, v -> list_normal([LIST_DATA.x1; LIST_DATA.x2] .* v[1] .+ v[2],
        LIST_DATA.y6))
    check_stan_refuses(data_list, "[x1, x2]")
    check_rk_list(predictors, v -> list_normal(v[1], LIST_DATA.y3) +
        list_normal([fill(v[1], 3); LIST_DATA.x2 .* v[2]], LIST_DATA.y6))
    check_stan_refuses(predictors, "[a, b]")
end

@stestset "the same value without a list of vectors" begin
    check_rk_list(concatenated, LIST_JOINED)
    check_stan_list(concatenated, LIST_JOINED, "vcat")
    check_rk_list(comprehended, LIST_JOINED)
    e = list_refusal(() -> SBBRMI(comprehended(LIST_DATA); mod=@__MODULE__))
    @test occursin("comprehension or generator", sprint(showerror, e))
end

# Lists of numbers, also ones computed from a column, and a list per row.
numbers(d) = @brm d begin
    v[1:2] .~ Normal.(0.0, 1.0)
    s1 = sum(x1 .* v[1])
    s2 = sum(x2 .* v[2])
    f = [s1, s2]
    y2 .~ Normal.(f, 1.0)
end
entries(d) = @brm d begin
    v[1:2] .~ Normal.(0.0, 1.0)
    f = [x1[1] * v[1], x1[2] * v[2]]
    y2 .~ Normal.(f, 1.0)
end
per_row(d) = @brm d begin
    v[1:2] .~ Normal.(0.0, 1.0)
    f = sum.(vcat.(x1 .* v[1], x2 .* v[2]))
    y3 .~ Normal.(f, 1.0)
end
in_cell(d) = @brm d begin
    v[1:2] .~ Normal.(0.0, 1.0)
    @plate for i in eachindex(y3)
        m[i] = sum([x1[i] * v[1], x2[i] * v[2]])
        y3[i] ~ Normal(m[i], 1.0)
    end
end

@stestset "a list of numbers, and a list per row" begin
    by_row = v -> list_normal(LIST_DATA.x1 .* v[1] .+ LIST_DATA.x2 .* v[2], LIST_DATA.y3)
    for (name, build, oracle) in (
            ("numbers", numbers, v -> list_normal([sum(LIST_DATA.x1) * v[1],
                sum(LIST_DATA.x2) * v[2]], LIST_DATA.y2)),
            ("entries", entries, v -> list_normal(LIST_DATA.x1[1:2] .* v, LIST_DATA.y2)),
            ("in_cell", in_cell, by_row))
        check_rk_list(build, oracle)
        check_stan_list(build, oracle, name)
    end
    check_rk_list(per_row, by_row)
end

# A list of numbers written as a dotted law's argument: one law per entry, as
# Julia reads `Normal.([v[1], v[2]], 1.0)`. Each entry an expression of a
# declared value, not a law (todo `1cmb82u`).
law_entries(d) = @brm d begin
    v[1:2] .~ Normal.(0.0, 1.0)
    y2 .~ Normal.([v[1], v[2]], 1.0)
end
law_products(d) = @brm d begin
    v[1:2] .~ Normal.(0.0, 1.0)
    y2 .~ Normal.([v[1] * 2, v[2] * 3], 1.0)
end
law_number_first(d) = @brm d begin
    v[1:2] .~ Normal.(0.0, 1.0)
    y2 .~ Normal.([1.0, v[2] * 3], 1.0)
end

@stestset "a list of numbers as a dotted law's argument" begin
    for (name, build, list, oracle) in (
            ("law_entries", law_entries, "[v[1], v[2]]", v -> list_normal(v, LIST_DATA.y2)),
            ("law_products", law_products, "[v[1] * 2, v[2] * 3]",
                v -> list_normal([2 * v[1], 3 * v[2]], LIST_DATA.y2)),
            ("law_number_first", law_number_first, "[1.0, v[2] * 3]",
                v -> list_normal([1.0, 3 * v[2]], LIST_DATA.y2)))
        backend = check_rk_list(build, oracle)
        # The list stays the law's argument as written.
        @test occursin("Normal.($list, 1.0)", list_program(backend))
        check_stan_list(build, oracle, name)
    end
end

# A cell's list of two vectors: Julia's list holds them, and a list in Stan code
# holds numbers, so SBBRMI refuses it when it is built (todo `1jf65z7`).
in_cell_arrays(d) = @brm d begin
    v[1:2] .~ Normal.(0.0, 1.0)
    @plate for i in eachindex(y3)
        m[i] = sum(sum([x1 .* v[1], x2 .* v[2]])) * x1[i]
        y3[i] ~ Normal(m[i], 1.0)
    end
end

@stestset "a cell's list of arrays" begin
    check_rk_list(in_cell_arrays,
        v -> list_normal(sum(LIST_DATA.x1 .* v[1] .+ LIST_DATA.x2 .* v[2]) .* LIST_DATA.x1,
            LIST_DATA.y3))
    check_stan_refuses(in_cell_arrays, "[x1 .* v[1], x2 .* v[2]]")
end

# Weights: `w` is one number computed from a column, one value per row, or an
# intercept-only predictor, whose rows all hold the same number.
shared_weights(d) = @brm d begin
    v[1:2] .~ Normal.(0.0, 1.0)
    w = 1 / (1 + exp(-(v[1] + v[2] * sum(x1))))
    y3 .~ MixtureModel([Normal(0.0, 1.0), Normal(2.0, 1.0)], [1 - w, w])
end
shared_weights_ref(d) = @brm d begin
    v[1:2] .~ Normal.(0.0, 1.0)
    w = 1 / (1 + exp(-(v[1] + v[2] * sum(x1))))
    y3 .~ MixtureModel.(Ref([Normal(0.0, 1.0), Normal(2.0, 1.0)]), Ref([1 - w, w]))
end
shared_weights_named(d) = @brm d begin
    v[1:2] .~ Normal.(0.0, 1.0)
    w = 1 / (1 + exp(-(v[1] + v[2] * sum(x1))))
    probs = [1 - w, w]
    y3 .~ MixtureModel([Normal(0.0, 1.0), Normal(2.0, 1.0)], probs)
end
# The rows are the entries of a declared vector: no data column is read.
# `rk_mixture_weights.jl` checks rows computed from data columns.
row_weights_declared(d) = @brm d begin
    v[1:2] .~ Normal.(0.0, 1.0)
    w = exp.(v) ./ (1 .+ exp.(v))
    y2 .~ MixtureModel.(Ref([Normal(0.0, 1.0), Normal(2.0, 1.0)]), vcat.(1 .- w, w))
end
# Each row's list inside the law a limit of detection modifies.
row_weights_censored(d) = @brm d begin
    logit(w) ~ 1 + x1
    effect(w, :) ~ Normal(0, 1)
    y3c .~ censored.(MixtureModel.(Ref([Normal(0.0, 1.0), Normal(2.0, 1.0)]),
        vcat.(1 .- w, w)), lloq, nothing)
end
intercept_weights(d) = @brm d begin
    logit(w) ~ 1
    effect(w, Intercept) ~ Normal(0, 1)
    y3 .~ MixtureModel([Normal(0.0, 1.0), Normal(2.0, 1.0)], [1 - w, w])
end
intercept_row_weights(d) = @brm d begin
    logit(w) ~ 1
    effect(w, Intercept) ~ Normal(0, 1)
    y3 .~ MixtureModel.(Ref([Normal(0.0, 1.0), Normal(2.0, 1.0)]), vcat.(1 .- w, w))
end
# `sum(w)` needs the rows the shared weights do not have.
intercept_weights_and_rows(d) = @brm d begin
    logit(w) ~ 1
    effect(w, Intercept) ~ Normal(0, 1)
    s = sum(w)
    y3 .~ MixtureModel.(vcat.(Normal.(s, 1.0), Normal.(2.0, 1.0)), Ref([1 - w, w]))
end
intercept_weights_named(d) = @brm d begin
    logit(w) ~ 1
    effect(w, Intercept) ~ Normal(0, 1)
    s = sum(w)
    probs = [1 - w, w]
    y3 .~ MixtureModel.(vcat.(Normal.(s, 1.0), Normal.(2.0, 1.0)), Ref(probs))
end

@stestset "mixture weights: the law says whether the rows share them" begin
    mixture(w, y; first_mean=0.0) =
        logpdf(MixtureModel([Normal(first_mean, 1.0), Normal(2.0, 1.0)], [1 - w, w]), y)
    logistic = LogExpFunctions.logistic
    shared = v -> sum(mixture.(logistic(v[1] + v[2] * sum(LIST_DATA.x1)), LIST_DATA.y3))
    backend = check_rk_list(shared_weights, shared)
    # An undotted law and `Ref(weights)` in a dotted one are the same program.
    @test list_program(RKBRMI(shared_weights_ref(LIST_DATA))) == list_program(backend)
    for (name, build, oracle) in (
            ("shared_named", shared_weights_named, shared),
            ("rows_declared", row_weights_declared,
                v -> sum(mixture.(logistic.(v), LIST_DATA.y2))))
        check_rk_list(build, oracle)
        check_stan_list(build, oracle, name)
    end
    limited = merge(LIST_DATA, (; y3c=max.(LIST_DATA.y3, -1.0), lloq=fill(-1.0, 3)))
    censored_rows = v -> sum(logpdf(censored(MixtureModel([Normal(0.0, 1.0), Normal(2.0, 1.0)],
            [1 - w, w]), -1.0, nothing), y)
        for (w, y) in zip(logistic.(v[1] .+ v[2] .* limited.x1), limited.y3c))
    check_rk_list(row_weights_censored, censored_rows; data=limited)
    check_stan_list(row_weights_censored, censored_rows, "rows_censored"; data=limited)
    constant = v -> sum(mixture.(logistic(v[1]), LIST_DATA.y3))
    beside = v -> sum(mixture.(logistic(v[1]), LIST_DATA.y3; first_mean=3 * logistic(v[1])))
    for (name, build, oracle, stan) in (
            ("intercept", intercept_weights, constant, false),
            ("intercept_rows", intercept_row_weights, constant, false),
            ("intercept_beside", intercept_weights_and_rows, beside, true),
            ("intercept_named", intercept_weights_named, beside, false))
        check_rk_list(build, oracle; u=[0.3])
        stan && check_stan_list(build, oracle, name; u=[0.3])
    end
    # In Stan an intercept-only predictor is a vector, also in a named list.
    check_stan_refuses(intercept_weights_named, "[1 - w, w]")
end

# `brm_fitted_state(RKBRMI(build(LIST_DATA))).program` as released 0.3.0
# exported it, one string per statement.
const LISTS_0_3_0 = (;
    numbers=[
        "statement: v_prior_mean = 0.0",
        "statement: v_prior_scale = 1.0",
        "statement: v[1:2] .~ Normal.(v_prior_mean, v_prior_scale)",
        "statement: s1 = sum(x1 .* v[1])",
        "statement: s2 = sum(x2 .* v[2])",
        "statement: f = vcat.(s1, s2)",
        "statement: y2 .~ Normal.(f, 1.0)",
        "binding: Normal"],
    entries=[
        "statement: v_prior_mean = 0.0",
        "statement: v_prior_scale = 1.0",
        "statement: v[1:2] .~ Normal.(v_prior_mean, v_prior_scale)",
        "statement: f = vcat.(x1[1] .* v[1], x1[2] .* v[2])",
        "statement: y2 .~ Normal.(f, 1.0)",
        "binding: Normal"],
    joined_named=[
        "statement: v_prior_mean = 0.0",
        "statement: v_prior_scale = 1.0",
        "statement: v[1:2] .~ Normal.(v_prior_mean, v_prior_scale)",
        "statement: a = x1 .* v[1]",
        "statement: b = x2 .* v[2]",
        "statement: f = reduce(vcat, vcat.(a, b))",
        "statement: y6 .~ Normal.(f, 1.0)",
        "binding: reduce",
        "binding: Normal"])

@stestset "a fit saved by 0.3.0 replays where its list meant the same" begin
    saved(build, program) = let state = brm_fitted_state(RKBRMI(build(LIST_DATA)))
        BRM.BRMFittedState(map(name -> name === :program ? program : getfield(state, name),
            fieldnames(BRM.BRMFittedState))...), state
    end
    for (build, program) in ((numbers, LISTS_0_3_0.numbers), (entries, LISTS_0_3_0.entries))
        old, state = saved(build, program)
        @test any(statement -> occursin("f = vcat.(", statement), program)
        @test program != state.program
        replayed = RKBRMI(build(LIST_DATA), old)
        @test isequal(rk_bound_data(replayed), rk_bound_data(RKBRMI(build(LIST_DATA), state)))
        # Its re-export is this BRM's state.
        @test brm_fitted_state(replayed).program == state.program
        # The comparison is of the whole program.
        other = replace.(program, "Normal.(f, 1.0)" => "Normal.(f, 2.0)")
        @test other != program
        @test list_refusal(() -> RKBRMI(build(LIST_DATA), first(saved(build, other)))) isa BRMReplayError
    end
    # 0.3.0 interleaved the two vectors, so the fit is another model's.
    old, _ = saved(joined_named, LISTS_0_3_0.joined_named)
    e = list_refusal(() -> RKBRMI(joined_named(LIST_DATA), old))
    @test e isa BRMReplayError
    @test occursin("export the state again from the fit", e.message)
end

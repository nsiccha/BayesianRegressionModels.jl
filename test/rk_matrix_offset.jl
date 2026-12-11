# A matrix contracts a model vector onto a formula's rows, including when
# the product is written directly in offset(...).
include(joinpath(@__DIR__, "rk_consumer_support.jl"))
using Logging

const MATRIX_OFFSET_DATA = (; knot=[1, 2, 3],
    interp=[1.0 0 0; 0.5 0.5 0; 0 1 0; 0 0.5 0.5; 0 0 1],
    ramp=[0.0, 0.1, 0.3, 0.6, 0.9], y=[0.2, 0.1, 0.4, 0.0, -0.3])

const MATRIX_OFFSET_FORMS = (
    named=@brm(begin
        l0 ~ Normal(0.3, 0.1)
        lr ~ 0 + rw(knot)
        sd(:, rw(knot)) ~ Normal(0, 0.1)
        walk = l0 .+ interp * lr
        log_Rt ~ 0 + offset(walk) + ramp
        effect(log_Rt, ramp) ~ truncated(Normal(0, 0.4); upper=0)
        y ~ Normal(log_Rt, 1)
    end),
    inline=@brm(begin
        l0 ~ Normal(0.3, 0.1)
        lr ~ 0 + rw(knot)
        sd(:, rw(knot)) ~ Normal(0, 0.1)
        log_Rt ~ 0 + offset(l0) + offset(interp * lr) + ramp
        effect(log_Rt, ramp) ~ truncated(Normal(0, 0.4); upper=0)
        y ~ Normal(log_Rt, 1)
    end),
    composed=@brm(begin
        l0 ~ Normal(0.3, 0.1)
        lr ~ 0 + rw(knot)
        sd(:, rw(knot)) ~ Normal(0, 0.1)
        log_Rt ~ 0 + offset(l0 .+ interp * lr) + ramp
        effect(log_Rt, ramp) ~ truncated(Normal(0, 0.4); upper=0)
        y ~ Normal(log_Rt, 1)
    end),
)

# The consumer's working formulation: the same coefficient is addressed on
# a separate predictor and added outside the formula.
const MATRIX_OFFSET_TWIN = @brm begin
    l0 ~ Normal(0.3, 0.1)
    lr ~ 0 + rw(knot)
    sd(:, rw(knot)) ~ Normal(0, 0.1)
    shift ~ 0 + ramp
    effect(shift, ramp) ~ truncated(Normal(0, 0.4); upper=0)
    log_Rt = l0 .+ interp * lr .+ shift
    y ~ Normal(log_Rt, 1)
end

@stestset "interpolated walk offsets equal the separate-predictor formulation" begin
    data = MATRIX_OFFSET_DATA
    saved = deepcopy(data)
    twin = RKBRMI(MATRIX_OFFSET_TWIN(data))
    twin_names = coordinate_names(twin.model.layout)
    for (name, builder) in pairs(MATRIX_OFFSET_FORMS)
        @testset "$name" begin
            rk = check_rk_source_roundtrip(RKBRMI(builder(data)))
            @test popcoefnames(parent(rk), :log_Rt) == [:ramp]
            names = coordinate_names(rk.model.layout)
            @test length(names) == length(twin_names) == 5
            permutation = [coordinate(twin_names,
                Symbol(replace(string(n), "pop_log_Rt" => "pop_shift"))) for n in names]
            @test sort(permutation) == collect(eachindex(names))
            let backend=rk, reference=twin, rows=data
                problem = rk_logdensity_problem(backend; ad_backend=AutoEnzyme(; mode=Enzyme.Reverse))
                reference_problem = rk_logdensity_problem(reference; ad_backend=AutoEnzyme(; mode=Enzyme.Reverse))
                for u in (zeros(5), [-0.5, 0.2, 0.4, -0.3, -0.7])
                    reference_u = similar(u)
                    reference_u[permutation] = u
                    value, gradient = LogDensityProblems.logdensity_and_gradient(problem, u)
                    rv, rg = LogDensityProblems.logdensity_and_gradient(reference_problem, reference_u)
                    @test value ≈ rv atol=1e-10
                    @test gradient ≈ rg[permutation] atol=1e-9
                    values = map(only, rk_draw_values(backend, reshape(u, :, 1), (:l0, :lr, :log_Rt)))
                    beta = -exp(u[coordinate(names, Symbol("pop_log_Rt.beta_pop.1"))])
                    @test values.log_Rt ≈ values.l0 .+ rows.interp * values.lr .+ beta .* rows.ramp
                end
            end
        end
    end
    @test isequal(data, saved)
end

@stestset "matrix offsets of a declared vector have an independent density" begin
    data = (; K=2, X=[1.0 0.2; 0.3 0.8; -0.4 0.7], y=[0.2, -0.1, 0.4])
    builder = @brm begin
        b[1:K] .~ Normal.(0, 1)
        a ~ Normal(0, 1)
        mu ~ 0 + offset(a .+ X * exp.(b))
        y ~ Normal(mu, 1)
    end
    rk, problem = consumer_problem(builder(data))
    names = coordinate_names(rk.model.layout)
    ia = coordinate(names, :a)
    ib = [coordinate(names, Symbol("b.$j")) for j in 1:2]
    oracle(u, rows=data) = logpdf(Normal(), u[ia]) + sum(logpdf.(Normal(), u[ib])) +
        sum(logpdf.(Normal.(u[ia] .+ rows.X * exp.(u[ib]), 1), rows.y))
    stan = consumer_stan(builder(data), "rk-matrix-offset")
    mapping = [:a => "a"; [Symbol("b.$j") => "b.$j" for j in 1:2]]
    for u in (zeros(3), [0.2, -0.3, 0.1])
        check_consumer_point(problem, u, oracle)
        check_consumer_stan(problem, stan, mapping, rk, u)
    end
    @test isempty(popcoefnames(parent(rk), :mu))

    # An offset supplies one value per predictor row, never an entire matrix.
    # Bare `*` is Julia's matrix product for a fresh square design too (up to
    # BRM 0.2.550 it scaled rows there, giving a matrix, and the build says
    # so); explicit row scaling stays distinct from contraction.
    square = merge(data, (; X=[1.0 0.2; 0.3 0.8], y=[0.2, -0.1]))
    # A fitted contraction stays a contraction when the new design is square.
    # Use declared coefficients here: random-walk terms themselves prohibit
    # frozen replay because their latent values belong to the training rows.
    replay = reprocess(rk, square)
    @test coordinate_names(replay.model.layout) == names
    replay_problem = rk_logdensity_problem(replay; ad_backend=AutoEnzyme(; mode=Enzyme.Reverse))
    for u in (zeros(3), [0.2, -0.3, 0.1])
        check_consumer_point(replay_problem, u, x -> oracle(x, square))
    end
    fresh_model = @test_logs (:warn, r"`X \* exp\.\(b\)` is Julia's matrix product of a 2 × 2 matrix") min_level=Logging.Warn builder(square)
    fresh, fresh_problem = consumer_problem(fresh_model)
    @test coordinate_names(fresh.model.layout) == names
    for u in (zeros(3), [0.2, -0.3, 0.1])
        check_consumer_point(fresh_problem, u, x -> oracle(x, square))
    end
    dotted = @brm begin
        b[1:K] .~ Normal.(0, 1)
        mu ~ 0 + offset(X .* b)
        y ~ Normal(mu, 1)
    end
    @test_throws "neither a scalar nor a value on data rows" RKBRMI(dotted(data))
end

@stestset "matrix offset rows must match the predictor" begin
    data = merge(MATRIX_OFFSET_DATA, (; interp=MATRIX_OFFSET_DATA.interp[1:4, :]))
    for builder in values(MATRIX_OFFSET_FORMS)
        @test_throws "4 rows, but the predictor has 5 rows" RKBRMI(builder(data))
    end
end

# Whole-value scalar reductions need no row axis for their operator input.
include(joinpath(@__DIR__, "rk_consumer_support.jl"))
using Statistics

const REDUCTION_OFFSET_DATA = (; knot=[1, 2, 3],
    interp=[1.0 0 0; 0.5 0.5 0; 0 1 0; 0 0.5 0.5; 0 0 1],
    ramp=[0.0, 0.1, 0.3, 0.6, 0.9], y=[0.2, 0.1, 0.4, 0.0, -0.3],
    D=7, lags=collect(1.0:6.0), w=fill(1 / 6, 6))

const REDUCTION_OFFSET_SHARED = @brm begin
    g_mean ~ truncated(Normal(5, 1); lower=1)
    r ~ LogNormal(log(0.06), 0.3)
    pmf = censored_pmf(Gamma(g_mean, 1.0); D=D, drop_zero=true)
    l0 = -log(sum(pmf .* exp.(-r .* lags)))
    lr ~ 0 + rw(knot)
    sd(:, rw(knot)) ~ Normal(0, 0.1)
end
const REDUCTION_OFFSET_FORMS = (
    named=@brm(begin
        walk = l0 .+ interp * lr
        log_Rt ~ 0 + offset(walk) + ramp
        effect(log_Rt, ramp) ~ truncated(Normal(0, 0.4); upper=0)
        y .~ Normal.(log_Rt, 1)
    end),
    inline=@brm(begin
        log_Rt ~ 0 + offset(-log(sum(pmf .* exp.(-r .* lags))) .+ interp * lr) + ramp
        effect(log_Rt, ramp) ~ truncated(Normal(0, 0.4); upper=0)
        y .~ Normal.(log_Rt, 1)
    end),
    twin=@brm(begin
        shift ~ 0 + ramp
        effect(shift, ramp) ~ truncated(Normal(0, 0.4); upper=0)
        log_Rt = l0 .+ interp * lr .+ shift
        y .~ Normal.(log_Rt, 1)
    end),
)

@stestset "operator-derived scalar levels preserve matrix offsets and bounded coefficients" begin
    data = REDUCTION_OFFSET_DATA
    saved = deepcopy(data)
    twin, reference = consumer_problem(merge(REDUCTION_OFFSET_SHARED, REDUCTION_OFFSET_FORMS.twin)(data))
    reference_names = coordinate_names(twin.model.layout)
    for form in (:named, :inline)
        builder = merge(REDUCTION_OFFSET_SHARED, REDUCTION_OFFSET_FORMS[form])
        rk, problem = consumer_problem(builder(data))
        names = coordinate_names(rk.model.layout)
        mapped = [n === Symbol("pop_log_Rt.beta_pop.1") ? Symbol("pop_shift.beta_pop.1") : n for n in names]
        permutation = [coordinate(reference_names, n) for n in mapped]
        @test length(names) == length(reference_names) == 6
        @test Set(mapped) == Set(reference_names)
        for u in (zeros(6), collect(range(-0.3, 0.4; length=6)))
            reference_u = similar(u)
            reference_u[permutation] = u
            value, gradient = LogDensityProblems.logdensity_and_gradient(problem, u)
            expected, expected_gradient = LogDensityProblems.logdensity_and_gradient(reference, reference_u)
            @test value ≈ expected atol=1e-10
            @test gradient ≈ expected_gradient[permutation] atol=1e-9
            values = map(only, rk_draw_values(rk, reshape(u, :, 1), (:pmf, :l0, :lr, :log_Rt)))
            @test length(values.pmf) == length(data.lags) == data.D - 1
            @test values.l0 ≈ -log(sum(values.pmf .* exp.(-exp(u[coordinate(names, :r)]) .* data.lags)))
            beta = -exp(u[coordinate(names, Symbol("pop_log_Rt.beta_pop.1"))])
            @test values.log_Rt ≈ values.l0 .+ data.interp * values.lr .+ beta .* data.ramp
        end
        point = brm_start(rk, (; log_Rt=(; ramp=-0.2)); base=zeros(6))
        @test point[coordinate(names, Symbol("pop_log_Rt.beta_pop.1"))] ≈ log(0.2)
    end
    @test isequal(data, saved)
end

offset_numeric_operator(a, w; scale=2) = scale .* (a .+ w)
offset_vector_cells(a, w) = [a .+ w, 2 .* (a .+ w)]

function evaluate_offset(brmi)
    rk = RKBRMI(brmi)
    rk_draw_values(rk, zeros(rk.model.layout.total, 1), (:mu,))
end

@stestset "scalar reductions of opaque numeric vectors have normalized density and Reverse gradients" begin
    data = (; w=[-0.8, 0.1, 0.7, 1.2], x=[-0.2, 0.4, 0.9], y=[0.1, -0.3, 0.2])
    for reducer in (:sum, :mean, :std, :var, :minimum, :maximum, :length)
        builder = Core.eval(@__MODULE__, :(@brm begin
            a ~ Normal(0, 1)
            values = offset_numeric_operator(a, w; scale=2)
            level = $reducer(values)
            mu ~ 0 + offset(level) + x
            effect(mu, x) ~ Normal(0, 1)
            y .~ Normal.(mu, 1)
        end))
        rk, problem = consumer_problem(builder(data))
        names = coordinate_names(rk.model.layout)
        ia = coordinate(names, :a)
        ib = coordinate(names, Symbol("pop_mu.beta_pop.1"))
        f = getfield(@__MODULE__, reducer)
        oracle(u) = logpdf(Normal(), u[ia]) + logpdf(Normal(), u[ib]) +
            sum(logpdf.(Normal.(f(offset_numeric_operator(u[ia], data.w)) .+ u[ib] .* data.x, 1), data.y))
        for u in ([0.2, -0.1], [-0.3, 0.4])
            check_consumer_point(problem, u, oracle)
        end
    end
end

@stestset "inline reductions keep whole operator calls and their data inputs" begin
    builder = @brm begin
        a ~ Normal(0, 1)
        mu ~ 0 + offset(sum(offset_numeric_operator(a, w; scale=2)))
        y .~ Normal.(mu, 1)
    end
    data = (; w=[0.1, 0.4, -0.2, 0.5], y=[-0.1, 0.2, 0.3])
    @test :w in brm_columns(builder)
    @test isempty(BRM._brm_kernel_lp_data_lengths(BRM._brm_operation(builder(data), :mu)))
    rk, problem = consumer_problem(builder(data))
    oracle(u) = logpdf(Normal(), only(u)) +
        sum(logpdf.(Normal(sum(offset_numeric_operator(only(u), data.w)), 1), data.y))
    check_consumer_point(problem, [0.2], oracle)
    replay = reprocess(rk, (; w=[0.2, -0.3], y=[0.1, 0.4]))
    @test only(rk_draw_values(replay, reshape([0.2], :, 1), (:mu,)).mu) ≈ 0.6
    replay_problem = rk_logdensity_problem(replay; ad_backend=AutoEnzyme(; mode=Enzyme.Reverse))
    replay_oracle(u) = logpdf(Normal(), only(u)) +
        sum(logpdf.(Normal(4only(u) - 0.2, 1), [0.1, 0.4]))
    check_consumer_point(replay_problem, [0.2], replay_oracle)
end

@stestset "only unreduced inputs determine the predictor row count" begin
    builder = @brm begin
        mu ~ 0 + x + offset(sum(w))
        y .~ Normal.(mu, 1)
    end
    data = (; x=[0.2, 0.5, 0.1], w=[0.1, 0.4, -0.2, 0.5], y=[-0.1, 0.2, 0.3])
    mu = BRM._brm_operation(builder(data), :mu)
    @test BRM._brm_kernel_lp_data_lengths(mu) == [(:x, 3)]
    short = merge(data, (; x=data.x[1:2]))
    for backend in (RKBRMI, SBBRMI)
        @test_throws "has 3 entries and the laws have 2" backend(builder(short))
    end
end

@brm function offset_reduced_component(w)
    a ~ Normal(0, 1)
    values = offset_numeric_operator(a, w; scale=2)
    level = sum(values)
    return level
end

@brm function offset_nested_component(w)
    inner ~ offset_reduced_component(w)
    return inner
end

@brm function offset_scalar_argument(level)
    value = level + 1
    return value
end

@brm function offset_reduced_fields(w)
    a ~ Normal(0, 1)
    values = offset_numeric_operator(a, w; scale=2)
    level = sum(values)
    return (; level, values)
end

@brm function offset_vector_reduced_component(w)
    a ~ Normal(0, 1)
    values = offset_vector_cells(a, w)
    level = sum(values)
    return level
end

@stestset "a component's scalar reduction is checked in its own scope" begin
    builder = @brm begin
        level ~ offset_reduced_component(w)
        mu ~ 0 + offset(level)
        y .~ Normal.(mu, 1)
    end
    data = (; w=[0.2, -0.4], y=[0.3, 0.1, -0.1])
    rk, problem = consumer_problem(builder(data))
    oracle(u) = logpdf(Normal(), only(u)) +
        sum(logpdf.(Normal(sum(offset_numeric_operator(only(u), data.w)), 1), data.y))
    check_consumer_point(problem, [0.3], oracle)
    nested = @brm begin
        level ~ offset_nested_component(w)
        mu ~ 0 + offset(level)
        y .~ Normal.(mu, 1)
    end
    _, nested_problem = consumer_problem(nested(data))
    check_consumer_point(nested_problem, [0.3], oracle)
    passed = @brm begin
        a ~ Normal(0, 1)
        values = offset_numeric_operator(a, w; scale=2)
        reduced = sum(values)
        level ~ offset_scalar_argument(reduced)
        mu ~ 0 + offset(level)
        y .~ Normal.(mu, 1)
    end
    _, passed_problem = consumer_problem(passed(data))
    passed_oracle(u) = logpdf(Normal(), only(u)) +
        sum(logpdf.(Normal(1 + sum(offset_numeric_operator(only(u), data.w)), 1), data.y))
    check_consumer_point(passed_problem, [0.3], passed_oracle)
    fields = @brm begin
        result ~ offset_reduced_fields(w)
        mu ~ 0 + offset(result.level)
        y .~ Normal.(mu, 1)
    end
    _, field_problem = consumer_problem(fields(data))
    check_consumer_point(field_problem, [0.3], oracle)
    invalid = @brm begin
        level ~ offset_vector_reduced_component(w)
        mu ~ 0 + offset(level)
        y .~ Normal.(mu, 1)
    end
    @test_throws "offset reduction must return one real scalar" evaluate_offset(invalid(data))
end

@stestset "inline reductions read plate cells before checking their scalar result" begin
    data = (; w=[0.1, 0.4, -0.2, 0.5], y=[-0.1, 0.2, 0.3])
    scalar = @brm begin
        a ~ Normal(0, 1)
        @plate for i in eachindex(w)
            value[i] = a + w[i]
        end
        mu ~ 0 + offset(sum(value))
        y .~ Normal.(mu, 1)
    end
    _, problem = consumer_problem(scalar(data))
    oracle(u) = logpdf(Normal(), only(u)) +
        sum(logpdf.(Normal(sum(only(u) .+ data.w), 1), data.y))
    check_consumer_point(problem, [0.2], oracle)
    vector = @brm begin
        a ~ Normal(0, 1)
        @plate for i in eachindex(w)
            value[i] = [a + w[i], 2 * (a + w[i])]
        end
        mu ~ 0 + offset(sum(value))
        y .~ Normal.(mu, 1)
    end
    @test_throws "offset reduction must return one real scalar" evaluate_offset(vector(data))
end

@stestset "vector-valued, dotted and dimensional reductions never become scalar offsets" begin
    data = (; w=[0.1, 0.5, 0.9], x=[0.0, 0.2, 0.6], y=[-0.1, 0.2, 0.3], index=[3, 1, 2])
    shared = @brm begin
        a ~ Normal(0, 1)
        cells = offset_vector_cells(a, w)
    end
    for expression in (:(sum(cells)), :(mean(cells)))
        reader = Core.eval(@__MODULE__, :(@brm begin
            level = $expression
            mu ~ 0 + offset(level) + x
            y .~ Normal.(mu, 1)
        end))
        @test_throws "offset reduction must return one real scalar" evaluate_offset(merge(shared, reader)(data))
    end
    for expression in (:(sum.(cells)), :(sum(cells; dims=1)), :(cells))
        reader = Core.eval(@__MODULE__, :(@brm begin
            level = $expression
            mu ~ 0 + offset(level) + x
            y .~ Normal.(mu, 1)
        end))
        @test_throws "neither a scalar nor a value on data rows" RKBRMI(merge(shared, reader)(data))
    end
    # A vector sum is still a valid model value. An explicit gather supplies
    # the row axis instead of asserting that the reduction was scalar.
    reader = @brm begin
        total = sum(cells)
        selected = total[index]
        mu ~ 0 + offset(selected)
        y .~ Normal.(mu, 1)
    end
    rk, problem = consumer_problem(merge(shared, reader)(data))
    oracle(u) = logpdf(Normal(), only(u)) +
        sum(logpdf.(Normal.(3 .* (only(u) .+ data.w[data.index]), 1), data.y))
    check_consumer_point(problem, [0.2], oracle)
    # Only the outer result must be scalar; the inner reduction may be a
    # vector. This must not install a scalar guard on that inner sum.
    nested = @brm begin
        level = sum(sum(cells))
        mu ~ 0 + offset(level)
        y .~ Normal.(mu, 1)
    end
    _, nested_problem = consumer_problem(merge(shared, nested)(data))
    nested_oracle(u) = logpdf(Normal(), only(u)) +
        sum(logpdf.(Normal(3sum(only(u) .+ data.w), 1), data.y))
    check_consumer_point(nested_problem, [0.2], nested_oracle)
end

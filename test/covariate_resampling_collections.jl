using Test, BayesianRegressionModels, StanBlocks, BridgeStan
include(joinpath(@__DIR__, "testset_filter.jl"))
const BRM = BayesianRegressionModels

@brm function sensor_curve(entry)
    level ~ 1 + standardize(entry.value)
    if entry.smooth
        trend ~ 0 + hsgp(entry.time; k=3, c=1.5, extrapolate=:clamp)
        length_scale(trend, hsgp(entry.time)) ~ Uniform(length_scale_floor, entry.span)
        result = sum(level) + sum(trend)
    else
        result = sum(level)
    end
    return result
end

const sensor_model = @brm begin
    location ~ Normal(0, 1)
    mi(x) .~ Normal.(location, 1)
    mu ~ 1 + x + (1 | unit)
    primary .~ Normal.(mu, 1)
    for entry in sensors
        readings[entry.id] ~ sensor_curve(entry)
    end
    y .~ Normal.(readings, 1)
end

const training = (; x=Union{Missing,Float64}[0.2, missing, 0.8], unit=[1, 2, 3],
    primary=[0.1, -0.3, 0.2], y=[0.4, -0.2, 0.1], sensors=[
        (; id=:a, smooth=true, time=[0., 1., 2.], value=[1., 2., 4.], span=5.),
        (; id=:b, smooth=true, time=[10., 12., 16.], value=[10., 20., 40.], span=20.),
        (; id=:c, smooth=false, time=[0., 1., 2.], value=[-1., 0., 1.], span=5.)])

function design(times)
    records = [merge(entry, (; time=copy(times),
        value=collect(range(50., 70.; length=length(times))))) for entry in training.sensors]
    merge(training, (; sensors=reverse(records)))
end

cells(sb) = Dict(e.raw_ref => e.const_ for e in values(sb.preproc) if e.kind === :collection_cells)

function check_member_data(actual, expected)
    a, b = cells(actual), cells(expected)
    @test keys(a) == keys(b)
    for key in keys(b)
        @test length(a[key].fits) == length(b[key].fits)
        for (got, want) in zip(a[key].fits, b[key].fits)
            @test got.data == want.data
        end
        # These stacked values are the actual inputs of the parent's Stan
        # program, so retaining only a fitted record is not sufficient.
        @test keys(a[key].prepared) == keys(b[key].prepared)
        for inner in keys(b[key].prepared)
            @test actual.data[a[key].prepared[inner]] == expected.data[b[key].prepared[inner]]
        end
    end
end

@stestset "fresh covariates preserve each record member's fitted preprocessing" begin
    original = deepcopy(training)
    fitted = SBBRMI(sensor_model(training); mod=@__MODULE__, total_groups=())
    before = deepcopy(BRM.stan_data(fitted))
    for rows in (training, design([0., 5., 10., 20.]), design([1., 1.]))
        input = deepcopy(rows)
        for groups in ((), (:unit,))
            ordinary = reprocess(fitted, rows; resample_groups=groups)
            fresh = reprocess(fitted, rows; resample_groups=groups, resample_covariates=[:x])
            check_member_data(fresh, ordinary)
            @test only(modeled_covariates(fresh)).resampled
            again = reprocess(fresh, training)
            check_member_data(again, reprocess(fitted, training; resample_groups=groups))
            @test StanBlocks.stanc_check(stan_code(fresh); warn_pedantic=false).ok
        end
        @test isequal(rows, input)
    end
    # Fresh-fit materialization still derives new constants; a covariate
    # population replay itself requires frozen constants.
    changed = design([0., 1., 2., 4.])
    refit = reprocess(fitted, changed; freeze_constants=false)
    @test any(a.data != b.data for key in keys(cells(fitted))
        for (a, b) in zip(cells(fitted)[key].fits, cells(refit)[key].fits))
    @test_throws "frozen observed training anchors" reprocess(fitted, changed;
        resample_covariates=[:x], freeze_constants=false)
    @test BRM.stan_data(fitted) == before
    @test isequal(training, original)
end

@stestset "a covariate replay constrains fitted smooth draws on a wider grid" begin
    fitted = SBBRMI(sensor_model(training); mod=@__MODULE__, total_groups=())
    rows = design([0., 5., 10., 20.])
    ordinary = reprocess(fitted, rows)
    replay = reprocess(fitted, rows; resample_covariates=[:x], resample_groups=[:unit])
    source = StanBlocks.stan_instantiate(ordinary.model)
    target = StanBlocks.stan_instantiate(replay.model)
    from = BridgeStan.param_unc_names(source.model)
    to = BridgeStan.param_unc_names(target.model)
    draws = permutedims(collect(range(-0.2, 0.3; length=length(from))))
    moved = transport_draws(fitted, replay, draws, from, to)
    @test length(to) < length(from)
    values = BridgeStan.param_constrain(target.model, vec(moved);
        include_tp=true, include_gq=true, rng=BridgeStan.StanRNG(target.model, 17))
    @test all(isfinite, values)
    reference = BridgeStan.param_constrain(source.model, vec(draws); include_tp=true)
    reference_names = BridgeStan.param_names(source.model; include_tp=true)
    replay_names = BridgeStan.param_names(target.model; include_tp=true, include_gq=true)
    # These members do not consume the redrawn parent covariate or effects.
    # Their predictions at the same fitted coordinates must stay identical.
    reference_index = brm_output_coordinates(brm_descriptor(ordinary), :readings, reference_names)
    replay_index = brm_output_coordinates(brm_descriptor(replay), :readings, replay_names)
    @test length(reference_index) == 3
    @test values[replay_index] ≈ reference[reference_index]
    for id in (:a, :b)
        fit_floor = brm_length_scale_floor(brm_descriptor(fitted), :trend;
            term=:hsgp_entry_time, submodel=(:readings, id))
        @test brm_length_scale_floor(brm_descriptor(replay), :trend;
            term=:hsgp_entry_time, submodel=(:readings, id)) == fit_floor
    end
end

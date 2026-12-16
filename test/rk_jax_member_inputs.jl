using Test, BayesianRegressionModels, ReactiveKernels, ReactiveKernelsPPL
using ReactiveKernelsDistributionKernels, Enzyme, ADTypes, LogDensityProblems
include("jax_module_driver.jl")

# A direct return of record.grid can use the raw grid input. Compute a
# calibration on the host so JAX needs the member's scoped data value.
function calibrate(grid)
    result = similar(grid)
    for i in eachindex(grid)
        result[i] = grid[i] + 0.125
    end
    result
end

# One member returns a data vector, the other a fitted vector. The parent
# reads both fields through the same observation.
@brm function sensor(record)
    bias ~ Normal(0.0, 1.0)
    if record.adjust
        pattern = record.grid .+ bias
    else
        pattern = calibrate(record.grid)
    end
    @observe i level member begin
        record.y[i] ~ Normal(member.pattern[record.take[i]] .+ member.bias .+ level, 1.0)
    end
    return (; bias, pattern)
end

# The timestamp survives on raw columns but can disappear from a scoped
# Python input. Replacing the dot alone cannot recover the correspondence.
const sensors = @brm begin
    for record in records
        optical_20250101120000_channels[record.id] ~ sensor(record)
    end
    @plate for i in eachindex(x)
        level[i] = 0.5 * x[i]
        observe(optical_20250101120000_channels, i, level[i])
    end
end

@testset "JAX inputs of a data-only member return on fit and replay" begin
    plain = (; id=:a, adjust=false, grid=[.7, -.1], take=[[1, 2], [2]], y=[[.1, .2], [.6]])
    adjusted = (; id=:b, adjust=true, grid=[.8, .2, .4], take=[[2], [1, 3]], y=[[.7], [-.2, .9]])
    changed = (; plain..., grid=[-.2, .9])
    fit = RKBRMI(sensors((; records=[plain, adjusted], x=[1.0, 2.0])))
    source = jax_source(fit.model, rk_bound_plan(fit))
    replay = reprocess(fit, (; records=[adjusted, changed], x=[1.0, 2.0]))
    bindings = (fit, replay)
    inputs = [rk_bound_data(rk, source) for rk in bindings]
    prepare = only(f for f in source.functions if f.name == "prepare_data")
    names = Tuple(Symbol(first(p)) for p in prepare.inputs)
    path = Symbol("optical_20250101120000_channels_member_0.pattern")
    field = only(Symbol(key) for (key, name) in ReactiveKernels.jax_data_inputs(source)
                 if name === path)
    @test field !== path
    for (rk, raw, record) in zip(bindings, inputs, (plain, changed))
        expected = [record.grid .+ 0.125]
        @test keys(raw) == names
        @test raw[field] == expected
        @test !haskey(raw, path)
        native = rk_bound_data(rk)
        @test native[path] == expected
        @test native[Symbol("optical_20250101120000_channels_member_0.component_result_pattern")] == expected
        @test !haskey(native, field)
    end
    if brm_jax_require_python()
        points = [[.35, -.4], [-.1, .2]]
        run = brm_jax_run(source, inputs, [points, points])
        @test run.module_constants["DATA"] == string.(collect(keys(first(inputs))))
        @test length(run.datasets) == length(bindings)
        for (rk, dataset) in zip(bindings, run.datasets)
            @test dataset["called"] == "by_name"
            @test length(dataset["points"]) == length(points)
            problem = rk_logdensity_problem(rk; ad_backend=AutoEnzyme(; mode=Enzyme.Reverse))
            for (u, p) in zip(points, dataset["points"])
                value, grad = LogDensityProblems.logdensity_and_gradient(problem, u)
                @test p["log_density"]["eager"] ≈ value atol=1e-12
                @test p["log_density"]["jit"] ≈ value atol=1e-12
                @test p["grad_eager"] ≈ grad atol=1e-10
                @test p["grad"] ≈ grad atol=1e-10
            end
        end
    end
end

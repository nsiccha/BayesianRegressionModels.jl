# test/rk_nested_column_calls.jl — a dotted call over two or more data
# columns, nested in a model value (`m = v[1] .* hypot.(loc, x)`), gives one
# number per row on RKBRMI. ReactiveKernelsPPL before 0.2.32 lost that row
# axis when it extracted the inner call and refused the model with "row-varying
# column loc outside a reduction" (todo 1097aah, RKPPL snag
# i-built-a-brm-mo-ef39a0a6). A call with one sampled argument is the control.
#
# Run: julia --project=test test/run.jl rk_nested_column_calls
include(joinpath(@__DIR__, "rk_consumer_support.jl"))

g3(a, b, c) = a + b * c

nested_hypot(d) = @brm d begin
    v[1:2] .~ Normal.(0.0, 1.0)
    m = v[1] .* hypot.(loc, x)
    y .~ Normal.(m, 0.5)
end
nested_generic(d) = @brm d begin
    v[1:2] .~ Normal.(0.0, 1.0)
    m = v[1] .* g3.(loc, scale, x)
    y .~ Normal.(m, 0.5)
end
nested_sampled(d) = @brm d begin
    v[1:2] .~ Normal.(0.0, 1.0)
    m = v[1] .* g3.(v[2], scale, x)
    y .~ Normal.(m, 0.5)
end

@stestset "nested dotted calls preserve rows and sampled arguments" begin
    d = (; loc=[0.3, 0.1, -0.2], scale=[1.0, 2.0, 0.5],
        x=[0.3, 1.0, 0.6], y=[0.4, 1.1, 0.2])
    for (name, build, row) in (
            ("hypot over two columns", nested_hypot,
                (v, i) -> hypot(d.loc[i], d.x[i])),
            ("generic call over three columns", nested_generic,
                (v, i) -> d.loc[i] + d.scale[i] * d.x[i]),
            ("generic call with a sampled argument", nested_sampled,
                (v, i) -> v[2] + d.scale[i] * d.x[i]))
        @testset "$name" begin
            _, problem = consumer_problem(build(d))
            @test LogDensityProblems.dimension(problem) == 2
            oracle = v -> sum(logpdf.(Normal(), v)) + sum(
                logpdf(Normal(v[1] * row(v, i), 0.5), d.y[i]) for i in eachindex(d.y))
            # The two points differ only in v[2], which only the sampled
            # control reads.
            for point in ([0.7, -0.4], [0.7, 0.2])
                check_consumer_point(problem, point, oracle)
            end
        end
    end
end

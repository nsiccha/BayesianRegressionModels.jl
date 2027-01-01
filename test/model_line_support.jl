# test/model_line_support.jl — single lines of a model against Julia's value, on both backends.
#
# For a test file that includes `rk_consumer_support.jl` first. Each line has a response of
# its own in one model, so that a hundred lines cost one compilation.

# A line of a model: its statements, whose `value` the response `y` observes, and what
# Julia gives for it with the data `d` and the parameter `a`.
line(value, julia, stmts...) = (; value, julia, stmts)
function model_of(lines, data)
    body = Any[:(a ~ Normal(0.0, 1.0))]
    for (j, l) in enumerate(lines)
        out, y = Symbol(:out_, j), Symbol(:y_, j)
        append!(body, l.stmts)
        push!(body, :($out = $(l.value) .+ eta), :($y .~ Normal.($out, 1.0)))
    end
    brm(Expr(:block, body...); mod=@__MODULE__)((; data...,
        (Symbol(:y_, j) => data.y for j in eachindex(lines))...))
end
julia_density(lines, d, a) = logpdf(Normal(), a) +
    sum(l -> sum(logpdf.(Normal.(l.julia(d, a) .+ d.eta, 1.0), d.y)), lines)
stan_density(lines, data, name) = let stan = build_stan(
        SBBRMI(model_of(lines, data); mod=@__MODULE__, total_groups=()), name).model
    a -> BridgeStan.log_density(stan, [a]; propto=false)
end
rk_density(lines, data, _name) = let rk = rk_logdensity_problem(RKBRMI(model_of(lines, data)); ad_backend=nothing)
    a -> LogDensityProblems.logdensity(rk, [a])
end
# All lines in one model. Only when it differs or stops, each one by itself.
function wrong_lines(density, lines, data, name)
    right(some) = try
        f = density(some, data, name)
        all(a -> isapprox(f(a), julia_density(some, data, a); atol=1e-9), (0.7, -0.4))
    catch err
        length(some) == 1 && @info "stopped" only(some).value exception=err
        false
    end
    right(lines) ? [] : [l.value for l in lines if !right([l])]
end

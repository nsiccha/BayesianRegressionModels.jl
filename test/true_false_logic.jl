# test/true_false_logic.jl — `&`, `|`, `xor` and `!` of true/false data in a Stan model.
#
# Stan has none of them for the numbers 0 and 1 that it holds for true/false values. SBBRMI
# writes arithmetic with the same values, and refuses numbers that are not true/false.
#
# Run: julia --startup-file=no --project=test test/true_false_logic.jl
include(joinpath(@__DIR__, "rk_consumer_support.jl"))
include(joinpath(@__DIR__, "model_line_support.jl"))

@brm function both_sum(v, m, n, a)
    out = a * sum(v[m .& n])
    return out
end
@brm function picked_sum(v, m, a)
    out = a * sum(v[m])
    return out
end

const LOGIC = (; eta=[1.0, 2.0, 0.5, -1.0], y=[0.3, -0.1, 0.2, 0.5], x=[1.0, 2.5, -0.7, 4.0],
    f=[true, false, true, true], g=[true, true, false, true], h=[false, true, true, true], on=true,
    k=[1, 2, 1, 2], limit=3, t=[[1.0, 3.0], [4.0, 1.0, 0.5], [2.0, 2.5], [3.0]],
    p=[[true, false], [true, true, false], [true, true], [true]],
    q=[[true, true], [false, true, true], [false, true], [true]], n=[1, 2, 3, 0])
const CELLS = Ref(0)
function cell(value, julia, before...)
    name = Symbol(:cell_, CELLS[] += 1)
    plate = :(@plate for i in eachindex(eta)
        $(before...)
        $name[i] = $value
    end)
    line(name, julia, plate)
end
# A line that reads the cells of a plate, `read(name)`, each of which holds `value`.
function cells(read, value, julia)
    name = Symbol(:cell_, CELLS[] += 1)
    plate = :(@plate for i in eachindex(eta)
        $name[i] = $value
    end)
    line(read(name), julia, plate)
end
const LOGIC_LINES = [
    line(:(a * sum(x[f .& g])), (d, a) -> a * sum(d.x[d.f .& d.g])),
    line(:(a * sum(x[f .| g])), (d, a) -> a * sum(d.x[d.f .| d.g])),
    line(:(a * sum(x[xor.(f, g)])), (d, a) -> a * sum(d.x[xor.(d.f, d.g)])),
    line(:(a * sum(x[.!f])), (d, a) -> a * sum(d.x[.!d.f])),
    line(:(a * sum(x[.!f .& g .& h])), (d, a) -> a * sum(d.x[.!d.f .& d.g .& d.h])),
    line(:(a * sum(x[f .& on])), (d, a) -> a * sum(d.x[d.f .& d.on])),
    line(:(a * sum(x[(x .> 0) .& g])), (d, a) -> a * sum(d.x[(d.x .> 0) .& d.g])),
    line(:(a * sum(x[named])), (d, a) -> a * sum(d.x[d.f .| d.h]), :(named = f .| h)),
    line(:(a .* (f .& g)), (d, a) -> a .* (d.f .& d.g)),
    line(:(a .* (.!f)), (d, a) -> a .* (.!d.f)),
    # Stan compares single numbers only.
    line(:(a * sum(x[x .> 0])), (d, a) -> a * sum(d.x[d.x .> 0])),
    line(:(a .* ((x .> a) .* (k .== 1))), (d, a) -> a .* (d.x .> a) .* (d.k .== 1)),
    line(:(a .* (limit .>= 3)), (d, a) -> a .* (d.limit .>= 3)),
    line(:three, (d, a) -> a * sum(d.x[d.k .!= 1]), :(three ~ picked_sum(x, k .!= 1, a))),
    line(:one, (d, a) -> a * sum(d.x[d.f .& d.g]), :(one ~ both_sum(x, f, g, a))),
    line(:two, (d, a) -> a * sum(d.x[d.f .| d.g]), :(two ~ picked_sum(x, f .| g, a))),
    cell(:(a * sum(x[f .& g])), (d, a) -> a * sum(d.x[d.f .& d.g])),
    cell(:(a * sum(x[(x .> eta[i]) .& g])), (d, a) -> [a * sum(d.x[(d.x .> e) .& d.g]) for e in d.eta]),
    cell(:(a * sum(x[x .> 0])), (d, a) -> a * sum(d.x[d.x .> 0])),
    cell(:(a * sum(x[f .& (k .== k[i])])), (d, a) -> [a * sum(d.x[d.f .& (d.k .== k)]) for k in d.k]),
    cell(:(a * sum(t[i][p[i] .& q[i]])), (d, a) -> [a * sum(t[p .& q]) for (t, p, q) in zip(d.t, d.p, d.q)]),
    cell(:(a * sum(t[i][xor.(p[i], q[i])])),
        (d, a) -> [a * sum(t[xor.(p, q)]) for (t, p, q) in zip(d.t, d.p, d.q)]),
    cell(:(a * (f[i] & g[i]) + 2a * (f[i] | g[i])), (d, a) -> a .* (d.f .& d.g) .+ 2a .* (d.f .| d.g)),
    cell(:(f[i] & !g[i] ? a : 2a), (d, a) -> ifelse.(d.f .& .!d.g, a, 2a)),
    cell(:(a * xor(f[i], g[i])), (d, a) -> a .* xor.(d.f, d.g)),
    cell(:(w + 0.0), (d, a) -> a * sum(d.x[d.f .& d.g]), :(w ~ both_sum(x, f, g, a))),
    cells(c -> :(sum($c[f .& g])), :(a * x[i]), (d, a) -> a * sum(d.x[d.f .& d.g])),
    cells(c -> :(sum($c[.!f]) + length($c[x .> 0])), :(a * x[i]),
        (d, a) -> a * sum(d.x[.!d.f]) + count(>(0), d.x)),
    cells(c -> :(sum($c[[true, false, false, true]])), :(a * x[i]), (d, a) -> a * (d.x[1] + d.x[4])),
    cells(c -> :(sum(reduce(vcat, $c[f .& g]))), :(a .* t[i]),
        (d, a) -> a * sum(sum, d.t[d.f .& d.g])),
    cells(c -> :(mean(reduce(vcat, $c[x .> 0]))), :(a .* t[i]),
        (d, a) -> a * mean(reduce(vcat, d.t[d.x .> 0]))),
]

@stestset "SBBRMI has Julia's value for &, |, xor and ! of true/false values" begin
    @test wrong_lines(stan_density, LOGIC_LINES, LOGIC, "true_false_logic") == []
    every = (; LOGIC..., f=fill(true, 4), g=fill(true, 4))
    @test wrong_lines(stan_density, LOGIC_LINES, every, "true_false_logic_all") == []
end

@stestset "SBBRMI refuses them for other whole numbers" begin
    for (refused, name) in ((line(:(a .* (n .& k)), nothing), "&"), (line(:(a .* (n .| 1)), nothing), "|"),
            (line(:(a .* xor.(n, k)), nothing), "xor"), (cell(:(a * (n[i] & k[i])), nothing), "&"))
        err = try
            SBBRMI(model_of([refused], LOGIC); mod=@__MODULE__, total_groups=())
        catch caught
            caught
        end
        @test occursin("Stan has no `$name` for numbers", sprint(showerror, err))
    end
end

# A prior of one number is written by rules of its own.
@stestset "SBBRMI reads them in a prior" begin
    for (location, julia) in ((:(sum(x[f .& g])), sum(LOGIC.x[LOGIC.f .& LOGIC.g])),
            (:(sum(x[.!h .| (x .> 2)])), sum(LOGIC.x[.!LOGIC.h .| (LOGIC.x .> 2)])))
        model = brm(quote
            b ~ Normal($location, 1.0)
            y .~ Normal.(b .+ eta, 1.0)
        end; mod=@__MODULE__)(LOGIC)
        stan = build_stan(SBBRMI(model; mod=@__MODULE__, total_groups=()), "true_false_logic_prior").model
        @test isapprox(BridgeStan.log_density(stan, [0.7]; propto=false), logpdf(Normal(julia, 1.0), 0.7) +
            sum(logpdf.(Normal.(0.7 .+ LOGIC.eta, 1.0), LOGIC.y)))
    end
end

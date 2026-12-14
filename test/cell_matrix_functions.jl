# test/cell_matrix_functions.jl — a `@plate` cell's matrix functions are Julia's.
#
# Run: julia --project=test test/cell_matrix_functions.jl   (no sampling)
#
# An undotted `exp(M)` or `M ^ 2` of a matrix is the matrix exponential or the
# matrix power, in a cell as in a model-scope value (user decision
# `BayesianRegressionModels:snag.rkbrmi-data-matr-1e10eb6b/decisions/2026-12-11T14-15-43-216-0qvzfus`).
# Stan's `exp` and `^` of a matrix work on each entry, so SBBRMI writes Stan's
# matrix function, or refuses the model where Stan has none. Before 0.3.13 it
# wrote the per-entry one, without a message.
include(joinpath(@__DIR__, "rk_consumer_support.jl"))
using LinearAlgebra

const CELL_DATA = (; A=[0.1 0.2; 0.3 0.4], B=[2.0 0.3; 0.1 1.5], v=[0.4, 0.9],
    w=[1.5, 0.5], k=[1, 2], y=[0.2, 0.5])
cell_code(model) = StanBlocks.stan_code(SBBRMI(model; mod=@__MODULE__))
function cell_refusal(build)
    try
        build()
        nothing
    catch err
        err isa ArgumentError || rethrow()
        sprint(showerror, err)
    end
end
# The model's log density at `a`, with `N(a)` the matrix its cells compute.
cell_density(a, N) = logpdf(Normal(), a) +
    sum(i -> logpdf(Normal(N(a, i)[1, 2], 1), CELL_DATA.y[i]), eachindex(CELL_DATA.y))

# One model per case: a cell that computes `N` and reads `N[1, 2]`.
const MATRIX_CELLS = (
    (; label="exp(M)", file="exponential", stan="matrix_exp(", N=(a, _) -> exp(a .* CELL_DATA.A),
        model=@brm(CELL_DATA, begin
            a ~ Normal(0, 1)
            @plate for i in eachindex(y)
                M = a .* A
                N = exp(M)
                y[i] ~ Normal(N[1, 2], 1)
            end
        end)),
    (; label="exp.(M)", file="dotted", stan=" exp(", N=(a, _) -> exp.(a .* CELL_DATA.A),
        model=@brm(CELL_DATA, begin
            a ~ Normal(0, 1)
            @plate for i in eachindex(y)
                M = a .* A
                N = exp.(M)
                y[i] ~ Normal(N[1, 2], 1)
            end
        end)),
    (; label="M ^ 2", file="power", stan="matrix_power(", N=(a, _) -> (a .* CELL_DATA.A) ^ 2,
        model=@brm(CELL_DATA, begin
            a ~ Normal(0, 1)
            @plate for i in eachindex(y)
                M = a .* A
                N = M ^ 2
                y[i] ~ Normal(N[1, 2], 1)
            end
        end)),
    (; label="a power read per cell", file="power_column", stan="matrix_power(",
        N=(a, i) -> (a .* CELL_DATA.A) ^ CELL_DATA.k[i],
        model=@brm(CELL_DATA, begin
            a ~ Normal(0, 1)
            @plate for i in eachindex(y)
                N = (a .* A) ^ k[i]
                y[i] ~ Normal(N[1, 2], 1)
            end
        end)),
    (; label="nested calls", file="nested", stan="matrix_exp(",
        N=(a, _) -> exp((a .* CELL_DATA.A) ^ 2 * CELL_DATA.B),
        model=@brm(CELL_DATA, begin
            a ~ Normal(0, 1)
            @plate for i in eachindex(y)
                N = exp((a .* A) ^ 2 * B)
                y[i] ~ Normal(N[1, 2], 1)
            end
        end)),
)

@stestset "SBBRMI gives a cell's matrix function its value in Julia" begin
    for case in MATRIX_CELLS
        @testset "$(case.label)" begin
            @test occursin(case.stan, cell_code(case.model))
            problem = consumer_stan(case.model, "cell_matrix_" * case.file)
            for a in (-0.8, 0.7, 1.3)
                @test BridgeStan.log_density(problem.model, [a]; propto=false) ≈
                    cell_density(a, case.N) rtol=1e-12
            end
        end
    end
end

@stestset "RKBRMI runs a cell's matrix power and refuses what it cannot differentiate" begin
    for power in MATRIX_CELLS[3:4]
        _, problem = consumer_problem(power.model)
        check_consumer_point(problem, [0.7], u -> cell_density(only(u), power.N))
    end
    # As at model scope, RKBRMI has no derivative for the exponential of a
    # sampled matrix, and says so when it is built.
    message = cell_refusal(() -> RKBRMI(MATRIX_CELLS[1].model))
    @test message !== nothing
    if message !== nothing
        @test occursin("RKBRMI: `exp(M)` (statement `N` of a `@plate` cell)", message)
        @test occursin("has no derivative", message)
        @test occursin("Write `exp.(M)`", message)
    end
    message = cell_refusal(() -> RKBRMI(@brm(CELL_DATA, begin
        a ~ Normal(0, 1)
        @plate for i in eachindex(y)
            N = (a .* B) ^ -1
            y[i] ~ Normal(N[1, 2], 1)
        end
    end)))
    @test message !== nothing && occursin("has no derivative", message)
    # Over data alone the call is a constant.
    @test cell_refusal(() -> RKBRMI(@brm(CELL_DATA, begin
        a ~ Normal(0, 1)
        @plate for i in eachindex(y)
            N = exp(A)
            y[i] ~ Normal(a * N[1, 2], 1)
        end
    end))) === nothing
end

@stestset "SBBRMI refuses a cell's whole-array call Stan does not have" begin
    refused = (
        "sqrt" => @brm(CELL_DATA, begin
            a ~ Normal(0, 1)
            @plate for i in eachindex(y)
                N = sqrt(abs(a) .* B)
                y[i] ~ Normal(N[1, 2], 1)
            end
        end),
        "/" => @brm(CELL_DATA, begin
            a ~ Normal(0, 1)
            @plate for i in eachindex(y)
                N = (a .* v) / w
                y[i] ~ Normal(N[1, 2], 1)
            end
        end),
        "==" => @brm(CELL_DATA, begin
            a ~ Normal(0, 1)
            @plate for i in eachindex(y)
                s = ifelse((a .* v) == w, 1.0, 2.0)
                y[i] ~ Normal(a, s)
            end
        end))
    for (name, model) in refused
        message = cell_refusal(() -> cell_code(model))
        @test message !== nothing && occursin("Stan has no such `$name`", message)
    end
    # Julia inverts the matrix for a negative power, also where the stand-in
    # values of the build make it singular (`a .* ones`).
    for model in (@brm(CELL_DATA, begin
            a ~ Normal(0, 1)
            @plate for i in eachindex(y)
                N = (a .* B) ^ -1
                y[i] ~ Normal(N[1, 2], 1)
            end
        end), @brm(CELL_DATA, begin
            a[1:2, 1:2] .~ Normal.(0, 1)
            @plate for i in eachindex(y)
                N = a ^ -1
                y[i] ~ Normal(N[1, 2], 1)
            end
        end))
        message = cell_refusal(() -> cell_code(model))
        @test message !== nothing &&
            occursin("Stan takes a matrix only to an integer power of 0 or more", message)
    end
end

@stestset "a recurrence and a pruned cell read their matrix functions the same way" begin
    code = cell_code(@brm CELL_DATA begin
        a ~ Normal(0, 1)
        @plate for i in eachindex(y)
            @scan begin
                x[1] = exp(a .* A)[1, 2]
                for t in 2:3
                    x[t] = x[t - 1] + ((a .* A) ^ 2)[1, 2]
                end
            end
            y[i] ~ Normal(sum(x), 1)
        end
    end)
    @test occursin("matrix_exp(", code) && occursin("matrix_power(", code)
    @test StanBlocks.stanc_check(code; warn_pedantic=false).ok
    two = @brm (; CELL_DATA..., z=[1.0, 2.0]) begin
        a ~ Normal(0, 1)
        @plate for i in eachindex(y)
            N = exp(a .* A)
            y[i] ~ Normal(N[1, 2], 1)
            z[i] ~ Normal(a, 1)
        end
    end
    code = cell_code(prune_responses(two; keep=(:y,)))
    @test occursin("matrix_exp(", code) && !occursin(r"\bz\b", code)
end

@stestset "a cell without a whole-array call keeps its program" begin
    code = cell_code(@brm CELL_DATA begin
        a ~ Normal(0, 1)
        @plate for i in eachindex(y)
            s = exp(a / 2) ^ 2
            N = (a .* A) * B / 2 + B
            y[i] ~ Normal(N[1, 2], s)
        end
    end)
    @test !occursin("matrix_", code)
    @test occursin("(exp((a / 2)) ^ 2)", code)
end

@stestset "a cell's matrix function is described apart from its dotted call" begin
    equations(model) = brm_description(SBBRMI(model; mod=@__MODULE__)).equations
    for (index, notation) in ((1, "\\operatorname{exp}_{\\mathrm{matrix}}"),
            (3, "\\operatorname{pow}_{\\mathrm{matrix}}"))
        @test any(e -> occursin(notation, e), equations(MATRIX_CELLS[index].model))
    end
    @test !any(e -> occursin("_{\\mathrm{matrix}}", e), equations(MATRIX_CELLS[2].model))
end

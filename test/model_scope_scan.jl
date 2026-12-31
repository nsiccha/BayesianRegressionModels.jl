# test/model_scope_scan.jl — a `@scan` recurrence stated in the `@brm` block itself.
#
# Run: julia --startup-file=no --project=test test/model_scope_scan.jl
#
# A model with one series states its recurrence at model scope, as at the top
# of a StanBlocks or RKPPL model, instead of in a `@plate` cell of one subject.
# Its seeds fill the first entries by literal index, its one `for` loop steps
# the rest, and every array it writes at an index is a model value of that name
# afterwards. Checked here: the printed source; the emitted RKPPL program (an
# actual RK scan at model scope) and its log density and gradient against
# independent oracles; the emitted Stan program, its density and gradient; the
# descriptor; and the refusals of other forms.
#
# A law observed at a carried array itself reads the array's value. Before
# ReactiveKernelsPPL 0.1.401 a `Poisson`, `Bernoulli` or `Binomial` law there
# read it on the family's link scale (RKPPL snag `rkppl-linked-fam-7ae83008`),
# so every family below is measured against its oracle.

include(joinpath(@__DIR__, "fitting_packages.jl"))
include(joinpath(@__DIR__, "rk_consumer_support.jl"))

# One count series whose expected count accumulates a positive inflow with a
# 0.8 carry-over.
const COUNTS = (; n=6, y=[1, 0, 2, 3, 1, 4])
stock_model(data) = @brm data begin
    a[1:n] .~ Normal.(0.0, 1.0)
    mu = exp.(a)
    @scan begin
        stock[1] = mu[1]
        for t in 2:n
            stock[t] = 0.8 * stock[t - 1] + mu[t]
        end
    end
    y .~ Poisson.(stock)
end
function stock_recurrence(mu)
    stock = similar(mu)
    stock[1] = mu[1]
    for t in 2:length(mu)
        stock[t] = 0.8 * stock[t - 1] + mu[t]
    end
    stock
end

# Two coupled carried arrays and a step local: a stock that loses a share of
# itself each step, and the outflow, read together after the block.
const FLOWS = (; n=6, inflow=[1.0, 2.0, 0.5, 1.5, 3.0, 2.5],
    y=[1.2, 2.1, 1.0, 2.2, 3.9, 4.0])
flow_model(data) = @brm data begin
    rate ~ Beta(2, 5)
    s0 ~ Exponential(1)
    sigma ~ Exponential(1)
    @scan begin
        stock[1] = s0
        out[1] = 0.0
        for t in 2:n
            leave = rate * stock[t - 1]
            stock[t] = stock[t - 1] - leave + inflow[t]
            out[t] = leave
        end
    end
    total = stock .+ out
    y .~ Normal.(total, sigma)
end
function flow_recurrence(rate, s0, inflow)
    stock, out = zeros(typeof(s0), length(inflow)), zeros(typeof(s0), length(inflow))
    stock[1] = s0
    for t in 2:length(inflow)
        leave = rate * stock[t - 1]
        stock[t] = stock[t - 1] - leave + inflow[t]
        out[t] = leave
    end
    stock, out
end

# One positive and one probability recurrence, observed by one law at a time.
const FAMILY_DATA = (; n=6, cnt=[1, 0, 2, 3, 1, 4], bin=[1, 0, 1, 1, 0, 1],
    N=fill(5, 6), k=[2, 1, 3, 4, 1, 3], pos=[0.5, 1.2, 2.0, 0.7, 3.1, 1.6],
    unit=[0.2, 0.5, 0.7, 0.4, 0.9, 0.3])
family_model(law) = eval(:(@brm $FAMILY_DATA begin
    a[1:n] .~ Normal.(0.0, 0.5)
    mu = exp.(a)
    p = 1 ./ (1 .+ exp.(-a))
    @scan begin
        stock[1] = mu[1]
        q[1] = p[1]
        for t in 2:n
            stock[t] = 0.8 * stock[t - 1] + mu[t]
            q[t] = 0.5 * q[t - 1] + 0.5 * p[t]
        end
    end
    $law
end))
function half_recurrence(p)
    q = similar(p)
    q[1] = p[1]
    for t in 2:length(p)
        q[t] = 0.5 * q[t - 1] + 0.5 * p[t]
    end
    q
end
family_stock(u) = stock_recurrence(exp.(u))
family_q(u) = half_recurrence(1 ./ (1 .+ exp.(-u)))
const FAMILY_LAWS = (
    ("Poisson", :(cnt .~ Poisson.(stock)),
        u -> sum(logpdf.(Poisson.(family_stock(u)), FAMILY_DATA.cnt))),
    ("Bernoulli", :(bin .~ Bernoulli.(q)),
        u -> sum(logpdf.(Bernoulli.(family_q(u)), FAMILY_DATA.bin))),
    ("Binomial", :(k .~ Binomial.(N, q)),
        u -> sum(logpdf.(Binomial.(FAMILY_DATA.N, family_q(u)), FAMILY_DATA.k))),
    ("Exponential", :(pos .~ Exponential.(stock)),
        u -> sum(logpdf.(Exponential.(family_stock(u)), FAMILY_DATA.pos))),
    ("Gamma", :(pos .~ Gamma.(2.0, stock)),
        u -> sum(logpdf.(Gamma.(2.0, family_stock(u)), FAMILY_DATA.pos))),
    ("Weibull", :(pos .~ Weibull.(2.0, stock)),
        u -> sum(logpdf.(Weibull.(2.0, family_stock(u)), FAMILY_DATA.pos))),
    ("Beta", :(unit .~ Beta.(stock, 2.0)),
        u -> sum(logpdf.(Beta.(family_stock(u), 2.0), FAMILY_DATA.unit))),
    ("Geometric", :(cnt .~ Geometric.(q)),
        u -> sum(logpdf.(Geometric.(family_q(u)), FAMILY_DATA.cnt))),
    ("NegativeBinomial", :(cnt .~ NegativeBinomial.(3.0, q)),
        u -> sum(logpdf.(NegativeBinomial.(3.0, family_q(u)), FAMILY_DATA.cnt))),
)

# A literal seed and a literal loop bound, read entry by entry in a plate.
level_model(data) = @brm data begin
    rho ~ Uniform(0, 1)
    @scan begin
        level[1] = 1.0
        for t in 2:6
            level[t] = rho * level[t - 1] + inflow[t]
        end
    end
    @plate for i in eachindex(y)
        y[i] ~ Normal(level[i], 1.0)
    end
end

function level_logdensity(u, data)
    rho = uniform_value(only(u), 0, 1)
    level = ones(typeof(rho), 6)
    for t in 2:6
        level[t] = rho * level[t - 1] + data.inflow[t]
    end
    uniform_logjac(only(u), 0, 1) + sum(logpdf.(Normal.(level, 1.0), data.y))
end

stanc_ok(code) = StanBlocks.stanc_check(code; warn_pedantic=false).ok
# The body of a top-level Stan block (its closing brace is the first at column 0).
stan_block(code, name) = (m = match(Regex(name * " \\{\\n(.*?)\\n\\}", "s"), code);
    m === nothing ? "" : m[1])
scans_at_model_scope(backend) = count(e -> e.kind === :scan && e.depth == 0,
    ReactiveKernels.recipe_inventory(backend.model.spec))

@testset "model-scope scan" begin
    @testset "source" begin
        @test occursin("""
            mu = exp.(a)
            @scan begin
                stock[1] = mu[1]
                for t in 2:n
                    stock[t] = 0.8 * stock[t - 1] + mu[t]
                end
            end
            y .~ Poisson.(stock)""", sprint(show, stock_model(COUNTS)))
        # One statement for the block, whatever it carries.
        shown = sprint(show, flow_model(FLOWS))
        @test count("@scan begin", shown) == 1
        @test occursin("        out[t] = leave\n    end\nend\ntotal = ", shown)
    end

    @testset "RK: one scan, observed by Poisson at the array" begin
        backend, problem = consumer_problem(stock_model(COUNTS))
        @test scans_at_model_scope(backend) == 1
        # From 0.3.0 the recurrence is Julia's `+` on two numbers, as written
        # (user decision 0qvzfus), not the 0.2.x `stan_add` kernel.
        main = rkppl_source(RKBRMI(stock_model(COUNTS)); part=:main)
        @test occursin("""
            @scan begin
                stock[1] = mu[1]
                for t in 2:n
                    stock[t] = 0.8 * stock[t - 1] + mu[t]""", main)
        @test !occursin("stan_add", main)
        names = coordinate_names(backend.model.layout)
        a = [coordinate(names, Symbol("a.$t")) for t in 1:COUNTS.n]
        @test length(names) == COUNTS.n
        oracle(u) = sum(logpdf.(Normal(0, 1), u[a])) +
            sum(logpdf.(Poisson.(stock_recurrence(exp.(u[a]))), COUNTS.y))
        n = length(names)
        for u in (zeros(n), fill(0.1, n), collect(range(-0.4, 0.4; length=n)))
            check_consumer_point(problem, u, oracle)
        end
    end

    # Each law at the bare array, against its law at the recurrence's value.
    @testset "RK: laws at the array ($name)" for (name, law, oracle) in FAMILY_LAWS
        brmi = family_model(law)
        problem = rk_logdensity_problem(RKBRMI(brmi);
            ad_backend=AutoEnzyme(; mode=Enzyme.Reverse))
        for u in (zeros(6), collect(range(-0.4, 0.4; length=6)))
            value = sum(logpdf.(Normal(0, 0.5), u)) + oracle(u)
            @test LogDensityProblems.logdensity(problem, u) ≈ value atol=2e-11 rtol=2e-11
        end
    end

    @testset "RK: coupled arrays and a step local" begin
        backend, problem = consumer_problem(flow_model(FLOWS))
        @test scans_at_model_scope(backend) == 1
        names = coordinate_names(backend.model.layout)
        at(name) = coordinate(names, name)
        @test length(names) == 3
        oracle(u) = begin
            rate = uniform_value(u[at(:rate)], 0, 1)
            s0, sigma = exp(u[at(:s0)]), exp(u[at(:sigma)])
            stock, out = flow_recurrence(rate, s0, FLOWS.inflow)
            logpdf(Beta(2, 5), rate) + uniform_logjac(u[at(:rate)], 0, 1) +
                logpdf(Exponential(1), s0) + u[at(:s0)] +
                logpdf(Exponential(1), sigma) + u[at(:sigma)] +
                sum(logpdf.(Normal.(stock .+ out, sigma), FLOWS.y))
        end
        for u in (zeros(3), fill(0.1, 3), [-0.4, 0.0, 0.4])
            check_consumer_point(problem, u, oracle)
        end
    end

    @testset "RK: literal seed and bound, read in a plate" begin
        data = (; inflow=FLOWS.inflow, y=FLOWS.y)
        backend, problem = consumer_problem(level_model(data))
        @test scans_at_model_scope(backend) == 1
        for u in ([0.0], [0.1], [-0.4])
            check_consumer_point(problem, u, u -> level_logdensity(u, data))
        end
    end

    # The carried arrays are transformed parameters: the steps read parameters.
    @testset "Stan: emitted program, density and gradient" begin
        brmi = stock_model(COUNTS)
        code = StanBlocks.stan_code(SBBRMI(brmi; mod=@__MODULE__))
        @test occursin(r"transformed parameters \{[^}]*vector\[n\] stock;\s+stock\[1\] = mu\[1\];\s+for\(t in 2:n\) \{\s+stock\[t\] = \(\(0\.8 \* stock\[\(t - 1\)\]\) \+ mu\[t\]\);", code)
        @test occursin("y ~ poisson(stock);", code)
        @test stanc_ok(code)
        stan = consumer_stan(brmi, "model-scope-scan-stock")
        @test BridgeStan.param_unc_names(stan.model) == ["a.$t" for t in 1:COUNTS.n]
        oracle(u) = sum(logpdf.(Normal(0, 1), u)) +
            sum(logpdf.(Poisson.(stock_recurrence(exp.(u))), COUNTS.y))
        for u in (zeros(COUNTS.n), fill(0.1, COUNTS.n), collect(range(-0.4, 0.4; length=COUNTS.n)))
            gradient = similar(u)
            value, _ = BridgeStan.log_density_gradient!(stan.model, u, gradient;
                propto=false, jacobian=true)
            @test value ≈ oracle(u) atol=2e-11 rtol=2e-11
            step = 1e-5
            independent = [(oracle(u .+ step .* (1:COUNTS.n .== j)) -
                oracle(u .- step .* (1:COUNTS.n .== j))) / 2step for j in 1:COUNTS.n]
            @test gradient ≈ independent atol=2e-8 rtol=2e-8
        end

        # A literal seed whose steps read a parameter: the block is a
        # transformed parameter, not transformed data (StanBlocks 0.2.98).
        data = (; inflow=FLOWS.inflow, y=FLOWS.y)
        level = level_model(data)
        code = StanBlocks.stan_code(SBBRMI(level; mod=@__MODULE__))
        @test occursin("vector[6] level;", stan_block(code, "transformed parameters"))
        @test !occursin("level", stan_block(code, "transformed data"))
        @test stanc_ok(code)
        stan = consumer_stan(level, "model-scope-scan-level")
        @test BridgeStan.param_unc_names(stan.model) == ["rho"]
        for u in ([0.0], [0.1], [-0.4])
            gradient = similar(u)
            value, _ = BridgeStan.log_density_gradient!(stan.model, u, gradient;
                propto=false, jacobian=true)
            @test value ≈ level_logdensity(u, data) atol=2e-11 rtol=2e-11
            step = 1e-5
            @test only(gradient) ≈ (level_logdensity(u .+ step, data) -
                level_logdensity(u .- step, data)) / 2step atol=2e-8 rtol=2e-8
        end

        flows = flow_model(FLOWS)
        code = StanBlocks.stan_code(SBBRMI(flows; mod=@__MODULE__))
        @test occursin(r"vector\[n\] stock;\s+vector\[n\] out;", code)
        @test occursin(r"real loop_t_leave = \(rate \* stock\[\(t - 1\)\]\);", code)
        @test stanc_ok(code)
        backend, problem = consumer_problem(flows)
        stan = consumer_stan(flows, "model-scope-scan-flows")
        mapping = [:rate => "rate", :s0 => "s0", :sigma => "sigma"]
        for u in (zeros(3), fill(0.1, 3), [-0.4, 0.0, 0.4])
            check_consumer_stan(problem, stan, mapping, backend, u)
        end
    end

    # A step reads by name what the model holds: data, true/false data, and the
    # cells of a plate output, numbers or vectors.
    @testset "reads of the model's values, against Julia" begin
        data = (; y=[0.1, -0.2, 0.4, 0.3], x=[1.0, 2.0, 3.0, 4.0], keep=[true, false, true, true], n=4)
        steps = (
            (:(0.5 * h[t - 1] + x[t] * a), (h, t, a, p, v) -> 0.5 * h[t-1] + data.x[t] * a),
            (:(keep[t] ? h[t - 1] + a : 0.5 * a), (h, t, a, p, v) -> data.keep[t] ? h[t-1] + a : 0.5 * a),
            (:(0.5 * h[t - 1] + p[t]), (h, t, a, p, v) -> 0.5 * h[t-1] + p[t]),
            (:(0.5 * h[t - 1] + sum(v[t])), (h, t, a, p, v) -> 0.5 * h[t-1] + sum(v[t])))
        for (k, (step, julia)) in enumerate(steps)
            model = brm(quote
                a ~ Normal(0, 1)
                @plate for i in eachindex(x)
                    p[i] = a * x[i]
                    v[i] = a .* x[i] .* [1.0, 2.0]
                end
                @scan begin
                    h[1] = a
                    for t in 2:n
                        h[t] = $step
                    end
                end
                y .~ Normal.(h, 1)
            end; mod=@__MODULE__)(data)
            _, problem = consumer_problem(model)
            stan = consumer_stan(model, "model-scope-scan-reads-$k")
            for a in (0.7, -0.4)
                p, v = a .* data.x, [a .* x .* [1.0, 2.0] for x in data.x]
                h = [a]
                foreach(t -> push!(h, julia(h, t, a, p, v)), 2:data.n)
                expected = logpdf(Normal(), a) + sum(logpdf.(Normal.(h, 1), data.y))
                @test LogDensityProblems.logdensity(problem, [a]) ≈ expected rtol=1e-12
                @test BridgeStan.log_density(stan.model, [a]; propto=false, jacobian=true) ≈
                    expected rtol=1e-12
            end
        end
    end

    # Each carried array is a named output of the fitted model.
    @testset "descriptor" begin
        outputs = [o.name for o in brm_descriptor(SBBRMI(flow_model(FLOWS); mod=@__MODULE__)).outputs]
        @test :stock in outputs && :out in outputs && :total in outputs
        @test occursin("@scan begin", sprint(show, brm_descriptor(RKBRMI(flow_model(FLOWS)))))
    end

    # Refused: brm-use "Recurrences in a cell" names a cell's `@scan` as the
    # place for `~`; the other forms are those of `@scan` itself.
    @testset "refusals" begin
        @test_throws "would declare a sampled state or observe a series at model scope" begin
            macroexpand(@__MODULE__, :(@brm COUNTS begin
                @scan begin
                    h[1] ~ Normal(0, 1)
                    for t in 2:n
                        h[t] ~ Normal(h[t - 1], 1)
                    end
                end
                y .~ Poisson.(exp.(h))
            end))
        end
        # The message quotes the statement without the place it was written at.
        @test_throws "got `@scan(for t = 2:n" macroexpand(@__MODULE__, :(@brm COUNTS begin
            @scan for t in 2:n
                h[t] = h[t - 1]
            end
            y .~ Poisson.(h)
        end))
        @test_throws "found no loop" macroexpand(@__MODULE__, :(@brm COUNTS begin
            @scan begin
                h[1] = 1.0
            end
            y .~ Poisson.(h)
        end))
        @test_throws "got a second loop" macroexpand(@__MODULE__, :(@brm COUNTS begin
            @scan begin
                h[1] = 1.0
                for t in 2:n
                    h[t] = h[t - 1]
                end
                for t in 2:n
                    h[t] = h[t - 1]
                end
            end
            y .~ Poisson.(h)
        end))
        @test_throws "after the loop" macroexpand(@__MODULE__, :(@brm COUNTS begin
            @scan begin
                h[1] = 1.0
                for t in 2:n
                    h[t] = h[t - 1]
                end
                g[1] = 1.0
            end
            y .~ Poisson.(h)
        end))
    end
end

# test/rk_fitted_state_explicit_declaration.jl — a fitted state exported under
# BRM 0.2.x syntax replays on explicit Julia-syntax BRM 0.3 declarations and
# emitted programs without refitting.
#
# Covers:
# - `_rk_explicit_declaration` directional AST comparison: left-nested `+`/`*`
#   chains (with or without parentheses, and mixed dotted/undotted terms),
#   positional per-row bounds vs 0.2 keyword bounds (`censored`, `truncated`,
#   `restricted`, `interval_censored`, `coarsened`, and `Ordinal`
#   `discrimination` in 3- and 4-arg forms), `Ref(...)`, `MixtureModel`
#   `vcat.(...)` / typed column vectors / tuples, postfix `'`, resugared
#   `@plate` cell bijections (`shares` and `simplex`), declared vector priors,
#   `#generated` callable placeholders, inline `function ... end(...)`
#   component calls (including explicit 0.3 updates inside component bodies),
#   and strict directional/negative refusals;
# - End-to-end `RKBRMI(brmi, state)` replay from 0.2-format declarations and
#   emitted programs (n-ary `.+`/`.*` in model-scope statements and component
#   definitions, component collections lowered to inline `function ... end(...)`
#   plate calls, pure and mixed `stan_add`/`stan_sub` `@plate` cells, per-row
#   bounds, `MixtureModel` with varying weights emitting bare `vcat.`, and
#   `shares`), checking coordinates, bound data, likelihood/prior parity,
#   re-export upgrade, and tamper refusals.
#
# Run: julia --startup-file=no --project=test test/rk_fitted_state_explicit_declaration.jl

include(joinpath(@__DIR__, "fitting_packages.jl"))
using Test, BayesianRegressionModels, Distributions, Statistics, CategoricalArrays
using ReactiveKernels, ReactiveKernelsPPL
const BRM = BayesianRegressionModels
include(joinpath(@__DIR__, "testset_filter.jl"))

@brm function _explicit_replay_sum3_component(x)
    a ~ Normal(0, 1)
    b ~ Normal(0, 1)
    m = a .+ b .+ x
    return m
end

@brm function _explicit_replay_collection_component(x, record)
    base ~ Normal(0, 1)
    scale ~ Exponential(1)
    @plate for s in eachindex(record.y)
        loc[s] = base .+ x[s] .+ record.offset[s]
        record.y[s] .~ censored.(Normal.(loc[s], scale), record.lo[s], nothing)
    end
    return (; base, loc)
end

const EXPLICIT_DATA = (;
    x = [0.2, 0.5, 0.8, 1.1, 1.4, 1.7],
    z = [0.1, -0.3, 0.4, -0.2, 0.5, -0.1],
    y = [0.4, 0.7, 1.0, 1.3, 1.6, 1.9],
    y_hi = [1.5, 1.8, 2.1, 2.4, 2.7, 3.0],
    lo = [0.1, 0.2, 0.1, 0.3, 0.2, 0.1],
    hi = [2.5, 2.6, 2.5, 2.7, 2.6, 2.5],
    wt = [1.0, 2.0, 1.0, 1.5, 1.0, 2.0],
    y_ord = [1, 2, 3, 2, 1, 3],
    y_min = categorical([1, 1, 2, 2, 1, 2]; levels=1:3, ordered=true),
    y_max = [2, 2, 3, 3, 2, 3],
    cuts = [-0.5, 0.5],
    k_cat = [1, 2, 3, 1, 2, 3],
    xg = [[0.1, 0.3], [0.2, 0.5, 0.8]],
    yg = [[0.5, 0.7], [0.4, 0.9, 1.2]],
    lo_g = [[0.1, 0.2], [0.1, 0.15, 0.2]],
    tot_g = [10.0, 15.0],
    mu_g = [[1.0, 2.0], [1.5, 2.5, 3.0]],
    lo_sh = [[0.2, 0.3], [0.1, 0.2, 0.3]],
    y_sh = [[3.0, 7.0], [4.0, 5.0, 6.0]],
)

function with_decl_and_program(state::BRM.BRMFittedState;
        declaration::String=state.declaration,
        program::Vector{String}=state.program)
    BRM.BRMFittedState((f === :declaration ? declaration :
        f === :program ? program : getfield(state, f)
        for f in fieldnames(BRM.BRMFittedState))...)
end

function stan_kernel_def(op::Symbol)
    "definition: " * BRM._rk_program_text(Expr(:macrocall,
        BRM._RK_STAN_KERNEL_MACRO, LineNumberNode(0), BRM._RK_STAN_BINARY_KERNELS[op]))
end

function check_replay_matches_fresh(brmi, old_state::BRM.BRMFittedState)
    fresh = RKBRMI(brmi)
    fresh_state = brm_fitted_state(fresh)
    fresh_replay = RKBRMI(brmi, fresh_state)
    replay = RKBRMI(brmi, old_state)
    @test BRM._rk_layout_coordinate_names(replay) == fresh_state.coordinates
    @test isequal(rk_bound_data(replay), rk_bound_data(fresh_replay))
    u = fill(0.15, length(fresh_state.coordinates))
    for preset in (:likelihood, :prior)
        val_r = Base.invokelatest(prepare_query(replay.model, rk_bound_plan(replay), preset), u)
        val_f = Base.invokelatest(prepare_query(fresh.model, rk_bound_plan(fresh), preset), u)
        @test val_r ≈ val_f atol=1e-12 rtol=1e-12
    end
    reexported = brm_fitted_state(replay)
    @test reexported.declaration == fresh_state.declaration
    @test reexported.program == fresh_state.program
    replay
end

@stestset "_rk_explicit_declaration: left-nested arithmetic chains" begin
    matches = BRM._rk_explicit_declaration
    @test matches("mu = a .+ b .+ c", "mu = a + b + c")
    @test matches("mu = (a .+ b) .+ c", "mu = a + b + c")
    @test matches("mu = ((a .+ b) .+ c) .+ d", "mu = a + b + c + d")
    @test matches("mu = x + z .+ a", "mu = x + z + a")
    @test matches("mu = (a .+ b .* c) .+ d", "mu = a + b * c + d")
    @test matches("mu = a .+ b .* c .+ d", "mu = a + b * c + d")
    @test matches("mu = (a .* b) .* c", "mu = a * b * c")
    @test matches("mu = (a .+ b) .+ c", "mu = (a + b) + c")
    @test matches("mu = ((a .+ b) .+ c) .+ d", "mu = (a + b) + c + d")
    @test matches("flag = .!mask", "flag = !mask")
    # Strict directionality and associativity refusals.
    @test !matches("mu = a .+ (b .+ c)", "mu = a + b + c")
    @test !matches("mu = a + b + c", "mu = (a .+ b) .+ c")
    @test !matches("mu = (a + b) .+ c", "mu = (a .+ b) .+ c")
    @test !matches("mu = (a .- b) .+ c", "mu = a + b + c")
    @test !matches("mu = a .+ b", "mu = a + b + c")
    @test !matches("flag = !mask", "flag = .!mask")
end

@stestset "_rk_explicit_declaration: positional bounds, Ref, mixtures and cell syntax" begin
    matches = BRM._rk_explicit_declaration
    # Censored / truncated / restricted positional bounds.
    @test matches("y .~ censored.(Normal.(mu, s), lo, nothing)",
        "y ~ censored(Normal(mu, s); lower=lo)")
    @test matches("y .~ censored.(Normal.(mu, s), nothing, hi)",
        "y ~ censored(Normal(mu, s); upper=hi)")
    @test matches("y .~ censored.(Normal.(mu, s), lo, hi)",
        "y ~ censored(Normal(mu, s); lower=lo, upper=hi)")
    @test matches("y .~ censored.(Normal.(mu, s), lo, hi)",
        "y ~ censored(Normal(mu, s); upper=hi, lower=lo)")
    @test matches("y .~ truncated.(Normal.(mu, s), lo, nothing)",
        "y ~ truncated(Normal(mu, s); lower=lo)")
    @test matches("y .~ restricted.(Normal.(mu, s), nothing, hi)",
        "y ~ restricted(Normal(mu, s); upper=hi)")
    @test matches("y .~ interval_censored.(Normal.(mu, s), y_hi)",
        "y ~ interval_censored(Normal(mu, s); upper=y_hi)")
    @test matches("y .~ interval_censored.(Normal.(mu, s); upper=1.0)",
        "y ~ interval_censored(Normal(mu, s); upper=1.0)")
    @test matches("y_min .~ coarsened.(Ordinal.(Cumulative(), ProbitLink(), eta), y_max)",
        "y_min ~ coarsened(Ordinal(Cumulative(), ProbitLink(), eta); upper=y_max)")
    @test matches("y .~ weighted.(censored.(Normal.(mu, s), lo, nothing), weights(wt))",
        "y ~ weighted(censored(Normal(mu, s); lower=lo), weights(wt))")
    # Primary- and double-interval-censored reporting delays.
    @test matches("delay .~ primary_censored.(LogNormal.(mu, sigma), Uniform.(0, pwindow))",
        "delay ~ primary_censored(LogNormal(mu, sigma), Uniform(0, pwindow))")
    @test matches("delay .~ primary_censored.(LogNormal(mu, sigma), Uniform.(0, pwindow))",
        "delay ~ primary_censored(LogNormal(mu, sigma), Uniform(0, pwindow))")
    @test matches(
        "delay .~ weighted.(double_interval_censored.(LogNormal.(mu, sigma), Uniform.(0, pwindow), nothing, obs_time, swindow), fweights(n))",
        "delay ~ weighted(double_interval_censored(LogNormal(mu, sigma); primary_event=Uniform(0, pwindow), upper=obs_time, interval=swindow), fweights(n))")
    @test matches(
        "delay .~ weighted.(double_interval_censored.(LogNormal(mu, sigma), Uniform.(0, pwindow), nothing, obs_time; interval=1.0), fweights(n))",
        "delay ~ weighted(double_interval_censored(LogNormal(mu, sigma); primary_event=Uniform(0, pwindow), upper=obs_time, interval=1.0), fweights(n))")
    @test matches(
        "delay .~ double_interval_censored.(LogNormal(mu, sigma), nothing, nothing, obs_time; interval=1.0)",
        "delay ~ double_interval_censored(LogNormal(mu, sigma); upper=obs_time, interval=1.0)")
    @test matches(
        "delay .~ double_interval_censored.(LogNormal.(mu, sigma); primary_event=Uniform(0, 1), upper=20.0, interval=1.0)",
        "delay ~ double_interval_censored(LogNormal(mu, sigma); primary_event=Uniform(0, 1), upper=20.0, interval=1.0)")
    # Ordinal discrimination in 3-arg and 4-arg forms, preserving other keywords.
    @test matches("y .~ Ordinal.(Cumulative(), ProbitLink(), eta, nothing, disc)",
        "y ~ Ordinal(Cumulative(), ProbitLink(), eta; discrimination=disc)")
    @test matches("y .~ Ordinal.(Cumulative(), ProbitLink(), eta, nothing, disc; per_threshold=(x,))",
        "y ~ Ordinal(Cumulative(), ProbitLink(), eta; per_threshold=(x,), discrimination=disc)")
    @test matches("y .~ Ordinal.(Cumulative(), ProbitLink(), eta, Ref(cuts), disc)",
        "y ~ Ordinal(Cumulative(), ProbitLink(), eta, cuts; discrimination=disc)")
    @test matches("y .~ Ordinal.(Cumulative(), ProbitLink(), eta, Ref(cuts))",
        "y ~ Ordinal(Cumulative(), ProbitLink(), eta, cuts)")
    # Ref, MixtureModel (typed column vectors, tuples, vcat.), adjoint, cell bijections,
    # declared vector priors, #generated placeholders, and custom law families.
    @test matches("k .~ Categorical.(Ref(p))", "k ~ Categorical(p)")
    @test matches(
        "y .~ MixtureModel.(vcat.(Normal.(mu1, s), Normal.(mu2, s)), Ref(w))",
        "y ~ MixtureModel(ExprColumn{Type{Normal}}[Normal(mu1, s), Normal(mu2, s)], w)")
    @test matches(
        "y .~ MixtureModel.(Ref([Normal(0.0, 1.0), Normal(3.0, 1.0)]), vcat.(1 .- w, w))",
        "y ~ MixtureModel((Normal(0.0, 1.0), Normal(3.0, 1.0)), AbstractColumn[(1 - w), w])")
    @test matches("probs = vcat.(1 .- w, w)", "probs = AbstractColumn[(1 - w), w]")
    @test matches("w = x' * M", "w = adjoint(x) * M")
    @test matches(
        "@plate for i in eachindex(tot)\n    T::shares(tot[i]) .~ truncated.(LogNormal.(log.(mu[i]), s), lo[i], nothing)\nend",
        "@plate for i in eachindex(tot)\n    T ~ truncated(LogNormal(log.(mu[i]), s); lower=lo[i], _brm_bijection=:shares, _brm_total=tot[i])\nend")
    @test matches(
        "@plate for i in eachindex(k)\n    theta ~ Dirichlet(3, 1.0)\nend",
        "@plate for i in eachindex(k)\n    theta ~ Dirichlet(3, 1.0; _brm_bijection=:simplex, _brm_total=1.0)\nend")
    @test matches("phi[1:n] .~ Normal.(a + b, 1.0)", "phi[1:n] .~ Normal.((a .+ b), 1.0)")
    @test matches("y .~ Normal.(#generated(mu), 0.8)", "y ~ Normal(#generated(mu), 0.8)")
    @test matches("y .~ CustomFamily.(mu, s)", "y ~ CustomFamily(mu, s)")
    # Strict negative / directional controls.
    @test !matches("y .~ censored.(Normal.(mu, s), hi, nothing)",
        "y ~ censored(Normal(mu, s); upper=hi)")
    @test !matches("y .~ censored.(Normal.(mu, s), lo, hi)",
        "y ~ censored(Normal(mu, s); lower=lo)")
    @test !matches("y .~ censored.(Normal.(mu, s), lo2, nothing)",
        "y ~ censored(Normal(mu, s); lower=lo)")
    @test !matches("y ~ censored(Normal(mu, s); lower=lo)",
        "y .~ censored.(Normal.(mu, s), lo, nothing)")
    @test !matches("y .~ interval_censored.(Normal.(mu, s), hi)",
        "y ~ interval_censored(Normal(mu, s); lower=hi)")
    @test !matches("y .~ Ordinal.(Cumulative(), ProbitLink(), eta, cuts, disc)",
        "y ~ Ordinal(Cumulative(), ProbitLink(), eta; discrimination=disc)")
    @test !matches("y .~ Ordinal.(Cumulative(), ProbitLink(), eta, nothing, disc; per_threshold=(z,))",
        "y ~ Ordinal(Cumulative(), ProbitLink(), eta; discrimination=disc, per_threshold=(x,))")
    @test !matches("μ = helper.(x)", "μ = helper(x)")
    @test !matches("μ = x + a", "μ = x .+ a")
    @test !matches("μ = 1.5 .+ surface", "μ = 15 + surface")
    @test !matches("μ = 1.0 .+ surface", "μ = 1 + surface")
    @test !matches("μ = x.a", "μ = xa")
    @test !matches("μ = \".+\"", "μ = \"+\"")
    @test !matches("y .~ LogNormal.(mu, s)", "y ~ Normal(mu, s)")
    @test !matches("w = adjoint(x)", "w = x'")
    @test !matches("delay ~ primary_censored(LogNormal(mu, sigma), Uniform(0, pwindow))",
        "delay .~ primary_censored.(LogNormal.(mu, sigma), Uniform.(0, pwindow))")
    @test !matches(
        "delay .~ double_interval_censored.(LogNormal(mu, sigma), Uniform.(0, pwindow), nothing, obs_time; interval=2.0)",
        "delay ~ double_interval_censored(LogNormal(mu, sigma); primary_event=Uniform(0, pwindow), upper=obs_time, interval=1.0)")
    @test !matches(
        "delay .~ double_interval_censored.(LogNormal(mu, sigma), Uniform.(0, swindow), nothing, obs_time; interval=1.0)",
        "delay ~ double_interval_censored(LogNormal(mu, sigma); primary_event=Uniform(0, pwindow), upper=obs_time, interval=1.0)")
    @test !matches(
        "delay .~ double_interval_censored.(LogNormal(mu, sigma), Uniform.(0, pwindow), nothing, obs_time)",
        "delay ~ double_interval_censored(LogNormal(mu, sigma); primary_event=Uniform(0, pwindow), upper=obs_time, interval=1.0)")
    @test !matches(
        "delay ~ double_interval_censored(LogNormal(mu, sigma); primary_event=Uniform(0, pwindow), upper=obs_time, interval=1.0)",
        "delay .~ double_interval_censored.(LogNormal(mu, sigma), Uniform.(0, pwindow), nothing, obs_time; interval=1.0)")
    @test !matches("v = vcat.(1, 2)", "v = arr[1, 2]")
    @test !matches("mu = a .+ (", "mu = a + (")
end

@stestset "_rk_explicit_declaration: inline component calls" begin
    matches = BRM._rk_explicit_declaration
    # Minimal unparenthesized inline component call inside `@plate`, as
    # `_brm_print_source` prints component-collection variants.
    stored_min = """
    @plate for b in eachindex(axis)
        m ~ function comp(x)
            return (; x)
        end(x)
        y[b] ~ Normal(mu[b], s)
    end"""
    current_min = """
    @plate for b in eachindex(axis)
        m ~ function comp(x)
            return (; x)
        end(x)
        y[b] .~ Normal.(mu[b], s)
    end"""
    @test matches(current_min, stored_min)
    @test !matches(stored_min, current_min)

    # Already-parenthesized `(function ... end)(...)` matches unparenthesized
    # `function ... end(...)` in either direction when semantics match.
    parenthesized_min = replace(current_min,
        "m ~ function comp(x)\n        return (; x)\n    end(x)" =>
        "m ~ (function comp(x)\n        return (; x)\n    end)(x)")
    @test matches(parenthesized_min, stored_min)
    @test matches(current_min, replace(stored_min,
        "m ~ function comp(x)\n        return (; x)\n    end(x)" =>
        "m ~ (function comp(x)\n        return (; x)\n    end)(x)"))

    # Explicit 0.3 syntax changes inside the inline component body itself
    # (nested `@plate`, 3-term left-nested sum, positional `censored.`, dots).
    stored_body = """
    @plate for b in eachindex(axis)
        m ~ function block_comp(x, y, lo)
            #= line 0 =# @plate for s = eachindex(y)
                loc[s] = a + b * x[s] + c
                y[s] ~ censored(Normal(loc[s], sigma); lower=lo[s])
            end
            return (; loc)
        end(x_in, y_in[b], lo_in[b])
        out[b] = m.loc
    end"""
    current_body = """
    @plate for b in eachindex(axis)
        m ~ function block_comp(x, y, lo)
            #= line 0 =# @plate for s = eachindex(y)
                loc[s] = (a .+ b .* x[s]) .+ c
                y[s] .~ censored.(Normal.(loc[s], sigma), lo[s], nothing)
            end
            return (; loc)
        end(x_in, y_in[b], lo_in[b])
        out[b] = m.loc
    end"""
    @test matches(current_body, stored_body)
    @test !matches(stored_body, current_body)

    # Multiple inline component calls, nested inline component calls, and
    # Julia syntax traps inside the body (comprehensions, generators, indexing
    # `begin`/`end`, adjoint `'`, char/string literals, property `.end`, quoted
    # `:end`/`:function`, `do`/`if` blocks, comments, `#generated`, Unicode).
    stored_traps = """
    @plate for b in eachindex(axis)
        m1 ~ function outer(x, μ)
            u = [t for t in x if t > 0]
            v = x[begin:min(end, 2)]' * M
            g = sum(t for t in x if t > 0)
            arr = [begin; 1; end]
            flag = (if true; 1; else 2; end)
            lbl = "function fake() end(1)"
            ch = 'f'
            fld = r.end + (:end == :function ? 1 : 0)
            k ~ function inner(z)
                w = map(z) do item
                    item + 1
                end
                # comment with function and end(x)
                #= block comment with function f() end(y) =#
                return #generated(w)
            end(u)
            return (; u, v, g, arr, flag, lbl, ch, fld, k, μ)
        end(x_in, mu_in[b])
        m2 ~ function second(z)
            return z + 1
        end(z_in[b])
        y[b] ~ Normal(m2, s)
    end"""
    current_traps = replace(
        replace(stored_traps, "return z + 1" => "return z .+ 1"),
        "y[b] ~ Normal(m2, s)" => "y[b] .~ Normal.(m2, s)")
    @test matches(current_traps, stored_traps)
    @test !matches(stored_traps, current_traps)

    # Strict negative controls on inline component signature, body, args,
    # broadcast dot, and syntax errors.
    @test !matches(replace(current_body, "function block_comp(" => "function other_comp("),
        stored_body)
    @test !matches(replace(current_body, "block_comp(x, y, lo)" => "block_comp(x, y, hi)"),
        stored_body)
    @test !matches(replace(current_body, "return (; loc)" => "return (; loc, a)"),
        stored_body)
    @test !matches(replace(current_body, "lo[s], nothing" => "nothing, lo[s]"),
        stored_body)
    @test !matches(replace(current_body, "end(x_in, y_in[b], lo_in[b])" =>
        "end(x_in, y_in[b], hi_in[b])"), stored_body)
    @test !matches(replace(current_min, "end(x)" => "end.(x)"), stored_min)
    @test !matches(replace(current_min, "return (; x)" => "h = helper.(x)\n        return (; x)"),
        replace(stored_min, "return (; x)" => "h = helper(x)\n        return (; x)"))
    @test !matches(current_min * "\nmu = a .+ (", stored_min * "\nmu = a + (")
end

@stestset "end-to-end 0.2-format replay: model scope, components and plate arithmetic" begin
    # 1. Model-scope 3-term sum + product (n-ary `.+`/`.*` in stored program).
    brmi_sum = @brm EXPLICIT_DATA begin
        a ~ Normal(0, 1)
        b ~ Normal(0, 1)
        sigma ~ Exponential(1)
        mu = a .+ b .* x .+ z
        y .~ Normal.(mu, sigma)
    end
    st_sum = brm_fitted_state(RKBRMI(brmi_sum))
    old_sum_prog = [replace(s, "(a .+ b .* x) .+ z" => ".+(a, b .* x, z)")
        for s in st_sum.program]
    @test old_sum_prog != st_sum.program
    old_sum = with_decl_and_program(st_sum;
        declaration="a ~ Normal(0, 1)\nb ~ Normal(0, 1)\nsigma ~ Exponential(1)\nmu = a + b * x + z\ny ~ Normal(mu, sigma)",
        program=old_sum_prog)
    check_replay_matches_fresh(brmi_sum, old_sum)
    # Tamper refusal: comment appended to stored n-ary statement.
    tampered_comment = [occursin(".+(a, b .* x, z)", s) ? s * " # tampered" : s
        for s in old_sum_prog]
    @test_throws "emits this model differently" RKBRMI(brmi_sum,
        with_decl_and_program(old_sum; program=tampered_comment))
    # Tamper refusal: wrong associativity in current vs stored n-ary sum.
    brmi_right = @brm EXPLICIT_DATA begin
        a ~ Normal(0, 1)
        b ~ Normal(0, 1)
        sigma ~ Exponential(1)
        mu = a .+ (b .* x .+ z)
        y .~ Normal.(mu, sigma)
    end
    @test_throws "exported from another model" RKBRMI(brmi_right, old_sum)
    @test_throws "emits this model differently" RKBRMI(brmi_right,
        with_decl_and_program(old_sum; declaration=BRM._brm_declaration_text(brmi_right)))

    # 2. Component definition with n-ary `.+(a, b, x)`.
    brmi_comp = @brm EXPLICIT_DATA begin
        sigma ~ Exponential(1)
        mu ~ _explicit_replay_sum3_component(x)
        y .~ Normal.(mu, sigma)
    end
    st_comp = brm_fitted_state(RKBRMI(brmi_comp))
    old_comp_prog = [replace(s, "(a .+ b) .+ x" => ".+(a, b, x)") for s in st_comp.program]
    @test old_comp_prog != st_comp.program
    old_comp = with_decl_and_program(st_comp;
        declaration=replace(st_comp.declaration, "y .~ Normal.(mu, sigma)" => "y ~ Normal(mu, sigma)"),
        program=old_comp_prog)
    check_replay_matches_fresh(brmi_comp, old_comp)

    # 3. Mixed `@plate` cell with already-dotted `.+`, newly-dotted `stan_add`/`stan_sub`,
    #    and a 3-term sum printed with parentheses inside an `if` branch.
    brmi_plate = @brm EXPLICIT_DATA begin
        a ~ Normal(0, 1)
        b ~ Normal(0, 1)
        sigma ~ Exponential(1)
        @plate for i in eachindex(xg)
            u = a .+ xg[i]
            loc[i] = if length(xg[i]) > 0
                u .+ b .- 0.5
            else
                u .+ b
            end
            yg[i] .~ censored.(Normal.(loc[i], sigma), lo_g[i], nothing)
        end
    end
    st_plate = brm_fitted_state(RKBRMI(brmi_plate))
    @test occursin("(u .+ b) .- 0.5", st_plate.declaration)
    old_plate_decl = "a ~ Normal(0, 1)\nb ~ Normal(0, 1)\nsigma ~ Exponential(1)\n" *
        "@plate for i in eachindex(xg)\n    u = a .+ xg[i]\n    loc[i] = if length(xg[i]) > 0\n" *
        "    u + b - 0.5\nelse\n    u + b\nend\n" *
        "    yg[i] ~ censored(Normal(loc[i], sigma); lower=lo_g[i])\nend"
    old_plate_prog = vcat(
        [stan_kernel_def(:+), stan_kernel_def(:-)],
        [replace(replace(s, "(u .+ b) .- 0.5" => "stan_sub(stan_add(u, b), 0.5)"),
            "u .+ b" => "stan_add(u, b)") for s in st_plate.program])
    old_plate = with_decl_and_program(st_plate; declaration=old_plate_decl, program=old_plate_prog)
    check_replay_matches_fresh(brmi_plate, old_plate)
    # Tamper refusal: altered `stan_add` kernel body is rejected.
    bad_kernel = replace(stan_kernel_def(:+), "x .+ y" => "x .+ y .+ 1")
    @test_throws "emits this model differently" RKBRMI(brmi_plate,
        with_decl_and_program(old_plate; program=vcat([bad_kernel], old_plate_prog[2:end])))
    # Tamper refusal: stray unused `stan_add` definition on a program without calls.
    @test_throws "emits this model differently" RKBRMI(brmi_plate,
        with_decl_and_program(st_plate; program=vcat([stan_kernel_def(:+)], st_plate.program)))
    # Tamper refusal: wrong bound in stored declaration is rejected before Stage 2.
    bad_decl = replace(old_plate_decl, "lower=lo_g[i]" => "upper=lo_g[i]")
    @test_throws "exported from another model" RKBRMI(brmi_plate,
        with_decl_and_program(old_plate; declaration=bad_decl))
end

@stestset "end-to-end 0.2-format replay: positional bounds, mixtures and shares" begin
    # 1. Model-scope censored / interval_censored / coarsened / Ordinal / MixtureModel.
    brmi_cens = @brm EXPLICIT_DATA begin
        sigma ~ Exponential(1)
        mu ~ 1 + x
        y .~ weighted.(censored.(Normal.(mu, sigma), lo, nothing), weights(wt))
    end
    st_cens = brm_fitted_state(RKBRMI(brmi_cens))
    check_replay_matches_fresh(brmi_cens, with_decl_and_program(st_cens;
        declaration="sigma ~ Exponential(1)\nmu ~ 1 + x\ny ~ weighted(censored(Normal(mu, sigma); lower=lo), weights(wt))"))

    brmi_ic = @brm EXPLICIT_DATA begin
        sigma ~ Exponential(1)
        mu ~ 1 + x
        y .~ interval_censored.(Normal.(mu, sigma), y_hi)
    end
    st_ic = brm_fitted_state(RKBRMI(brmi_ic))
    check_replay_matches_fresh(brmi_ic, with_decl_and_program(st_ic;
        declaration="sigma ~ Exponential(1)\nmu ~ 1 + x\ny ~ interval_censored(Normal(mu, sigma); upper=y_hi)"))

    brmi_coars = @brm EXPLICIT_DATA begin
        eta ~ 0 + x
        y_min .~ coarsened.(Ordinal.(Cumulative(), ProbitLink(), eta), y_max)
    end
    st_coars = brm_fitted_state(RKBRMI(brmi_coars))
    check_replay_matches_fresh(brmi_coars, with_decl_and_program(st_coars;
        declaration="eta ~ 0 + x\ny_min ~ coarsened(Ordinal(Cumulative(), ProbitLink(), eta); upper=y_max)"))

    brmi_ord = @brm EXPLICIT_DATA begin
        eta ~ 0 + x
        log(disc) ~ 0 + z
        y_ord .~ Ordinal.(Cumulative(), ProbitLink(), eta, nothing, disc)
    end
    st_ord = brm_fitted_state(RKBRMI(brmi_ord))
    check_replay_matches_fresh(brmi_ord, with_decl_and_program(st_ord;
        declaration="eta ~ 0 + x\nlog(disc) ~ 0 + z\ny_ord ~ Ordinal(Cumulative(), ProbitLink(), eta; discrimination=disc)"))

    brmi_mix = @brm EXPLICIT_DATA begin
        logit(w) ~ 1 + x
        y .~ MixtureModel.(Ref([Normal(0.0, 1.0), Normal(3.0, 1.0)]), vcat.(1 .- w, w))
    end
    st_mix = brm_fitted_state(RKBRMI(brmi_mix))
    # Varying mixture weights emit bare `vcat.` with no bound `vcat_` callable.
    @test !any(s -> s == "binding: vcat_", st_mix.program)
    @test any(s -> occursin("vcat.(1 .- w, w)", s), st_mix.program)
    check_replay_matches_fresh(brmi_mix, with_decl_and_program(st_mix;
        declaration="logit(w) ~ 1 + x\ny ~ MixtureModel(ExprColumn{Type{Normal}}[Normal(0.0, 1.0), Normal(3.0, 1.0)], AbstractColumn[(1 - w), w])"))

    brmi_shares = @brm EXPLICIT_DATA begin
        sigma ~ Exponential(1)
        @plate for i in eachindex(tot_g)
            T::shares(tot_g[i]) .~ truncated.(LogNormal.(log.(mu_g[i]), sigma), lo_sh[i], nothing)
            y_sh[i] .~ Normal.(T, sigma)
        end
    end
    st_shares = brm_fitted_state(RKBRMI(brmi_shares))
    check_replay_matches_fresh(brmi_shares, with_decl_and_program(st_shares;
        declaration="sigma ~ Exponential(1)\n@plate for i in eachindex(tot_g)\n    " *
            "T ~ truncated(LogNormal(log.(mu_g[i]), sigma); lower=lo_sh[i], _brm_bijection=:shares, _brm_total=tot_g[i])\n    " *
            "y_sh[i] ~ Normal(T, sigma)\nend"))

    # Reporting-delay laws (`primary_censored` and `double_interval_censored`).
    delay_data = (;
        delay=[3.0, 4.0, 5.0, 2.0], x=[0.1, 0.4, -0.2, 0.7],
        pwindow=[1.0, 2.0, 1.0, 2.0], obs_time=[9.0, 12.0, 10.0, 8.0],
        swindow=[1.0, 2.0, 1.0, 1.0], n=[2, 1, 3, 1],
    )
    brmi_dic = @brm delay_data begin
        mu ~ 1 + x
        log(sigma) ~ 1
        delay .~ weighted.(double_interval_censored.(LogNormal.(mu, sigma),
            Uniform.(0, pwindow), nothing, obs_time; interval=1.0), fweights(n))
    end
    st_dic = brm_fitted_state(RKBRMI(brmi_dic))
    check_replay_matches_fresh(brmi_dic, with_decl_and_program(st_dic;
        declaration="mu ~ 1 + x\nlog(sigma) ~ 1\ndelay ~ weighted(double_interval_censored(LogNormal(mu, sigma); primary_event=Uniform(0, pwindow), upper=obs_time, interval=1.0), fweights(n))"))
    @test_throws "another model" RKBRMI(brmi_dic, with_decl_and_program(st_dic;
        declaration="mu ~ 1 + x\nlog(sigma) ~ 1\ndelay ~ weighted(double_interval_censored(LogNormal(mu, sigma); primary_event=Uniform(0, pwindow), upper=obs_time, interval=2.0), fweights(n))"))

    brmi_pc = @brm delay_data begin
        mu ~ 1 + x
        log(sigma) ~ 1
        delay .~ primary_censored.(LogNormal.(mu, sigma), Uniform.(0, pwindow))
    end
    st_pc = brm_fitted_state(RKBRMI(brmi_pc))
    check_replay_matches_fresh(brmi_pc, with_decl_and_program(st_pc;
        declaration="mu ~ 1 + x\nlog(sigma) ~ 1\ndelay ~ primary_censored(LogNormal(mu, sigma), Uniform(0, pwindow))"))
end

@stestset "end-to-end 0.2-format replay: component collections with inline function calls" begin
    coll_data = (;
        records = [
            (; id=:a, offset=[[0.1, 0.2], [0.0]], lo=[[0.0, 0.0], [0.0]], y=[[0.5, 0.7], [0.4]]),
            (; id=:b, offset=[[-0.1, 0.3], [0.2]], lo=[[0.1, 0.0], [0.0]], y=[[0.6, 0.9], [0.5]]),
        ],
        x_series = [[0.2, 0.5], [0.3]],
        z_base = [0.2, -0.1],
        xg = EXPLICIT_DATA.xg,
        yg = EXPLICIT_DATA.yg,
        lo_g = EXPLICIT_DATA.lo_g,
    )
    brmi_coll = @brm coll_data begin
        a ~ Normal(0, 1)
        sigma ~ Exponential(1)
        for record in records
            members[record.id] ~ _explicit_replay_collection_component(x_series, record)
        end
        z_base .~ Normal.(members.base, 1.0)
        @plate for i in eachindex(xg)
            eta = a .+ xg[i]
            yg[i] .~ censored.(Normal.(eta, sigma), lo_g[i], nothing)
        end
    end
    st_coll = brm_fitted_state(RKBRMI(brmi_coll))
    # Confirm BRM itself prints the unparenthesized inline component call form.
    @test occursin("~ function _explicit_replay_collection_component(", st_coll.declaration)
    @test occursin("\nend(", st_coll.declaration)

    # 1. Outer `@plate` and model-scope law migrated from 0.2 undotted syntax +
    #    keyword `censored` while the declaration also carries an inline component call.
    old_outer_decl = replace(
        replace(
            replace(st_coll.declaration, "eta = a .+ xg[i]" => "eta = a + xg[i]"),
            "z_base .~ Normal.(members_base, 1.0)" => "z_base ~ Normal(members_base, 1.0)"),
        "yg[i] .~ censored.(Normal.(eta, sigma), lo_g[i], nothing)" =>
            "yg[i] ~ censored(Normal(eta, sigma); lower=lo_g[i])")
    @test old_outer_decl != st_coll.declaration
    old_outer_prog = vcat(
        [stan_kernel_def(:+)],
        [replace(s, "eta = a .+ xg[i]" => "eta = stan_add(a, xg[i])") for s in st_coll.program])
    @test old_outer_prog != st_coll.program
    old_outer = with_decl_and_program(st_coll; declaration=old_outer_decl, program=old_outer_prog)
    check_replay_matches_fresh(brmi_coll, old_outer)

    # 2. Both the inline component body and the outer `@plate` migrated from
    #    0.2 undotted 3-term arithmetic + keyword `censored`.
    old_inner_decl = replace(
        replace(old_outer_decl,
            r"loc\[s\] = \(?base \.\+ x\[s\]\)? \.\+ ([A-Za-z0-9_]+)\[s\]" =>
                s"loc[s] = base + x[s] + \1[s]"),
        r"([A-Za-z0-9_]+)\[s\] \.~ censored\.\(Normal\.\(loc\[s\], scale\), ([A-Za-z0-9_]+)\[s\], nothing\)" =>
            s"\1[s] ~ censored(Normal(loc[s], scale); lower=\2[s])")
    @test old_inner_decl != old_outer_decl
    old_inner_prog = [replace(s,
        r"\(?base \.\+ ([A-Za-z0-9_]+)\[i\]\)? \.\+ ([A-Za-z0-9_]+)\[i\]" =>
            s"stan_add(stan_add(base, \1[i]), \2[i])") for s in old_outer_prog]
    @test old_inner_prog != old_outer_prog
    old_inner = with_decl_and_program(st_coll; declaration=old_inner_decl, program=old_inner_prog)
    check_replay_matches_fresh(brmi_coll, old_inner)

    # Tamper refusals: altered bound or component name inside the inline call.
    @test_throws "exported from another model" RKBRMI(brmi_coll,
        with_decl_and_program(old_inner;
            declaration=replace(old_inner_decl,
                "function _explicit_replay_collection_component(" =>
                "function _other_collection_component(")))
    @test_throws "exported from another model" RKBRMI(brmi_coll,
        with_decl_and_program(old_outer;
            declaration=replace(old_outer_decl, "lower=lo_g[i]" => "upper=lo_g[i]")))
end

# test/rk_term_prior_scalars.jl — a number a term's prior reads from the data, and
# which names of a program its priors read. Oracles: the same model with the number
# written in, and definitions with the reads stated by hand.
#
# These sets replay and reprocess nothing (`test/rk_fitted_state.jl` does). Run them
# for the reads (`_rk_value_reads!`, `_rk_free_reads!`, `_rk_prior_reads`) and for the
# priors of terms and correlated blocks.
#
# Run: julia --startup-file=no --project=test test/rk_term_prior_scalars.jl

include(joinpath(@__DIR__, "fitting_packages.jl"))
include(joinpath(@__DIR__, "rk_consumer_support.jl"))
include(joinpath(@__DIR__, "rk_replay_support.jl"))

@stestset "a term prior reading a data scalar is the model with its number" begin
    # The twin states the number; the literal forms have their own parity tests.
    data = (; x=[-2.0, 1.0, 4.0, 2.5, 0.3, -1.0], w=[0.1, 0.5, 0.3, 0.9, 0.2, 0.8],
        t=collect(1.0:6.0), y=[0.2, 0.7, -0.1, 0.4, 0.3, 0.1],
        subject=[1, 1, 2, 2, 3, 3], scale=1.7, rates=[1.7, 2.0, 0.5])
    area_data = (; area=[1, 2, 3, 1, 2, 3], y=data.y, from=[1, 2], to=[2, 3], half=0.5, low=0.2)
    panel_data = (; year=[1, 2, 3, 1, 2, 3], kreis=[1, 1, 1, 2, 2, 2], y=data.y,
        C=[1.0 0.0; 0.0 1.0], scale=1.7)
    field_data = (; east=[0.1, 0.9, 0.7, 0.3], north=[0.2, 0.4, 0.8, 0.5],
        time=[0.0, 0.3, 0.3, 1.7], y=[0.4, -0.3, 0.2, 0.1],
        xy=[0.0 0.0; 1 0; 1 1; 0 1; 0.5 0.5], triangles=[1 2 5; 2 3 5; 3 4 5; 4 1 5],
        scale=1.7, rates=[1.7, 2.0, 0.5])
    # Each model with its numbers, and the models that read them: the data scalars each
    # reading model binds as inputs.
    references = (
        @brm(field_data, begin
            field ~ 0 + gmrf((east, north), time; mesh=(vertices=xy, cells=triangles))
            sd(field, gmrf((east, north), time)) ~ Exponential(1.7)
            y .~ Normal.(field, 0.2)
        end) => (
            ("gmrf scale", (:scale,), @brm(field_data, begin
                field ~ 0 + gmrf((east, north), time; mesh=(vertices=xy, cells=triangles))
                sd(field, gmrf((east, north), time)) ~ Exponential(scale)
                y .~ Normal.(field, 0.2)
            end)),
            ("gmrf scale from a vector element", (), @brm(field_data, begin
                field ~ 0 + gmrf((east, north), time; mesh=(vertices=xy, cells=triangles))
                sd(field, gmrf((east, north), time)) ~ Exponential(rates[1])
                y .~ Normal.(field, 0.2)
            end)),
            ("gmrf scale from an assignment", (), @brm(field_data, begin
                rate = 1.7
                field ~ 0 + gmrf((east, north), time; mesh=(vertices=xy, cells=triangles))
                sd(field, gmrf((east, north), time)) ~ Exponential(rate)
                y .~ Normal.(field, 0.2)
            end)),
            ("gmrf scale from a constant", (:rate,), @brm(field_data, begin
                rate = constant(scale)
                field ~ 0 + gmrf((east, north), time; mesh=(vertices=xy, cells=triangles))
                sd(field, gmrf((east, north), time)) ~ Exponential(rate)
                y .~ Normal.(field, 0.2)
            end)),),
        @brm(field_data, begin
            field ~ 0 + gmrf((east, north), time; mesh=(vertices=xy, cells=triangles))
            length_scale(field, gmrf((east, north), time), space) ~ LogNormal(1.7, 0.8)
            length_scale(field, gmrf((east, north), time), time) ~ LogNormal(0.7, 1.7)
            y .~ Normal.(field, 0.2)
        end) => (
            ("gmrf lengths", (:scale,), @brm(field_data, begin
                field ~ 0 + gmrf((east, north), time; mesh=(vertices=xy, cells=triangles))
                length_scale(field, gmrf((east, north), time), space) ~ LogNormal(scale, 0.8)
                length_scale(field, gmrf((east, north), time), time) ~ LogNormal(0.7, scale)
                y .~ Normal.(field, 0.2)
            end)),),
        @brm(data, begin
            sigma ~ Exponential(1)
            mu ~ 0 + gp(x, w; jitter=.03)
            sd(:, gp(x, w)) ~ Exponential(1.7)
            y .~ Normal.(mu, sigma)
        end) => (
            ("gp scale", (:scale,), @brm(data, begin
                sigma ~ Exponential(1)
                mu ~ 0 + gp(x, w; jitter=.03)
                sd(:, gp(x, w)) ~ Exponential(scale)
                y .~ Normal.(mu, sigma)
            end)),),
        @brm(data, begin
            sigma ~ Exponential(1)
            mu ~ 1 + x + dar(t)
            sd(mu, dar(t)) ~ Normal(0, 1.7)
            y .~ Normal.(mu, sigma)
        end) => (
            ("dar scale", (:scale,), @brm(data, begin
                sigma ~ Exponential(1)
                mu ~ 1 + x + dar(t)
                sd(mu, dar(t)) ~ Normal(0, scale)
                y .~ Normal.(mu, sigma)
            end)),),
        @brm(area_data, begin
            mu ~ 1 + car(area; edges=(from, to), type=:bym2)
            sd(mu, car(area)) ~ Normal(0, 0.5)
            mixing(mu, car(area)) ~ Uniform(0.2, 0.9)
            y .~ Normal.(mu, 1.0)
        end) => (
            ("car scale and mixing share", (:half, :low), @brm(area_data, begin
                mu ~ 1 + car(area; edges=(from, to), type=:bym2)
                sd(mu, car(area)) ~ Normal(0, half)
                mixing(mu, car(area)) ~ Uniform(low, 0.9)
                y .~ Normal.(mu, 1.0)
            end)),),
        @brm(panel_data, begin
            sigma ~ Exponential(1)
            mu ~ 1 + cdar(year; by=kreis, cor=C)
            sd(mu, cdar(year)) ~ Exponential(1.7)
            ar(mu, cdar(year)) ~ Beta(1.7, 2.0)
            y .~ Normal.(mu, sigma)
        end) => (
            ("cdar scale and persistence", (:scale,), @brm(panel_data, begin
                sigma ~ Exponential(1)
                mu ~ 1 + cdar(year; by=kreis, cor=C)
                sd(mu, cdar(year)) ~ Exponential(scale)
                ar(mu, cdar(year)) ~ Beta(scale, 2.0)
                y .~ Normal.(mu, sigma)
            end)),),
        @brm(data, begin
            sigma ~ Exponential(1)
            mu ~ 1 + x + (1 | p | subject)
            sd(:, p) ~ r2d2(mean_R2=0.5, prec_R2=2, concentration=1, reference_scale=1.7)
            y .~ Normal.(mu, sigma)
        end) => (
            ("R2D2 reference scale", (:scale,), @brm(data, begin
                sigma ~ Exponential(1)
                mu ~ 1 + x + (1 | p | subject)
                sd(:, p) ~ r2d2(mean_R2=0.5, prec_R2=2, concentration=1, reference_scale=scale)
                y .~ Normal.(mu, sigma)
            end)),),
        @brm(data, begin
            sigma ~ Exponential(1)
            mu ~ 1 + x + (1 | p | subject)
            sd(:, p) ~ Exponential(1.7)
            y .~ Normal.(mu, sigma)
        end) => (
            ("block scale from a vector element", (), @brm(data, begin
                sigma ~ Exponential(1)
                mu ~ 1 + x + (1 | p | subject)
                sd(:, p) ~ Exponential(rates[1])
                y .~ Normal.(mu, sigma)
            end)),
            ("block scale from a vector reduction", (), @brm(data, begin
                sigma ~ Exponential(1)
                mu ~ 1 + x + (1 | p | subject)
                sd(:, p) ~ Exponential(maximum(rates) - 0.3)
                y .~ Normal.(mu, sigma)
            end)),))
    for (stated, readings) in references
        b = RKBRMI(stated)
        us = [point(b), zeros(b.model.layout.total)]
        expected = density(b, us)
        @testset "$label" for (label, inputs, read) in readings
            a = RKBRMI(read)
            @test BRM._rk_layout_coordinate_names(a) == BRM._rk_layout_coordinate_names(b)
            # A scalar it reads is an input of the program, a constant under its own
            # name. A vector it reads one number from is that number, and binds nothing.
            columns = keys(BRM._rk_source_data_columns(a.plan, BRM._rk_emit_ast(a.plan)))
            @test issubset(inputs, columns)
            occursin("vector", label) && @test !(:rates in columns)
            @test all(isapprox.(density(a, us), expected; rtol=1e-13))
        end
    end
    # Only numbers: anything else is refused in terms of the model.
    labels = merge(data, (; rates=["a", "b", "c"]))
    @test_throws "reads data field `rates`" RKBRMI(@brm(labels, begin
        sigma ~ Exponential(1)
        mu ~ 1 + x + (1 | p | subject)
        sd(:, p) ~ Exponential(length(rates))
        y .~ Normal.(mu, sigma)
    end))
end

@stestset "only a scalar the program reads by name gets a definition" begin
    data = (; x=[-2.0, 1.0, 4.0], y=[0.2, 0.7, -0.1], unused=5.0, scale=1.7)
    # A population prior folds its argument, and no statement reads the name.
    folded = @brm data begin
        sigma ~ Exponential(scale)
        mu ~ 1 + x
        effect(mu, x) ~ Normal(0, scale)
        y .~ Normal.(mu, sigma)
    end
    main = BRM._rk_emit_ast(BRM._brm_rk_plan(folded)).main
    @test !any(s -> Meta.isexpr(s, :(=)) && first(s.args) in (:scale, :unused), main.args)

    # Call heads, keyword names and declaration targets are not value reads, so
    # a data scalar named like a callee cannot shadow it.
    @test BRM._rk_value_reads!(Set{Symbol}(), :(b ~ f(g, s; k=v))) == Set([:g, :s, :v])
    @test BRM._rk_value_reads!(Set{Symbol}(), :(a = Normal.(m, t))) == Set([:m, :t])
    @test BRM._rk_value_reads!(Set{Symbol}(), :(z[1:n] .~ Normal.(0, s))) == Set([:s])

    # A definition's free reads: not its parameters, locals or sampled names.
    definition = :(block(a, b) = begin
        s ~ Exponential(rate)
        t = a + other
        x[1:b] ~ Normal(s, t)
        return x
    end)
    @test BRM._rk_free_reads!(Set{Symbol}(), definition) == Set([:rate, :other])
    @test BRM._rk_free_reads!(Set{Symbol}(), :(block(a; k=1) = begin
        s ~ Exponential(rate * k)
        return s + a
    end)) == Set([:rate])
    # An ordinary function has no caller scope to read a name from.
    @test isempty(BRM._rk_free_reads!(Set{Symbol}(), :(function helper(a)
        return a + rate
    end)))
    # A block's local is no read of the data field that shares its name.
    field_data = (; east=[0.1, 0.9, 0.7, 0.3], north=[0.2, 0.4, 0.8, 0.5],
        time=[0.0, 0.3, 0.3, 1.7], y=[0.4, -0.3, 0.2, 0.1],
        xy=[0.0 0.0; 1 0; 1 1; 0 1; 0.5 0.5], triangles=[1 2 5; 2 3 5; 3 4 5; 4 1 5],
        sigma=1.7)
    local_named = @brm field_data begin
        field ~ 0 + gmrf((east, north), time; mesh=(vertices=xy, cells=triangles))
        y .~ Normal.(field, 0.2)
    end
    emitted = BRM._rk_emit_ast(BRM._brm_rk_plan(local_named))
    @test any(d -> :sigma in BRM._rk_source_outputs!(Set{Symbol}(),
        BRM._rk_definition_parts(d).statements), emitted.defs)
    @test !any(s -> Meta.isexpr(s, :(=)) && first(s.args) === :sigma, emitted.main.args)
end

@stestset "a prior read is what a sampled parameter's law reads" begin
    defs = Expr[
        :(effects(X, n, loc, scale) = begin
            beta[1:n] .~ Normal.(loc, scale)
            return X * beta
        end),
        # `~` on a parameter observes what the caller passes.
        :(observed_part(v, m, noise) = begin
            v ~ Normal(m, noise)
        end),
        :(nested(g, scale) = begin
            inner ~ effects(g, 2, 0.0, scale)
            return inner
        end),
    ]
    main = quote
        a = 2 .* q
        b ~ effects(X, n, loc_in, a)
        c ~ restricted(Normal(0, rate), 0.0, Inf)
        e ~ observed_part(w, m_in, noise_in)
        f ~ nested(G, nested_scale)
        @plate for i in eachindex(t)
            z[i] .~ Normal.(0, cell_scale)
            mu = dose .* t[i]
            out[i] = mu
        end
        @plate for i in eachindex(y)
            y[i] .~ Normal.(out[i], known_sd)
        end
    end
    reads = BRM._rk_prior_reads(BRM._RKEmittedProgram(defs, main), (:y,))
    @test issubset((:loc_in, :a, :q, :rate, :cell_scale, :nested_scale), reads)
    @test isdisjoint(reads, (:X, :n, :G, :w, :m_in, :noise_in, :dose, :t, :out, :known_sd, :y))

    # In a plate, the prior reads the second field and the row index.
    # The default return only affects the observation.
    push!(defs, :(parts(c, d) = begin
        u ~ Normal(0, 1)
        adjustment = u + d
        location = u + c
        return adjustment
    end))
    plate = quote
        @plate for i in eachindex(y)
            m[i] ~ parts(centers[i], offsets[i])
            loc = m[rows[i]].location
            z[i] ~ Normal(loc, 1)
            y[i] ~ Normal(z[i] + m[i].adjustment, 1)
        end
    end
    reads = BRM._rk_prior_reads(BRM._RKEmittedProgram(defs, plate), (:y,))
    @test issubset((:centers, :rows), reads)
    @test :offsets ∉ reads
end

# test/rk_definition_order.jl — an RKBRMI program states each name above its
# first read (ReactiveKernelsPPL 0.2 reads a program as Julia does), and the
# coordinates keep the order the emitter's kinds give them: sampled parameters
# in their declared order, then the blocks in theirs.
#
# BRM emits by kind (blocks, predictors, parameters, assignments, responses),
# so a block that reads a sampled value reads it from below. The definition
# moves up to its reader (`BRM._rk_define_before_use`); the reader does not
# move down behind the blocks that follow it. The coordinate orders pinned
# here follow BRM 0.3.14, which stated such a block above its scalar, apart
# from the former independent scale of a whole-predictor R2D2 group.
# Two orders cannot stay, each of a definition a smooth term reads: a scalar
# its prior reads comes before the term's hyperparameters, which 0.3.14 stated
# first, and the correlation factor of `hsgp(x; by=g, cor=Omega)`, whose
# coordinates stand among the blocks', comes before the term's coefficients.
# Public synthetic models only.
#
# Run: julia --startup-file=no --project=test test/rk_definition_order.jl

include(joinpath(@__DIR__, "rk_consumer_support.jl"))

module RKDefinitionOrder
using BayesianRegressionModels, Distributions

const N = 24
const DATA = (; y=[sin(1.7i) for i in 1:N], x=[1 + 4 * abs(sin(0.9i)) for i in 1:N],
    subject=repeat(1:6, inner=4), gs=repeat(["lo", "mid", "hi"], outer=8))

# The sampled scale of a block's scale prior, declared first and declared last.
scale_first(d) = @brm d begin
    scale ~ Exponential(1)
    sigma ~ Exponential(1)
    mu ~ 1 + x + (1 | subject)
    sd(mu, subject) ~ Exponential(scale)
    y .~ Normal.(mu, sigma)
end
scale_last(d) = @brm d begin
    sigma ~ Exponential(1)
    mu ~ 1 + x + (1 | subject)
    sd(mu, subject) ~ Exponential(scale)
    scale ~ Exponential(1)
    y .~ Normal.(mu, sigma)
end
# An R2D2 term reads its allocation simplex and its R2.
shrunk(d) = @brm d begin
    sigma ~ Exponential(1)
    mu ~ 1 + x + gs + (1 | subject)
    effect(mu, :) ~ r2d2(R2=Beta(1, 1), tau_bsv=0.5, alpha=1)
    y .~ Normal.(mu, sigma)
end
# A grouped HSGP reads its level correlation factor, which is no scalar.
correlated(d) = @brm d begin
    sigma ~ Exponential(1)
    mu ~ 1 + x + hsgp(x; k=3, by=gs, cor=Omega) + (1 | subject)
    Omega ~ LKJCholesky(3, 2.0)
    y .~ Normal.(mu, sigma)
end
# A smooth term's scale prior reads a sampled scalar.
smooth_scale(d) = @brm d begin
    s0 ~ LogNormal(1, 0.5)
    sigma ~ Exponential(1)
    mu ~ 1 + hsgp(x; k=3) + (1 | subject)
    sd(mu, hsgp(x)) ~ Exponential(s0)
    y .~ Normal.(mu, sigma)
end
# No statement reads from below.
plain(d) = @brm d begin
    sigma ~ Exponential(1)
    mu ~ 1 + x + (1 | subject)
    y .~ Normal.(mu, sigma)
end
end

const DO = RKDefinitionOrder

# The statements of `rk`'s program, as text.
program_statements(rk) = [replace(sprint(Base.show_unquoted, s), r"\s+" => " ")
    for s in BRM._rk_retained_program(rk).main.args if !(s isa LineNumberNode)]
position_of(statements, pattern) = something(findfirst(contains(pattern), statements), 0)

# Index-only programs: `reads[i]` are the statements statement `i` reads.
function placed(reads, leading=Int[])
    statements = [Expr(:call, :statement, i) for i in eachindex(reads)]
    order = BRM._rk_define_before_use(statements, [Set{Int}(r) for r in reads], leading)
    [statement.args[2] for statement in order]
end

@stestset "a read definition moves up to its reader" begin
    # A program in order keeps every place.
    @test placed([[], [1], [2]]) == [1, 2, 3]
    # A block (2) reads the scalar 5; the scalars are 4 and 5, and 4 comes up
    # with it, so the two keep their order.
    @test placed([[], [5], [2], [], [], [3, 4]], [4, 5]) == [1, 4, 5, 2, 3, 6]
    # The block reads the first scalar: the second keeps its place.
    @test placed([[], [4], [2], [], [], [3, 5]], [4, 5]) == [1, 4, 2, 3, 5, 6]
    # The read definition reads a placed statement and one below it.
    @test placed([[], [4], [], [1, 5], []]) == [1, 5, 4, 2, 3]
    # A prior reads the assignment that computes its argument: the assignment
    # moves up, the scalars keep their order.
    @test placed([[], [4], [], [1]], [2, 3]) == [1, 4, 2, 3]
    # A scalar above the read one that reads the reader keeps its place.
    @test placed([[], [5], [], [2], []], [4, 5]) == [1, 5, 2, 3, 4]
    # A definition that is no scalar moves alone: the scalar above it stays.
    @test placed([[], [5], [2], [], [], [3, 4]], [4]) == [1, 5, 2, 3, 4, 6]
    # The scalars above a read scalar come with it, a statement between them does not.
    @test placed([[], [6], [], [], [], []], [4, 6]) == [1, 4, 6, 2, 3, 5]
    # Statements that read one another keep the written order.
    @test placed([[2], [1], [1]]) == [1, 2, 3]
end

@stestset "a block that reads a sampled scale keeps its coordinates' place" begin
    block = ["b_mu__subject_subject.tau.1"; ["b_mu__subject_subject.z.$i.1" for i in 1:6]]
    population = ["pop_mu.beta_pop.1", "pop_mu.beta_pop.2"]
    for (build, scalars) in ((DO.scale_first, ["scale", "sigma"]),
            (DO.scale_last, ["sigma", "scale"]))
        rk = check_rk_source_roundtrip(RKBRMI(build(DO.DATA)))
        # The sampled parameters in their declared order, the block, the
        # population coefficients: the order of BRM 0.3.14.
        @test string.(coordinate_names(rk.model.layout)) == [scalars; block; population]
        statements = program_statements(rk)
        scale = position_of(statements, "scale ~ Exponential(1.0)")
        reader = position_of(statements, "brm_group_effects(subject_fit_levels, scale)")
        coefficients = position_of(statements, "pop_mu ~ brm_population_effects(")
        @test 0 < scale < reader < coefficients
    end
end

@stestset "an R2D2 term below its allocation keeps the coordinates' order" begin
    rk = check_rk_source_roundtrip(RKBRMI(DO.shrunk(DO.DATA)))
    @test string.(coordinate_names(rk.model.layout)) == [
        "sigma"; "r2d2_mu_R2"; "r2d2_mu_phi.1"; "r2d2_mu_phi.2";
        ["b_subject.z.$i.1" for i in 1:6]; "mu_gs.1"; "mu_gs.2";
        "pop_mu.beta_pop.1"; "pop_mu.beta_pop.2"]
    statements = program_statements(rk)
    allocation = position_of(statements, "r2d2_mu_phi ~ Dirichlet(")
    @test 0 < allocation < position_of(statements, "mu_gs[1:gs_n] .~ Normal.(")
    @test allocation < position_of(statements, "pop_mu ~ brm_population_effects(")
    # The residual scale reads R2, independently of the population shares.
    @test 0 < position_of(statements, "r2d2_mu_R2 ~ ") <
        position_of(statements, "b_subject_tau = ") <
        position_of(statements, "b_subject ~ brm_scaled_group_effects(") < allocation
end

@stestset "a correlation factor moves above its grouped HSGP alone" begin
    rk = check_rk_source_roundtrip(RKBRMI(DO.correlated(DO.DATA)))
    names = string.(coordinate_names(rk.model.layout))
    at(name) = something(findfirst(==(name), names), 0)
    # The term's own scalars stand before `sigma`, as BRM 0.3.14 had them:
    # `sigma` does not move up with the factor.
    @test names[1:3] == ["hsgp_x.rho", "hsgp_x.sigma", "sigma"]
    # The factor's coordinates stand before the coefficients of the term that
    # reads it (0.3.14 stated the factor last), and the blocks keep their order.
    @test at("b_subject.tau.1") < at("Omega.1") < at("hsgp_x.z.1.1") < at("pop_mu.beta_pop.1")
    statements = program_statements(rk)
    @test 0 < position_of(statements, "Omega ~ LKJCholesky(") <
        position_of(statements, "hsgp_x ~ ") < position_of(statements, "sigma ~ Exponential(1.0)")
end

@stestset "a scalar a smooth term's prior reads moves above the term" begin
    rk = check_rk_source_roundtrip(RKBRMI(DO.smooth_scale(DO.DATA)))
    names = string.(coordinate_names(rk.model.layout))
    # BRM 0.3.14 stated the term's hyperparameters first and `s0` after them.
    # The term's prior reads `s0`, so the program states it above the term,
    # and `sigma`, declared below `s0`, keeps its place.
    @test names[1:5] == ["s0", "hsgp_x.rho_iso", "hsgp_x.sigma", "mu_Intercept", "sigma"]
    statements = program_statements(rk)
    @test 0 < position_of(statements, "s0 ~ LogNormal(1.0, 0.5)") <
        position_of(statements, "hsgp_x ~ ")
end

@stestset "a program already in order keeps its statements' places" begin
    rk = check_rk_source_roundtrip(RKBRMI(DO.plain(DO.DATA)))
    statements = program_statements(rk)
    # Emission by kind: the block, the population coefficients, the scalar.
    @test position_of(statements, "b_subject ~ brm_group_effects(") <
        position_of(statements, "pop_mu ~ brm_population_effects(") <
        position_of(statements, "sigma ~ Exponential(1.0)")
    @test string.(coordinate_names(rk.model.layout)) == ["sigma"; "b_subject.tau.1";
        ["b_subject.z.$i.1" for i in 1:6]; "pop_mu.beta_pop.1"; "pop_mu.beta_pop.2"]
end

using Test, BayesianRegressionModels, StanBlocks, BridgeStan
using TreeArrays, NaNStatistics, Tables, AlgebraOfVega
using WarmupHMC, Random, Statistics, LinearAlgebra, LogDensityProblems, Treebars
using ReactiveKernels, ReactiveKernelsPPL
# A `car` term builds its graph with SelectedInversion.
include(joinpath(@__DIR__, "fitting_packages.jl"))

const BRM = BayesianRegressionModels
const BS = BridgeStan
const DATA = (; x=[-1.0, -0.7, -0.3, 0.1, 0.4, 0.8, 1.1],
    g=["west", "east", "west", "north", "east", "west", "north"],
    h=["B", "A", "A", "B", "A", "B", "B"],
    y=[-0.7, -0.5, -0.2, 0.2, 0.1, 0.6, 0.9])
const MODEL = @brm begin
    sd(:, g) = 0.3
    sd(:, h) = 0.2
    mu ~ 1 + x + (1 + x | g) + (1 | h)
    t_loc = constant(median(y))
    log_T = t_loc .+ mu
    mu_ref = log_T
    mu_sum = log.(exp.(log_T) .+ exp.(mu))
    y .~ Normal.(mu, 0.4)
end

function fitted_fixture()
    sb = SBBRMI(MODEL(DATA); mod=@__MODULE__, total_groups=())
    d = brm_descriptor(sb)
    problem = stan_instantiate(sb)
    n = LogDensityProblems.dimension(problem)
    fits = with_progress(:state; description="TreeArrays fit fixture") do p
        [adaptive_warmup_mcmc(Xoshiro(seed), problem;
            init=(; position=zeros(n), squared_scale=ones(n)),
            n_draws=24, n_evaluations=120, stepsize_adaptation_limit=20,
            nonlinear_adapt=false, max_tree_depth=6, progress=p, monitor_ess=false)
         for seed in (17, 23)]
    end
    U = [permutedims(f.posterior_position) for f in fits]
    names = BS.param_names(problem.model; include_tp=true, include_gq=true)
    C = map(U) do draws
        rng = BS.StanRNG(problem.model, 4)
        permutedims(reduce(hcat, [BS.param_constrain(problem.model, collect(q);
            include_tp=true, include_gq=true, rng) for q in eachrow(draws)]))
    end
    (; d, problem, U, C, names)
end

@testset "scalar and explicitly indexed output storage" begin
    sb = SBBRMI(@brm (; y=[0.1, 0.2]) begin
        theta ~ Normal(0, 1)
        q[1:2] .~ Normal.(0, 1)
        y .~ Normal.(theta + q[1], 1)
    end; mod=@__MODULE__)
    d = brm_descriptor(sb)
    C = reshape(collect(-0.4:0.1:0.4), 3, 3)
    names = ["theta", "q.1", "q.2"]
    tree = brm_output_tree(d, C, names; logical=:theta)
    @test parent(tree) == C[:, 1]
    @test parent(parent(tree)) === C
    @test coords(tree, :draw) == 1:3
    vector = brm_output_tree(d, C, names; logical=:q)
    @test parent(vector) == C[:, 2:3]
    @test parent(parent(vector)) === C
    @test coords(vector, :element) == 1:2
end

# Snag brm-output-tree-069896d6: a `factor(g; ref=...)` block on a
# distributional predictor raised "descriptor cannot name the element axis".
@testset "categorical contrast and cell-mean outputs are labelled by fitted level" begin
    data = (; x=DATA.x, g=DATA.g, patch=[2, 1, 3, 2, 1, 3, 2], y=DATA.y)
    sb = SBBRMI(@brm data begin
        mu ~ 0 + factor(patch) + x
        log(sigma) ~ 1 + factor(g; ref="west")
        y .~ Normal.(mu, sigma)
    end; mod=@__MODULE__)
    d = brm_descriptor(sb)
    problem = stan_instantiate(sb)
    n = LogDensityProblems.dimension(problem)
    names = BS.param_names(problem.model; include_tp=true, include_gq=true)
    rng = BS.StanRNG(problem.model, 5)
    C = permutedims(reduce(hcat, [BS.param_constrain(problem.model, randn(Xoshiro(s), n);
        include_tp=true, include_gq=true, rng) for s in 1:4]))
    contrasts = only(brm_outputs(d; component=:contrasts))
    cells = only(brm_outputs(d; component=:cell_means))
    for (o, logical, values) in ((contrasts, :sigma, ["east", "north"]),
                                 (cells, :mu, [1, 2, 3]))
        # The consumer's workaround: values and levels from the resolver,
        # whose order (reference first for treatment coding) BRM owns.
        r = brm_population_effect_coordinates(d, logical, names; coefficient=o.term)
        @test r.output.name === o.name
        levels = r.nonreference_levels
        @test sort(levels) == values
        tree = brm_output_tree(d, C, names; logical=o)
        @test parent(tree) == C[:, r.coordinates]
        @test parent(parent(tree)) === C
        @test coords(tree, :draw) == 1:4
        @test coords(tree, :coefficient) == levels
        @test eltype(coords(tree, :coefficient)) === eltype(values)
        # A permuted name order moves each level with its value.
        perm = reverse(eachindex(names))
        moved = brm_output_tree(d, C[:, perm], names[perm]; logical=o)
        @test coords(moved, :coefficient) == reverse(levels)
        for (k, level) in enumerate(coords(moved, :coefficient))
            @test parent(moved)[:, k] == C[:, r.coordinates[findfirst(==(level), levels)]]
        end
        chains = brm_output_tree(d, [C, C[1:2, :]], names; logical=o)
        @test coords(chains, :chain) == 1:2
        @test coords(parent(chains)[2], :coefficient) == levels
    end
    # Every sampled output of this model now has a tree, as the report's loop asks.
    for o in brm_outputs(d; kind=:parameter)
        @test coords(brm_output_tree(d, C, names; logical=o), :draw) == 1:4
    end
end

# Todo 13s9ans (snag brm-output-tree-069896d6's remaining family): the vector
# and matrix parameters of formula terms raised "descriptor cannot name the
# element axis". Each label is checked against what the model computes from
# that element, not only against the carrier's constrained names.
const TERM_EDGES = (["a", "b", "c", "a", "d", "e"], ["b", "c", "d", "c", "h", "f"])
const TERM_DATA = (; x=collect(range(-1, 1; length=12)),
    z=collect(range(0.9, -0.8; length=12)) .^ 2,
    c=[1, 3, 2, 4, 1, 2, 3, 4, 2, 1, 4, 3], t=collect(range(0, 2; length=12)),
    g=repeat(["u", "v", "w"], 4), day=[1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6],
    tt=collect(1.0:12), area=["a", "b", "c", "d", "e", "f", "g", "a", "e", "b", "c", "d"],
    from=TERM_EDGES[1], to=TERM_EDGES[2], y=sin.(1:12) ./ 2)
# Graph areas a..h sorted; {a, b, c, d, h} and {e, f} are components with
# `phi` order a, b, c, d, h, e, f; "g" is an island; "h" has no rows.
const TERM_PHI_AREAS = ["a", "b", "c", "d", "h", "e", "f"]

function term_fixture(model)
    sb = SBBRMI(model; mod=@__MODULE__)
    d = brm_descriptor(sb)
    m = stan_instantiate(sb).model
    names = BS.param_names(m; include_tp=true, include_gq=true)
    unc = BS.param_unc_names(m)
    rng = BS.StanRNG(m, 5)
    constrain(u) = permutedims(BS.param_constrain(m, u; include_tp=true, include_gq=true, rng))
    C = reduce(vcat, [constrain(0.3 .* randn(Xoshiro(s), length(unc))) for s in 1:4])
    (; d, names, unc, constrain, C)
end
term_output(f, name) = only(o for o in f.d.outputs if o.name === name)
term_tree(f, C, name) = brm_output_tree(f.d, C, f.names; logical=term_output(f, name))
term_row(f, C, name) = vec(parent(term_tree(f, C, name)))
# Each unconstrained coordinate of `carrier` moved by one from `base`: the
# labels of the one tree cell that changes, and the constrained draw.
function term_one_hot(f, carrier, axes; base=zeros(length(f.unc)))
    positions = findall(n -> startswith(n, string(carrier, ".")), f.unc)
    @test !isempty(positions)
    before = selectdim(parent(term_tree(f, f.constrain(base), carrier)), 1, 1)
    map(positions) do k
        u = copy(base)
        u[k] += 1.0
        C = f.constrain(u)
        tree = term_tree(f, C, carrier)
        cell = only(findall(selectdim(parent(tree), 1, 1) .!= before))
        labels = map((a, i) -> coords(tree, a)[i], axes, Tuple(cell))
        (; labels, C)
    end
end
term_changed(f, C, C0, value) = findall(!=(0), term_row(f, C, value) .- term_row(f, C0, value))

@testset "formula-term parameters are labelled by what their elements mean" begin
    D = TERM_DATA
    f = term_fixture(@brm TERM_DATA begin
        mu ~ 1 + s(x) + t2(x, z) + mo(c) + hsgp(t; k=5) + hsgp(t, z; k=(3, 2)) +
             hsgp(x; k=4, by=g) + rw(day) + dar(tt) + cdar(day; by=g) +
             car(area; edges=(from, to), type=:bym2)
        y .~ Normal.(mu, 1.0)
    end)
    (; d, names, C) = f
    zero_u = zeros(length(f.unc))

    @testset "mo increments: :step, the level each moves into" begin
        o = term_output(f, :mo_c_simplex_incr)
        tree = brm_output_tree(d, C, names; logical=o)
        @test coords(tree, :step) == [2, 3, 4]
        r = brm_term_coordinates(d, :mu, names; term=:mo_c, parameter=:simplex)
        @test parent(tree) == C[:, r.coordinates]
        @test Base.mightalias(parent(tree), C)
        # The design column of a row at level c is the sum of the increments
        # into levels 2..c.
        design = parent(term_tree(f, C, :mo_c))
        for i in eachindex(D.c)
            @test design[:, i] ≈ vec(sum(parent(tree)[:, coords(tree, :step) .<= D.c[i]];
                                         dims=2, init=0.0))
        end
        perm = reverse(eachindex(names))
        moved = brm_output_tree(d, C[:, perm], names[perm]; logical=o)
        @test coords(moved, :step) == [4, 3, 2]
        @test parent(moved) == reverse(parent(tree); dims=2)
    end

    @testset "hsgp: :basis positions and :input length scales" begin
        for (term, n) in ((:hsgp_t, 5), (:hsgp_t_z, 6))
            tree = term_tree(f, C, Symbol(term, :_beta_raw))
            @test coords(tree, :basis) == 1:n
            r = brm_term_coordinates(d, :mu, names; term, parameter=:basis_weights)
            @test parent(tree) == C[:, r.coordinates]
            @test coords(term_tree(f, C, Symbol(term, :_sqrt_spd)), :basis) == 1:n
        end
        @test coords(term_tree(f, C, :hsgp_t_rho), :input) == [:t]
        @test coords(term_tree(f, C, :hsgp_t_z_rho), :input) == [:t, :z]
    end

    @testset "grouped hsgp: :level × :basis" begin
        for name in (:zflat_hsgpw_x_g, :b_hsgpw_x_g, :hsgp_x_by_g_beta_scaled)
            tree = term_tree(f, C, name)
            @test coords(tree, :level) == ["u", "v", "w"]
            @test coords(tree, :basis) == 1:4
            @test size(parent(tree)) == (4, 3, 4)
            @test Base.mightalias(parent(tree), C)
        end
        # The standardized draw and its levels × basis block agree cell by cell,
        # though one is a flat vector (basis fastest) and one a matrix.
        @test parent(term_tree(f, C, :zflat_hsgpw_x_g)) == parent(term_tree(f, C, :b_hsgpw_x_g))
        # One standardized weight moves only its own level's rows.
        for (; labels, C) in term_one_hot(f, :zflat_hsgpw_x_g, (:level, :basis))
            rows = term_changed(f, C, f.constrain(zero_u), :hsgp_x_by_g)
            @test !isempty(rows)
            @test all(==(first(labels)), D.g[rows])
        end
        # Fitted coordinate order, whatever the name order.
        perm = shuffle(Xoshiro(3), eachindex(names))
        @test parent(brm_output_tree(d, C[:, perm], names[perm];
            logical=term_output(f, :zflat_hsgpw_x_g))) == parent(term_tree(f, C, :zflat_hsgpw_x_g))
    end

    @testset "s and t2: :basis and :penalty" begin
        for (name, axis, labels) in ((:s_x_b_fixed, :basis, 1:1), (:s_x_b_pen_raw, :basis, 1:8),
                                     (:s_x_b_pen, :basis, 1:8), (:s_x_sd_pen, :penalty, 1:1),
                                     (:t2_mu_x_z_b_fixed, :basis, 1:3),
                                     (:t2_mu_x_z_b_rr_raw, :basis, 1:9),
                                     (:t2_mu_x_z_b_nr, :basis, 1:6),
                                     (:t2_mu_x_z_sd_pen, :penalty, [:rr, :rn, :nr]))
            o = term_output(f, name)
            tree = brm_output_tree(d, C, names; logical=o)
            @test coords(tree, axis) == labels
            @test parent(tree) == C[:, brm_output_coordinates(o, names)]
        end
        # Each t2 penalty scale scales the block it is named for, and only it.
        base = copy(zero_u)
        base[findall(n -> occursin(r"^t2_mu_x_z_b_(rr|rn|nr)_raw\.", n), f.unc)] .= 1.0
        C0 = f.constrain(base)
        for (; labels, C) in term_one_hot(f, :t2_mu_x_z_sd_pen, (:penalty,); base)
            moved = [block for block in (:rr, :rn, :nr)
                     if term_row(f, C, Symbol(:t2_mu_x_z_b_, block)) !=
                        term_row(f, C0, Symbol(:t2_mu_x_z_b_, block))]
            @test moved == [only(labels)]
        end
    end

    @testset "walks: :step on the fitted grid, cdar :level × :step" begin
        @test coords(term_tree(f, C, :rw_mu_day_z), :step) == [2.0, 3.0, 4.0, 5.0, 6.0]
        @test coords(term_tree(f, C, :dar_mu_tt_z), :step) == D.tt[2:end]
        cdar_tree = term_tree(f, C, :cdar_mu_day_eta)
        @test coords(cdar_tree, :level) == ["u", "v", "w"]
        @test coords(cdar_tree, :step) == 1:6
        # A fit appends no steps and redraws no level: empty, still named.
        @test size(parent(term_tree(f, C, :rw_mu_day_z_new))) == (4, 0)
        @test size(parent(term_tree(f, C, :cdar_mu_day_eta_new))) == (4, 3, 0)
        @test size(parent(term_tree(f, C, :cdar_mu_day_eta_lev))) == (4, 0, 6)
        C0 = f.constrain(zero_u)
        # An innovation moves its walk from the step it is labelled with on.
        for (carrier, value, time) in ((:rw_mu_day_z, :rw_mu_day, D.day),
                                       (:dar_mu_tt_z, :dar_mu_tt, D.tt))
            for (; labels, C) in term_one_hot(f, carrier, (:step,))
                @test term_changed(f, C, C0, value) == findall(>=(only(labels)), time)
            end
        end
        # A cdar innovation moves only its level's path, from its step on.
        for (; labels, C) in term_one_hot(f, :cdar_mu_day_eta, (:level, :step))
            level, step = labels
            @test term_changed(f, C, C0, :cdar_mu_day) ==
                findall(i -> D.g[i] == level && D.day[i] >= step, eachindex(D.g))
        end
        perm = reverse(eachindex(names))
        @test parent(brm_output_tree(d, C[:, perm], names[perm];
            logical=term_output(f, :cdar_mu_day_eta))) == parent(cdar_tree)
        chains = brm_output_tree(d, [C, C[1:2, :]], names; logical=term_output(f, :cdar_mu_day_eta))
        @test coords(chains, :chain) == 1:2
        @test coords(parent(chains)[2], :level) == ["u", "v", "w"]
    end

    @testset "car: :level by area" begin
        areas = ["a", "b", "c", "d", "e", "f", "g", "h"]
        @test coords(term_tree(f, C, :car_mu_area_effects), :level) == areas
        @test coords(term_tree(f, C, :car_mu_area_theta), :level) == areas
        @test coords(term_tree(f, C, :car_mu_area_phi), :level) == TERM_PHI_AREAS
        # Each row reads its own area's effect.
        effects = term_tree(f, C, :car_mu_area_effects)
        @test parent(term_tree(f, C, :car_mu_area)) ==
            parent(effects)[:, [findfirst(==(a), areas) for a in D.area]]
        # A structured or unstructured coordinate moves only its own area.
        for carrier in (:car_mu_area_phi, :car_mu_area_theta)
            for (; labels, C) in term_one_hot(f, carrier, (:level,))
                moved = term_tree(f, C, :car_mu_area_effects)
                @test coords(moved, :level)[findall(!iszero, vec(parent(moved)))] == [only(labels)]
            end
        end
    end

    @testset "term values: :observation" begin
        for name in (:s_x, :t2_mu_x_z, :mo_c, :hsgp_t, :hsgp_x_by_g, :rw_mu_day, :dar_mu_tt,
                     :cdar_mu_day, :car_mu_area)
            @test coords(term_tree(f, C, name), :observation) == 1:12
        end
    end

    # Every sampled output of this model has a tree, and so does every term
    # carrier among its transformed parameters.
    for o in d.outputs
        o.kind === :parameter || (o.kind === :transformed_parameter && !isempty(o.predictors)) ||
            continue
        @test coords(brm_output_tree(d, C, names; logical=o), :draw) == 1:4
    end
end

@testset "formula-term parameter variants are labelled too" begin
    D = TERM_DATA
    f = term_fixture(@brm TERM_DATA begin
        mu ~ 1 + rw(day; sum_to_zero = true) + car(area; edges=(from, to), type=:icar, scaled=true) +
             hsgp(x; k=3, by=g) + hsgp(t, z; k=(2, 2), iso=false) + mo1(c)
        log(sd(hsgp(x))) ~ 1 + (1 | g)
        log(length_scale(hsgp(x))) ~ 1 + (1 | g)
        nu ~ 1 + rw(day; order = 2, sum_to_zero = true) + rw(tt; order = 2) +
             car(area; edges=(from, to), type=:icar)
        y .~ Normal.(mu, exp.(nu))
    end)
    (; d, names, C) = f
    zero_u = zeros(length(f.unc))
    C0 = f.constrain(zero_u)

    @testset "mo1 increments: :step" begin
        @test coords(term_tree(f, C, :mo1_c_simplex_incr), :step) == [2, 3, 4]
    end

    @testset "hsgp: per-axis length scales and hyper-predictor levels" begin
        @test coords(term_tree(f, C, :hsgp_t_z_rho), :input) == [:t, :z]
        for name in (:hsgp_x_by_g_z_rho, :hsgp_x_by_g_z_sigma, :hsgp_x_by_g_rho_vec,
                     :hsgp_x_by_g_sigma_vec, :hsgp_x_by_g_r_rho, :hsgp_x_by_g_eta_sigma)
            @test coords(term_tree(f, C, name), :level) == ["u", "v", "w"]
        end
        # With a hyper-predictor every level has its own spectral densities.
        spd = term_tree(f, C, :hsgp_x_by_g_sqrt_spd)
        @test (coords(spd, :level), coords(spd, :basis)) == (["u", "v", "w"], 1:3)
        # A level's hyper effect moves that level's rows only (weights held at one).
        base = copy(zero_u)
        base[findall(n -> startswith(n, "zflat_hsgpw_x_g."), f.unc)] .= 1.0
        B0 = f.constrain(base)
        for carrier in (:hsgp_x_by_g_z_rho, :hsgp_x_by_g_z_sigma)
            for (; labels, C) in term_one_hot(f, carrier, (:level,); base)
                rows = term_changed(f, C, B0, :hsgp_x_by_g)
                @test !isempty(rows)
                @test all(==(only(labels)), D.g[rows])
            end
        end
    end

    @testset "sum-to-zero and order-2 walks" begin
        # An order-1 sum-to-zero walk's standardized value at a step is that
        # step's own value.
        @test coords(term_tree(f, C, :rw_mu_day_phi), :step) == 1.0:6.0
        for (; labels, C) in term_one_hot(f, :rw_mu_day_phi, (:step,))
            @test term_changed(f, C, C0, :rw_mu_day) == findall(==(only(labels)), D.day)
        end
        @test coords(term_tree(f, C, :rw_nu_day_basis), :basis) == 1:6
        @test coords(term_tree(f, C, :rw_nu_tt_z), :step) == D.tt[2:end]
    end

    @testset "ICAR fields: scaled islands and plain fields" begin
        @test coords(term_tree(f, C, :car_mu_area_theta), :level) == ["g"]
        @test coords(term_tree(f, C, :car_mu_area_phi), :level) == TERM_PHI_AREAS
        @test coords(term_tree(f, C, :car_nu_area_phi), :level) == TERM_PHI_AREAS
        for (; labels, C) in term_one_hot(f, :car_mu_area_theta, (:level,))
            moved = term_tree(f, C, :car_mu_area_effects)
            @test coords(moved, :level)[findall(!iszero, vec(parent(moved)))] == [only(labels)]
        end
    end

    # Every sampled output of this model has a tree, and so does every term
    # carrier among its transformed parameters.
    for o in d.outputs
        o.kind === :parameter || (o.kind === :transformed_parameter && !isempty(o.predictors)) ||
            continue
        @test coords(brm_output_tree(d, C, names; logical=o), :draw) == 1:4
    end
end

# `cor = multigroup(...)`: the weights live on an inducing grid every level
# shares (rows numbered as coordinate transport's `point = r`), and the level
# weights the grid interpolates are levels × basis.
const TERM_MG_DATA = merge(TERM_DATA, (; sx=[0.1, 0.7, 0.4], sy=[0.3, 0.2, 0.9]))
@testset "multigroup hsgp: inducing-grid points and level weights" begin
    f = term_fixture(@brm TERM_MG_DATA begin
        mu ~ 1 + hsgp(t; k=5, by=g, cor=multigroup((sx, sy); k=4))
        y .~ Normal.(mu, 1.0)
    end)
    (; d, names, C) = f
    for name in (:zflat_hsgpw_t_g, :b_hsgpw_t_g)
        tree = term_tree(f, C, name)
        @test (coords(tree, :point), coords(tree, :basis)) == (1:16, 1:5)
        @test Base.mightalias(parent(tree), C)
    end
    # The flat draw (basis fastest) and its points × basis block agree cell by
    # cell; the block is 16 × 5, so a transposed layout could not.
    @test parent(term_tree(f, C, :zflat_hsgpw_t_g)) == parent(term_tree(f, C, :b_hsgpw_t_g))
    for name in (:hsgp_t_by_g_beta_level, :hsgp_t_by_g_beta_scaled)
        tree = term_tree(f, C, name)
        @test (coords(tree, :level), coords(tree, :basis)) == (["u", "v", "w"], 1:5)
    end
    # Every output has a tree.
    for o in d.outputs
        o.kind === :parameter || (o.kind === :transformed_parameter && !isempty(o.predictors)) ||
            continue
        @test coords(brm_output_tree(d, C, names; logical=o), :draw) == 1:4
    end
end

# A spatial × periodic `hsgp` (`periodic = month`) samples one spatial length
# scale its spatial axes share and one periodic one; a plain periodic basis has
# a cosine and a sine column per harmonic.
const TERM_SP_DATA = (; east=[-0.8, 0.1, 0.9], north=[0.2, -0.6, 0.7],
    month=[1.0, 2.0, 4.0, 6.0, 8.0, 10.0, 12.0], cell_pos=[1, 2, 3, 1, 2, 3, 2], y=zeros(7))
@testset "spatial × periodic hsgp: :kernel length scales, :input copies, :basis weights" begin
    f = term_fixture(@brm TERM_SP_DATA begin
        mu ~ 0 + hsgp(east, north, month; periodic=:month, period=12.0,
                      k=(2, 3, 2), domain=((-2.0, 2.0), (-2.0, 2.0)),
                      orthogonal_to=:intercept, at=cell_pos) +
             hsgp(month; k=2, cov=:periodic, period=12.0)
        y .~ Normal.(mu, 1.0)
    end)
    (; d, names, C) = f
    rho = term_tree(f, C, :hsgp_east_north_month_rho)
    @test coords(rho, :kernel) == [:space, :period]
    copies = term_tree(f, C, :hsgp_east_north_month_rho_space)
    @test coords(copies, :input) == [:east, :north]
    # Both spatial axes read the length scale labelled `:space`.
    @test all(==(parent(rho)[:, 1]), eachcol(parent(copies)))
    for (name, n) in ((:hsgp_east_north_month_beta_raw, 24), (:hsgp_east_north_month_space_scale, 6),
                      (:hsgp_east_north_month_period_scale, 4), (:hsgp_month_beta_raw, 4),
                      (:hsgp_month_sqrt_spd, 4))
        @test coords(term_tree(f, C, name), :basis) == 1:n
    end
    for o in d.outputs
        o.kind === :parameter || (o.kind === :transformed_parameter && !isempty(o.predictors)) ||
            continue
        @test coords(brm_output_tree(d, C, names; logical=o), :draw) == 1:4
    end
end

@testset "RK values retain individual draw storage" begin
    rk = RKBRMI(@brm (; x=[0.2, -0.3, 0.4], y=[0.1, 0.2, -0.1]) begin
        theta ~ Normal(0, 1)
        mu = theta .+ x
        y .~ Normal.(mu, 1)
    end)
    U = reshape([-0.1, 0.2, 0.5], 1, :)
    raw = rk_draw_values(rk, U, (:theta, :mu))
    saved = rk_draw_tree(raw)
    @test parent(saved.theta) === raw.theta
    @test all(parent(leaf) === value for (leaf, value) in zip(parent(saved.mu), raw.mu))
    @test coords(saved.theta, :draw) == 1:3
    tree = rk_draw_tree(rk, U, (:theta, :mu))
    @test parent(tree.theta) == raw.theta
    @test [parent(leaf) for leaf in parent(tree.mu)] == raw.mu
    @test coords(first(parent(tree.mu)), :element) == 1:3
    chains = rk_draw_tree(rk, [U, view(U, :, 1:2)], (:theta,))
    @test coords(chains, :chain) == 1:2
    @test parent(parent(chains)[2].theta) == raw.theta[1:2]
end

@testset "RK plate outputs are labelled by cell" begin
    rk = RKBRMI(@brm (; dose=[1.0, 2.0], t=[[0.5, 1.0], [0.25, 1.5, 2.0]],
            y=[[0.9, 0.8], [1.7, 1.1, 0.9]]) begin
        log_k ~ Normal(0, 0.5)
        @plate for i in eachindex(dose)
            conc[i] = dose[i] .* exp.(-exp(log_k) .* t[i])
            total[i] = sum(conc[i])
            grid[i] = hcat(conc[i], 2.0 .* conc[i])
            y[i] .~ Normal.(conc[i], 0.5)
        end
    end)
    U = reshape([-0.1, 0.2, 0.5], 1, :)
    names = (:conc, :total, :grid, :log_k)
    raw = rk_draw_values(rk, U, names)
    tree = rk_draw_tree(rk, U, names)
    # Vector cells: :draw, :cell, :element, over the values `rk_draw_values` gives.
    @test coords(tree.conc, :draw) == 1:3
    conc = parent(tree.conc)[2]
    @test coords(conc, :cell) == 1:2
    @test coords(parent(conc)[2], :element) == 1:3
    @test parent(parent(conc)[2]) == raw.conc[2][2]
    # Number cells: :draw, :cell.
    total = parent(tree.total)[3]
    @test coords(total, :cell) == 1:2
    @test parent(total) == raw.total[3]
    # Matrix cells: :draw, :cell, :row, :column.
    grid = parent(parent(tree.grid)[1])[2]
    @test coords(grid, :row) == 1:3
    @test coords(grid, :column) == 1:2
    @test parent(grid) == raw.grid[1][2]
    # A value that is not a plate output keeps its labels.
    @test parent(tree.log_k) == raw.log_k
    # Per chain, as for any value.
    chains = rk_draw_tree(rk, [U, view(U, :, 1:2)], (:conc,))
    @test coords(chains, :chain) == 1:2
    # A saved result holds only shapes: nested values raise, naming the other form.
    @test_throws "rk_draw_tree(rk, U, names) labels the cells" rk_draw_tree(raw)
    @test parent(parent(rk_draw_tree((; total=raw.total)).total)[1]) == raw.total[1]
end

@testset "draw trees over a fitted hierarchical model" begin
    (; d, problem, U, C, names) = fitted_fixture()
    @test all(all(isfinite, c) for c in C)
    original = copy(C[1])
    tree = brm_output_tree(d, C[1], names; logical=:mu)
    @test parent(parent(tree)) === C[1]
    @test parent(tree) == brm_output_draws(d, C[1], names; logical=:mu)
    @test coords(tree, :observation) == 1:length(DATA.y)
    @test C[1] == original

    # These values come from compiled Stan at fitted draws. A data-calibrated
    # scalar must not break the row labels of a transform or its plain alias.
    for (logical, expected) in (
            (:log_T, median(DATA.y) .+ parent(tree)),
            (:mu_ref, median(DATA.y) .+ parent(tree)),
            (:mu_sum, log.(exp.(median(DATA.y) .+ parent(tree)) .+ exp.(parent(tree)))))
        derived = brm_output_tree(d, C[1], names; logical)
        @test coords(derived, :observation) == 1:length(DATA.y)
        @test parent(derived) ≈ expected
        @test parent(derived) == brm_output_draws(d, C[1], names; logical)
        @test Base.mightalias(parent(derived), C[1])
        derived_chains = brm_output_tree(d, [C[1], view(C[2], 1:2, :)], names; logical)
        pooled = Tables.columntable(TreeTable(nanquantile(derived_chains, (mid=0.5,);
            dims=(:chain, :draw))))
        reference = vcat(brm_output_draws(d, C[1], names; logical),
            brm_output_draws(d, C[2][1:2, :], names; logical))
        @test pooled.mid == [median(reference[:, j]) for j in axes(reference, 2)]
    end

    # Permuting a caller's coordinates must permute its labels with them.
    order = reverse(eachindex(names))
    reversed = brm_output_tree(d, view(C[1], :, order), names[order]; logical=:mu)
    @test coords(reversed, :observation) == reverse(1:length(DATA.y))
    @test parent(reversed) == reverse(parent(tree); dims=2)
    beta = only(o for o in d.outputs if o.component === :coefficients && !isnothing(o.labels))
    coefficients = brm_output_tree(d, C[1], names; logical=beta)
    @test coords(coefficients, :coefficient) == beta.labels
    @test Base.mightalias(parent(coefficients), C[1])
    @test_throws ArgumentError brm_output_tree(d, C[1], names; logical=beta, role=:membership)
    # Every sampled parameter of this model is reachable for diagnostics.
    for output in brm_outputs(d; kind=:parameter)
        post = brm_output_tree(d, C, names; logical=output)
        numeric = TreeActualArray(post; dims=:draw, align=:truncate_min)
        selected = brm_output_coordinates(output, names)
        @test sort(vec(reshape(Array(numeric), size(numeric, 1), 2, :)[:, 1, :])) ==
              sort(vec(C[1][1:size(numeric, 1), selected]))
    end

    bands = nanquantile(tree, (lo=0.025, mid=0.5, hi=0.975); dims=:draw)
    columns = Tables.columntable(TreeTable(bands))
    @test columns.observation == 1:length(DATA.y)
    for (key, p) in pairs((lo=0.025, mid=0.5, hi=0.975))
        @test getproperty(columns, key) ≈ [quantile(parent(tree)[:, j], p) for j in axes(parent(tree), 2)] atol=1e-12 rtol=1e-12
    end
    @test AlgebraOfVega.data(TreeTable(bands)) !== nothing

    chain_inputs = [C[1], view(C[2], 1:2, :)]
    chains = brm_output_tree(d, chain_inputs, names; logical=:mu)
    @test coords(chains, :chain) == 1:2
    @test Base.mightalias(parent(parent(chains)[2]), C[2])
    pooled = nanquantile(chains, (mid=0.5,); dims=(:chain, :draw))
    pooled_columns = Tables.columntable(TreeTable(pooled))
    @test pooled_columns.mid == [median(vcat(parent(tree)[:, j], parent(parent(chains)[2])[:, j]))
                                for j in axes(parent(tree), 2)]
    numeric = TreeActualArray(chains; dims=:draw, align=:truncate_min)
    @test size(numeric) == (2, 2, length(DATA.y))
    @test numeric[1, 2, 3] == parent(parent(chains)[2])[1, 3]

    # Different grouping cardinalities remain ragged; no padding or stacking.
    raw = brm_ranef_draws(d, C[1], names)
    ranef = brm_ranef_tree(d, C[1], names)
    saved_ranef = brm_ranef_tree(raw)
    @test parent(first(parent(saved_ranef)).effects) === first(raw).effects
    @test parent(first(parent(saved_ranef)).sd) === first(raw).sd
    @test parent(first(parent(saved_ranef)).cor) === first(raw).cor
    @test length(parent(ranef)) == 2
    @test sort(length.(getproperty.(raw, :levels))) == [2, 3]
    @test sort(length.(getproperty.(raw, :margins))) == [1, 2]
    for (entry, leaf) in zip(raw, parent(ranef))
        @test coords(leaf.effects, :level) == entry.levels
        @test coords(leaf.effects, :margin) == entry.margins
        @test coords(leaf.cor, :margin2) == entry.margins
        @test parent(leaf.effects) == entry.effects
        @test parent(leaf.sd) == entry.sd
        @test parent(leaf.cor) == entry.cor
        if length(entry.margins) == 2
            # This two-margin block emits its effects as an existing carrier.
            @test Base.mightalias(parent(leaf.effects), C[1])
        end
        @test !Base.mightalias(entry.effects, C[1])
        # Compiled Stan's effects are an independent oracle for the sampled
        # standardized carrier's level/margin placement.
        output = only(o for o in brm_outputs(d; component=:standardized, kind=:parameter)
                      if o.declaration.target === entry.binding)
        z = brm_output_tree(d, C[1], names; logical=output)
        @test coords(z, :level) == entry.levels
        if length(entry.margins) == 1
            @test parent(z) .* entry.sd ≈ entry.effects[:, :, 1]
        else
            for i in axes(C[1], 1)
                covariance_factor = Diagonal(entry.sd[i, :]) * cholesky(Symmetric(entry.cor[i, :, :])).L
                @test parent(z)[i, :, :] * covariance_factor' ≈ entry.effects[i, :, :]
            end
        end
    end
    @test coords(brm_ranef_tree(d, C, names), :chain) == 1:2

    predicted = brm_predictive_draws(d, U[1]; problem, seed=10)
    predictive = brm_predictive_tree(d, predicted)
    @test parent(predictive.y) === predicted.y
    @test coords(predictive.y, :observation) == 1:length(DATA.y)
    @test parent(brm_predictive_tree(d, U[1]; problem, seed=10).y) == predicted.y
    predictive_chains = brm_predictive_tree(d, U; problem, seed=10)
    @test coords(predictive_chains, :chain) == 1:2
    @test parent(parent(predictive_chains)[1].y) == predicted.y

    grid = brm_prediction_grid(d; focal=[:x => [-0.5, 0.5]], fixed=(; g="west", h="B"))
    conditional = brm_conditional_draws(d, U[1], grid; focal=:x)
    labelled = brm_conditional_tree(conditional)
    @test parent(labelled.draws) === conditional.draws
    @test coords(labelled.draws, :grid) == [(; x=-0.5), (; x=0.5)]
    @test parent(brm_conditional_tree(d, U[1], grid; focal=:x,
                                    problem=conditional.problem).draws) == conditional.draws
    conditional_chains = brm_conditional_tree(d, U, grid; focal=:x,
                                             problem=conditional.problem)
    @test coords(conditional_chains.draws, :chain) == 1:2
    @test parent(first(parent(conditional_chains.draws))) == conditional.draws

    # Construction costs depend on metadata, never on the number of draws.
    backing = zeros(100_000, length(names))
    brm_output_tree(d, backing, names; logical=:mu)
    bytes = @allocated brm_output_tree(d, backing, names; logical=:mu)
    @info "zero-copy output construction" bytes backing_bytes=sizeof(backing)
    @test bytes < 100_000
    @test bytes < sizeof(backing) ÷ 10
end

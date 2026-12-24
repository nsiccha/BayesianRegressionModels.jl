# Seeded new levels through the same vectorized reader a consumer prepares.
using Test, Random, LinearAlgebra, Serialization, Statistics
include(joinpath(@__DIR__, "testset_filter.jl"))
using BayesianRegressionModels, Distributions, ReactiveKernelsPPL
import ReactiveKernels as RK
# `entry_data`, `entry_kernel` and `rk_new_population_query` split the data off with the
# C++ back end, also when the kernel runs in Julia.
using ReactiveKernelsCpp
const BRM = BayesianRegressionModels

gaussian = @brm begin
    sigma ~ Exponential(1)
    mu ~ 1 + x + (1 + x | p | subject)
    y .~ Normal.(mu, sigma)
end
independent = @brm begin
    mu ~ 1 + x + (1 + x || subject)
    y .~ Normal.(mu, 1.0)
end
student = @brm begin
    sigma ~ Exponential(1)
    nu ~ Gamma(2, 3)
    mu ~ 1 + x + (1 + x | p | subject)
    ranef(:, p) ~ TDist(nu)
    y .~ Normal.(mu, sigma)
end
curves = @brm begin
    sigma ~ Exponential(1)
    mu ~ 1 + (1 | subject) + hsgp(x; by=series, k=4, c=2.0)
    log(sd(hsgp(x))) ~ 1 + (1 | series)
    log(length_scale(hsgp(x))) ~ 1 + (1 | series)
    y .~ Normal.(mu, sigma)
end
membership = @brm begin
    sigma ~ Exponential(1)
    mu ~ 1 + (1 | mm(g1, g2))
    y .~ Normal.(mu, sigma)
end
const training = (; subject=[1,1,2,2,3,3], series=[1,1,2,2,3,3],
    x=[0.,0.2,0.4,0.6,0.8,1.], y=[0.,1.,0.,1.,0.,1.])
const seed = 19

function read_mu(rk, binder, design, U, effects; schedule=(;))
    bound = binder(design)
    have = (:unconstrained, keys(effects)..., keys(bound)...)
    scalar = RK.prepare(rk.model.spec; have, want=:mu, bound)
    batch = RK.vectorize(scalar; batched=(:unconstrained, keys(effects)...), schedule...)
    result = Base.invokelatest(batch, U, values(effects)...)
    result isa Tuple ? only(result) : result
end

# The Student-t declarations draw one variate per element in column-major order.
site_draws(rng, law, dims...) = map(_ -> rand(rng, law), CartesianIndices(dims))

function keyed_normals(group, site, position, dims...)
    ext = Base.get_extension(BRM, :BayesianRegressionModelsReactiveKernelsExt)
    key = reinterpret(Int64, ext._rk_population_key(seed, (group,), site))
    k = RK.random_fold(key, reinterpret(Int64, UInt64(position)))
    reshape(RK.random_normals(k, 0, prod(dims)), dims)
end

# An independent calculation given the same random innovations. Its transform
# uses constrained fit parameters and an explicit per-subject scale mixture.
function expected_effects(rk, u, n, d; heavy)
    c = constrain(rk.model.layout, u)
    function rng(name)
        key = Base.get_extension(BRM, :BayesianRegressionModelsReactiveKernelsExt)._rk_population_key(seed, (:subject,), name)
        Xoshiro(UInt128(key) << 64 | UInt128(d))
    end
    site = Symbol("b_p_subject.z")
    z = heavy ? site_draws(rng(site), Normal(), n, 2) :
        keyed_normals(:subject, site, d, n, 2)
    e = z * transpose(Diagonal(c.b_p_subject.tau) * c.b_p_subject.L)
    if heavy
        w = site_draws(rng(Symbol("b_p_subject.w")), InverseGamma(c.nu / 2, c.nu / 2), n)
        e .*= sqrt.(w)
    end
    e
end

@stestset "fitted Gaussian and Student-t laws at absolute draw positions" begin
    for (builder, heavy) in ((gaussian,false), (student,true))
        rk = RKBRMI(builder(training))
        binder = rk_design_binder(rk; resample_groups=(:subject,))
        U = randn(Xoshiro(31), rk.model.layout.total, 5) ./ 2
        if heavy
            @test_throws "b_p_subject" rk_new_population_query(binder, (; subject=[9]))
            @test_throws "Student-t" rk_new_population_keys(binder, seed)
        end
        positions = UInt64[1, 8, typemax(UInt64), 3, 5]
        for n in (2, 7)
            design = (; subject=collect(11:10+n), x=collect(range(0., 1.; length=n)), y=zeros(n))
            effects = rk_new_population_effects(binder, design, U; seed, draw_positions=positions)
            @test keys(effects) == keys(binder.level_inputs) == (:b_p_subject,)
            b = effects.b_p_subject
            @test size(b) == (n, 2, 5)
            for (j,d) in pairs(positions)
                @test b[:,:,j] ≈ expected_effects(rk, U[:,j], n, d; heavy)
            end
            changed = merge(design, (; x=reverse(design.x)))
            perm = [4,1,3]
            selected = rk_new_population_effects(binder, changed, U[:,perm]; seed,
                draw_positions=positions[perm])
            @test selected.b_p_subject == b[:,:,perm]
            @test rk_new_population_effects(binder, design, U; seed=seed+1,
                draw_positions=positions).b_p_subject != b
            zeros_b = (; b_p_subject=zeros(size(b)))
            population = read_mu(rk,binder,design,U,zeros_b)
            mu = read_mu(rk,binder,design,U,effects)
            @test mu ≈ population .+ b[:,1,:] .+ design.x .* b[:,2,:]
            @test mu ≈ read_mu(rk,binder,design,U,effects;
                schedule=(; schedule=RK.NativeScheduling(chunk_size=2)))
            @test size(rk_new_population_effects(binder,design,U[:,1:0];seed).b_p_subject) == (n,2,0)
            @test_throws DimensionMismatch rk_new_population_effects(binder,design,U;seed,draw_positions=[1])
            @test_throws ArgumentError rk_new_population_effects(binder,design,U;seed,draw_positions=0:4)
        end
    end
end

@stestset "new levels follow the fitted bivariate Gaussian law" begin
    fit = RKBRMI(gaussian(training))
    binder = rk_design_binder(fit; resample_groups=:subject)
    u = fill(0.35, fit.model.layout.total)
    params = constrain(fit.model.layout, u).b_p_subject
    rho = (params.L * params.L')[1, 2]
    # Many levels per position exercise both the counter and the draw key.
    U = repeat(u, 1, 128)
    b = rk_new_population_effects(binder, (; subject=collect(1:256)), U; seed).b_p_subject
    x, y = (vec(b[:, i, :]) ./ params.tau[i] for i in 1:2)
    @test maximum(abs, (mean(x), mean(y))) < 0.03
    @test var(x) ≈ 1.0 atol=0.04
    @test var(y) ≈ 1.0 atol=0.04
    @test cor(x, y) ≈ rho atol=0.03
end

@stestset "independent Gaussian intercepts and slopes in the same grouping" begin
    rk = RKBRMI(independent(training))
    binder = rk_design_binder(rk; resample_groups=(:subject,))
    U = randn(Xoshiro(15), rk.model.layout.total, 2)
    design = (; subject=[8,9], x=[0.2,0.5], y=zeros(2))
    effects = rk_new_population_effects(binder, design, U; seed)
    @test keys(effects) == keys(binder.level_inputs)
    @test length(effects) == 2
    q = rk_new_population_query(binder, design)
    streams = rk_new_population_keys(binder, seed)
    @test keys(q.sites) == keys(streams) == map(n -> Symbol(n, ".z"), keys(effects))
    @test length(unique(values(streams))) == 2
    @test only(values(entry_data(q).counts)) == 2
    draw = RK.prepare(entry_kernel(q))
    result = draw(U[:, 2], entry_data(q), streams, 2)
    @test keys(result) == keys(effects)
    @test all(result[k] ≈ effects[k][:, :, 2] for k in keys(result))
    for (name, effect) in pairs(effects)
        @test size(effect) == (2, 1, 2)
        for j in axes(U, 2)
            scale = only(constrain(rk.model.layout, U[:, j])[name].tau)
            @test effect[:, :, j] ≈ scale .* keyed_normals(:subject, Symbol(name, ".z"), j, 2, 1)
        end
    end
    @test all(isfinite, read_mu(rk, binder, design, U, effects))
end

@stestset "two groupings, standardized curve weights, scalar hyper effects and data-free fit" begin
    rk = RKBRMI(curves(training))
    U = randn(Xoshiro(49), rk.model.layout.total, 4) ./ 3
    d = (; subject=[21,22,23,24], series=[12,11,11,12], x=[0.2,0.7,0.9,0.1], y=zeros(4))
    groups = (:series,:subject)
    binder = rk_design_binder(rk; resample_groups=groups)
    e = rk_new_population_effects(binder,d,U;seed)
    @test keys(e) == keys(binder.level_inputs)
    @test size(e.b_subject) == (4,1,4)
    weights, scales = e[Symbol("hsgp_x.z")], e[Symbol("hsgp_x.sigma_z")]
    lengths = e[Symbol("hsgp_x.rho_z")]
    @test size(weights) == (2,4,4)
    @test size(scales) == (2,4)
    @test size(lengths) == (2,4)
    # One kernel draws both ordinary effects and the curve's vector and
    # matrix inputs. Only the two counts change when the groups change.
    q = rk_new_population_query(binder, (; subject=[1], series=[1]))
    data = entry_data(q)
    @test length(data.counts) == 2
    @test data.widths[Symbol("hsgp_x.z")] == 4
    @test isempty(intersect(keys(data.fitted), (:x, :x_fit, :y)))
    counts = (; b_subject=4, Symbol("hsgp_x.z") => 2)
    draw = RK.prepare(entry_kernel(q))
    result = draw(U[:, 1], merge(data, (; counts)), rk_new_population_keys(binder, seed), 1)
    @test keys(result) == keys(e)
    @test all(result[k] ≈ selectdim(e[k], ndims(e[k]), 1) for k in keys(e))
    for j in axes(U, 2)
        c = constrain(rk.model.layout, U[:, j])
        @test e.b_subject[:, :, j] ≈ c.b_subject.tau[1] .*
            keyed_normals(:subject, Symbol("b_subject.z"), j, 4, 1)
        @test weights[:, :, j] == keyed_normals(:series, Symbol("hsgp_x.z"), j, 2, 4)
        @test scales[:, j] == keyed_normals(:series, Symbol("hsgp_x.sigma_z"), j, 2)
        @test lengths[:, j] == keyed_normals(:series, Symbol("hsgp_x.rho_z"), j, 2)
    end
    tasks = map(([4,2], [1,3])) do J
        Threads.@spawn rk_new_population_effects(binder, d, U[:,J]; seed, draw_positions=J)
    end
    for (task, J) in zip(tasks, ([4,2], [1,3]))
        part = fetch(task)
        @test all(part[n] == selectdim(e[n], ndims(e[n]), J) for n in keys(e))
    end
    @test all(isfinite, read_mu(rk,binder,d,U,e))
    state = brm_fitted_state(rk)
    free = RKBRMI(curves(d), state; resample_groups=groups)
    @test rk_new_population_effects(rk_design_binder(free; resample_groups=groups),d,U;seed) == e
    @test rk_new_population_effects(rk_design_binder(rk),training,U;seed) == (;)
end

# Opening a saved fit does not opt into resampling. A later binder may do so,
# and must recover the grouping inputs behind the frozen level sets without
# requiring training rows or binding each reporting design.
@stestset "new populations from saved fits opened without resampling" begin
    # Standardization saves the mean and scale. The columns leading to
    # them have no training rows to read when drawing new subjects.
    transformed = @brm begin
        shifted = x .+ 1
        squared = shifted .* shifted
        mu ~ 1 + standardize(squared) + (1 | subject)
        y .~ Normal.(mu, 1.0)
    end
    subset = map(v -> v[[6, 3, 5]], training)
    for builder in (gaussian, student, curves, transformed)
        groups = builder === curves ? (:series, :subject) : (:subject,)
        rk = RKBRMI(builder(training))
        buffer = IOBuffer()
        serialize(buffer, brm_fitted_state(rk))
        state = deserialize(seekstart(buffer))
        saved = deepcopy(state.fitted.values)
        free = RKBRMI(builder(subset), state)
        U = randn(Xoshiro(67), rk.model.layout.total, 3) ./ 3
        positions = [9, 2, 6]
        reference = rk_design_binder(rk; resample_groups=groups)
        binder = rk_design_binder(free; resample_groups=groups)
        for n in (1, 5)
            design = (; subject=collect(21:20+n), series=fill(11, n),
                x=collect(range(0.1; step=0.1, length=n)), y=zeros(n))
            expected = rk_new_population_effects(reference, design, U; seed,
                draw_positions=positions)
            grouping_only = NamedTuple{groups}(map(name -> design[name], groups))
            actual = rk_new_population_effects(binder, grouping_only, U; seed,
                draw_positions=positions)
            @test actual == expected
            @test isempty(binder.classes)
            @test rk_new_population_effects(binder, grouping_only, U[:, [3, 1]]; seed,
                draw_positions=positions[[3, 1]]) ==
                map(x -> selectdim(x, ndims(x), [3, 1]), expected)
            @test rk_new_population_effects(binder, grouping_only, U[:, 1:0]; seed) ==
                map(x -> selectdim(x, ndims(x), 1:0), expected)
        end
        # Also evaluate the fitted graph with the new effects. Frozen
        # coordinates and the new cohort's row count serve different roles.
        design = (; subject=[21, 22], series=[11, 12], x=[0.2, 0.7], y=zeros(2))
        expected = rk_new_population_effects(reference, design, U; seed)
        actual = rk_new_population_effects(binder, design, U; seed)
        @test read_mu(free, binder, design, U, actual) ==
            read_mu(rk, reference, design, U, expected)
        @test isequal(state.fitted.values, saved)
    end
end

# Opening with resampling changes the local shapes in the active layout.
# Posterior columns still pack the original fit, including its mixing weights.
@stestset "Reopening with a different number of levels keeps the fitted hyperparameters" begin
    fit = RKBRMI(student(training))
    state = brm_fitted_state(fit)
    smaller = (; subject=[9, 9], series=[1, 1], x=[0.0, 0.2], y=[0.1, 0.3])
    reopened = RKBRMI(student(smaller), state; resample_groups=:subject)
    @test reopened.model.layout.total != fit.model.layout.total
    binder = rk_design_binder(reopened; resample_groups=:subject)
    U = randn(Xoshiro(67), fit.model.layout.total, 3) ./ 3
    labels = (; subject=[11, 12, 12])
    J = [3, 1, 3]
    reference = rk_new_population_effects(
        rk_design_binder(fit; resample_groups=:subject), labels, U; seed)
    actual = rk_new_population_effects(binder, labels, U[:, J]; seed, draw_positions=J)
    @test size(actual.b_p_subject) == (2, 2, 3)
    @test actual.b_p_subject == reference.b_p_subject[:, :, J]
    for (j, d) in pairs(J)
        @test actual.b_p_subject[:, :, j] ≈ expected_effects(fit, U[:, d], 2, d; heavy=true)
    end
    @test isempty(binder.classes)
    empty = rk_new_population_effects(binder, labels, U[:, 1:0]; seed)
    @test size(empty.b_p_subject) == (2, 2, 0)
end

# One set of fitted readers per binder and one generated query per site
# at the current level counts. Changing times, covariates or the number
# of observations leaves both the query and the draws unchanged.
# See rk-new-populatio-8838a472 and rk-new-populatio-249be1bc.
@stestset "one prepared draw per binder, which reads a design only through its resampled level sets" begin
    ext = Base.get_extension(BRM, :BayesianRegressionModelsReactiveKernelsExt)
    # The shapes the design's own binding lays out, which the draw used to read.
    function bound_shapes(binder, design)
        layout = Dict(Symbol(join(p.path, ".")) => p.shape
            for p in parameter_metadata(assign_layout(BRM._rk_design_plan(binder, design))))
        map(s -> layout[s], binder.population.value.sites)
    end
    members = (; g1=["a","b","c","a"], g2=["b","c","a","c"], y=[0.,1.,0.,1.])
    cases = (
        (student, training, (:subject,), [
            (; subject=[31,32,33], x=[0.1,0.5,0.9], y=zeros(3)),
            (; subject=[9,5,5,9,2,9], x=collect(0.0:0.2:1.0), y=zeros(6))]),
        (curves, training, (:series, :subject), [
            (; subject=[21,22,23,24], series=[12,11,11,12], x=[0.2,0.7,0.9,0.1], y=zeros(4)),
            (; subject=[1,2,3], series=[4,5,6], x=[0.3,0.4,0.5], y=zeros(3))]),
        (membership, members, (:g1, :g2), [
            (; g1=["x","y"], g2=["y","x"], y=zeros(2)),
            (; g1=["p","q","r","p"], g2=["q","w","v","w"], y=zeros(4))]),
    )
    for (builder, data, groups, designs) in cases, design in designs
        rk = RKBRMI(builder(data))
        U = randn(Xoshiro(5), rk.model.layout.total, 3) ./ 3
        binder = rk_design_binder(rk; resample_groups=groups)
        e = rk_new_population_effects(binder, design, U; seed)
        @test keys(e) == keys(binder.level_inputs)
        # No full design binding, even on the first request.
        population = binder.population.value
        cached = population.cache[]
        @test length(cached.queries.normals) + length(cached.queries.student) == length(population.fresh)
        @test isempty(binder.classes)
        # The level-set cut needs no response, covariate or schedule columns.
        grouping_only = NamedTuple{groups}(map(name -> design[name], groups))
        @test rk_new_population_effects(binder, grouping_only, U; seed) == e
        shapes, _ = ext._rk_population_shapes(binder, population, design)
        @test shapes == bound_shapes(binder, design)
        sized = NamedTuple{population.sites}(shapes)
        for name in keys(e)
            site = name in population.groups ? first(population.locals[name]) : name
            @test size(e[name]) == (sized[site]..., size(U, 2))
        end
        # Other values and more rows with the same level sets: the same draw.
        other = map(v -> v isa Vector{Float64} ? 2 .* v .+ 1 : v, design)
        @test rk_new_population_effects(binder, other, U; seed) == e
        twice = map(v -> vcat(v, reverse(v)), design)
        @test rk_new_population_effects(binder, twice, U; seed) == e
        # Another seed, positions and a fresh binder.
        @test rk_new_population_effects(binder, design, U[:, [3, 1]]; seed,
            draw_positions=[3, 1]) == map(x -> selectdim(x, ndims(x), [3, 1]), e)
        @test rk_new_population_effects(binder, design, U; seed=seed+1) != e
        @test binder.population.value === population
        @test population.cache[] === cached
        @test rk_new_population_effects(rk_design_binder(rk; resample_groups=groups), design, U;
            seed) == e
        # The caller can reuse a previous design's buffers. The independent
        # request still has the original number of levels in each grouping.
        for column in values(grouping_only)
            fill!(column, first(column))
        end
        @test rk_new_population_effects(binder, twice, U; seed) == e
        @test population.cache[] === cached
    end
    rk = RKBRMI(curves(training))
    U = randn(Xoshiro(5), rk.model.layout.total, 3) ./ 3
    binder = rk_design_binder(rk; resample_groups=(:subject,))
    d = (; subject=[31,32,33], series=[1,2,3], x=[0.1,0.5,0.9], y=zeros(3))
    e = rk_new_population_effects(binder, d, U; seed)
    # An unseen level of a grouping the binder does not resample is
    # `binder(design)`'s refusal; the draw does not read that column.
    unseen = merge(d, (; series=[1,2,99]))
    @test_throws Exception binder(unseen)
    @test rk_new_population_effects(binder, unseen, U; seed) == e
    # The resampled grouping's column is the one the draw needs.
    @test_throws ArgumentError rk_new_population_effects(binder, Base.structdiff(d, (; subject=0)),
        U; seed)
end

# A missing member contributes zero to the row and has no level of its own.
# The same fitted reader serves designs with and without absent members.
@stestset "Weighted membership draws use only present labels" begin
    weighted = @brm begin
        sigma ~ Exponential(1)
        mu ~ 1 + (1 | mm(g1, g2; weights=(w1, w2)))
        y .~ Normal.(mu, sigma)
    end
    train = (; g1=["a","b","c","a","d"], g2=["b","c","a","d","c"],
        w1=[2.,1.,1.,3.,1.], w2=[1.,1.,3.,1.,1.], y=zeros(5))
    labels = (; g1=Union{Missing,String}["x",missing,"y"],
        g2=Union{Missing,String}["y","x",missing])
    design = (; labels..., w1=Union{Missing,Float64}[2.,missing,1.],
        w2=Union{Missing,Float64}[1.,4.,0.], y=zeros(3))
    complete = (; g1=["x","y"], g2=["y","x"])
    groups = (:g1, :g2)
    rk = RKBRMI(weighted(train))
    binder = rk_design_binder(rk; resample_groups=groups)
    U = randn(Xoshiro(67), rk.model.layout.total, 3) ./ 3
    effects = rk_new_population_effects(binder, labels, U; seed)
    b = only(values(effects))
    @test size(b) == (2,1,3)
    @test isempty(binder.classes)
    @test rk_new_population_effects(binder, complete, U; seed) == effects
    # The group-only helper draws the one shared table. A full replay
    # still requires selecting every membership column.
    one = rk_design_binder(rk; resample_groups=:g1)
    @test rk_new_population_effects(one, complete, U; seed) == effects
    @test_throws "do not freeze their group levels" one(design)
    empty_slot = (; g1=fill(missing, 2), g2=["x","y"])
    @test rk_new_population_effects(binder, empty_slot, U; seed) == effects
    empty_second = (; g1=empty_slot.g2, g2=empty_slot.g1)
    fresh_binder = rk_design_binder(rk; resample_groups=groups)
    @test rk_new_population_effects(fresh_binder, empty_second, U; seed) == effects
    mu = read_mu(rk, binder, design, U, effects)
    for j in axes(U, 2)
        intercept = constrain(rk.model.layout, U[:, j]).mu_Intercept
        x, y = b[:, 1, j]
        @test mu[:, j] ≈ intercept .+ [(2x + y) / 3, x, y]
    end

    # The opening table can size the fitted coordinates even when none
    # of its labels are the training labels. The new rows use their own
    # weights and level positions.
    state = brm_fitted_state(rk)
    renamed = merge(train, (; g1=reverse(train.g1 .* "!"), g2=reverse(train.g2 .* "!")))
    reopened = RKBRMI(weighted(renamed), state; resample_groups=groups)
    live = reprocess(rk, renamed; resample_groups=groups)
    for backend in (live, reopened)
        replay = rk_design_binder(backend; resample_groups=groups)
        @test rk_new_population_effects(replay, labels, U; seed) == effects
        @test rk_new_population_effects(replay, empty_slot, U; seed) == effects
        @test isempty(replay.classes)
        @test read_mu(backend, replay, design, U, effects) ≈ mu
    end

    # A saved file contains no pooled labels for an opening of a different size.
    smaller = RKBRMI(weighted(design), state; resample_groups=groups)
    changed = rk_design_binder(smaller; resample_groups=groups)
    @test_throws "other coordinates than the fit" rk_new_population_effects(
        changed, design, U; seed)

    # Conversely a fit with absent members can take dense label columns.
    sparse = RKBRMI(weighted(design))
    bind = rk_design_binder(sparse; resample_groups=groups)
    V = randn(Xoshiro(43), sparse.model.layout.total, 2) ./ 3
    @test rk_new_population_effects(bind, complete, V; seed) ==
        rk_new_population_effects(bind, labels, V; seed)

    # A slot with no members during training can introduce a new label.
    blank = (; g1=fill(missing,2), g2=["a","b"], w1=zeros(2), w2=ones(2), y=zeros(2))
    empty_fit = RKBRMI(weighted(blank))
    binding = rk_design_binder(empty_fit; resample_groups=groups)
    fresh = (; g1=["x","z"], g2=["x","y"])
    W = randn(Xoshiro(67), empty_fit.model.layout.total, 3) ./ 3
    draws = rk_new_population_effects(binding, fresh, W; seed)
    @test size(only(values(draws))) == (3,1,3)
    @test rk_new_population_effects(binding, (; g1=fill(missing,3), g2=["x","y","z"]),
        W; seed) == draws
end

@stestset "Membership and subject tables resize independently" begin
    paired = @brm begin
        mu ~ 1 + (1 | mm(g1, g2)) + (1 | subject)
        y .~ Normal.(mu, 1)
    end
    fit = RKBRMI(paired((; g1=[1, 2, 1, 3], g2=[2, 3, 3, 1],
        subject=["a", "b", "a", "b"], y=zeros(4))))
    binder = rk_design_binder(fit; resample_groups=(:g1, :g2, :subject))
    U = randn(Xoshiro(67), fit.model.layout.total, 3) ./ 3
    labels = (; g1=Union{Missing,Int32}[missing, 7, 9], g2=Int32[6, 10, 9],
        subject=["x", "y", "x"])
    effects = rk_new_population_effects(binder, labels, U; seed)
    @test size(effects.b_subject) == (2, 1, 3)
    @test size(effects.b_mm__g1__g2) == (4, 1, 3)
    complete = (; g1=[7, 6], g2=[9, 10], subject=["x", "y"])
    @test rk_new_population_effects(binder, complete, U; seed) == effects
    swapped = (; g1=[7, 7, 7, 7], g2=[8, 8, 7, 7], subject=["a", "b", "c", "d"])
    other = rk_new_population_effects(binder, swapped, U; seed)
    @test size(other.b_subject) == (4, 1, 3)
    @test size(other.b_mm__g1__g2) == (2, 1, 3)
    @test rk_new_population_effects(binder, labels, U; seed) == effects
end

@stestset "A group-only request skips blocks with no fitted coordinates" begin
    model = @brm begin
        a_loc ~ 1 + x + (1 | h)
        b_loc ~ 1 + (1 | g) + (1 | gr(k, by=s))
        ya .~ Normal.(a_loc, 0.5)
        yb .~ Normal.(b_loc, 0.5)
    end
    data = (; x=[1.,2.,3.,1.,2.,3.], h=[1,1,2,2,3,3], g=[1,2,3,1,2,3],
        k=[1,2,3,1,2,3], s=[1,1,2,1,1,2], ya=[0.3,0.9,-0.2,0.4,0.1,1.2])
    fit = RKBRMI(model(data))
    @test :yb in authored_roles(rk_bound_plan(fit)).generated
    U = randn(Xoshiro(12), fit.model.layout.total, 2) ./ 3
    inactive = rk_design_binder(fit; resample_groups=:g)
    @test rk_new_population_effects(inactive, (; g=[8,9]), U; seed) == (;)
    @test isempty(inactive.classes)
    @test_throws DimensionMismatch rk_new_population_effects(inactive, (;), U;
        seed, draw_positions=[1])
    selected = rk_design_binder(fit; resample_groups=(:h, :g, :k, :s))
    labels = (; h=[8,9,8])
    effects = rk_new_population_effects(selected, labels, U; seed)
    @test keys(effects) == (:b_h,)
    @test size(effects.b_h) == (2,1,2)
    @test isempty(selected.classes)
    @test effects == rk_new_population_effects(
        rk_design_binder(fit; resample_groups=:h), labels, U; seed)

    # A fitted stratified block still needs a draw at its own level counts.
    full = RKBRMI(model(merge(data, (; yb=reverse(data.ya)))))
    unsupported = rk_design_binder(full; resample_groups=(:k, :s))
    @test_throws "no new-level reader inputs" rk_new_population_effects(
        unsupported, merge(data, (; yb=data.ya)), zeros(full.model.layout.total, 1); seed)
end

@stestset "Two fitted membership blocks read their own joint level tables" begin
    pair = @brm begin
        a_loc ~ 1 + x + (1 | p | mm(g1, g2))
        b_loc ~ 1 + x + (1 | q | mm(g1, g2))
        ya .~ Normal.(a_loc, 0.5)
        yb .~ Normal.(b_loc, 0.5)
    end
    data = (; x=training.x, g1=[1,2,3,2,1,3], g2=[2,3,1,3,2,1], ya=ones(6), yb=zeros(6))
    labels = (; g1=[11,12], g2=[13,14])
    for (rows, ids) in ((data, (:p,:q)), (Base.structdiff(data, (; yb=nothing)), (:p,)),
            (Base.structdiff(data, (; ya=nothing)), (:q,)))
        fit = RKBRMI(pair(rows))
        binder = rk_design_binder(fit; resample_groups=(:g1, :g2))
        U = randn(Xoshiro(12), fit.model.layout.total, 2) ./ 3
        effects = rk_new_population_effects(binder, labels, U; seed)
        @test Set(keys(effects)) == Set(Symbol("b_", id, "_mm__g1__g2") for id in ids)
        @test all(e -> size(e) == (4,1,2), effects)
        @test all(e -> all(isfinite, e), effects)
        @test isempty(binder.classes)
        smaller = (; g1=[11,12], g2=[12,11])
        reduced = rk_new_population_effects(binder, smaller, U; seed)
        @test all(e -> size(e) == (2,1,2), reduced)
        @test effects == rk_new_population_effects(binder, labels, U; seed)

        io = IOBuffer()
        serialize(io, brm_fitted_state(fit))
        saved = deserialize(seekstart(io))
        # The fit decides which blocks to redraw. Supplying the other
        # response on replay cannot add a block, and omitting one cannot
        # remove it.
        designs = rows === data ? (data, Base.structdiff(data, (; ya=nothing)),
            Base.structdiff(data, (; yb=nothing))) : (rows, data)
        for design in designs
            reopened = RKBRMI(pair(design), saved; resample_groups=(:g1, :g2))
            replay = rk_design_binder(reopened; resample_groups=(:g1, :g2))
            @test rk_new_population_effects(replay, labels, U; seed) == effects
            @test rk_new_population_effects(replay, smaller, U; seed) == reduced
            @test isempty(replay.classes)
        end
    end
end

@stestset "A membership draw leaves the joint response alone" begin
    joint = @brm begin
        mu1 ~ 1 + x + (1 | p | mm(g1, g2))
        mu2 ~ 1 + x
        aux ~ 1 + x + (1 | q | mm(g1, g2))
        L_res ~ LKJCovarianceFactor(2; scale_prior=Exponential(1), shape=2)
        [y1, y2] ~ MvNormalCholesky([mu1, mu2], L_res)
        z .~ Normal.(aux, 0.5)
    end
    rows = (; x=[1.,0.5,-1.,0.], g1=[1,2,3,1], g2=[2,3,1,2],
        y2=[1.,0.,-0.5,0.], y1=[0.1,0.2,-0.1,0.1])
    dense = merge(rows, (; z=fill(80., 4)))
    labels = (; g1=[11,12], g2=[13,14])
    groups = (:g1, :g2)
    function redraw(rk, U)
        binder = rk_design_binder(rk; resample_groups=groups)
        rk_new_population_effects(binder, labels, U; seed)
    end

    # Only the first block occurs in a measured response. Its innovations
    # require neither the joint response simulator nor the new z values.
    fit = RKBRMI(joint(rows))
    U = randn(Xoshiro(12), fit.model.layout.total, 2) ./ 3
    effects = redraw(fit, U)
    @test keys(effects) == (:b_p_mm__g1__g2,)
    @test size(only(values(effects))) == (4,1,2)
    live = reprocess(fit, dense; resample_groups=groups)
    reopened = RKBRMI(joint(dense), brm_fitted_state(fit); resample_groups=groups)
    # At zero the joint law has unit scales, zero means and no correlation.
    expected = sum(logpdf.(Normal(), rows.y1)) + sum(logpdf.(Normal(), rows.y2))
    for rk in (fit, live, reopened)
        roles = authored_roles(rk_bound_plan(rk))
        @test roles.observed == [:y1, :y2]
        @test :z in roles.generated
        @test BRM._rk_likelihood_reader(rk)(zeros(size(U,1))) ≈ expected
        @test redraw(rk, U) == effects
    end

    # Omitting z only for prediction keeps both fitted blocks.
    full = RKBRMI(joint(dense))
    V = randn(Xoshiro(13), full.model.layout.total, 2) ./ 3
    both = redraw(full, V)
    @test Set(keys(both)) == Set((:b_p_mm__g1__g2, :b_q_mm__g1__g2))
    replay = RKBRMI(joint(rows), brm_fitted_state(full); resample_groups=groups)
    @test :z in authored_roles(rk_bound_plan(replay)).observed
    @test_throws ReactiveKernelsPPL.ContractValidationError BRM._rk_likelihood_reader(replay)(
        zeros(size(V,1)))
    @test redraw(replay, V) == both
end

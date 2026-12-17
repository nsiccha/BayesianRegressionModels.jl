using BayesianRegressionModels, Distributions, ReactiveKernelsPPL, Test
import ReactiveKernels

const BRM = BayesianRegressionModels

function locations(rk, u)
    bound = rk_bound_data(rk)
    query = ReactiveKernels.prepare(rk.model.spec;
        have=(:unconstrained, keys(bound)...), want=(:a_loc, :b_loc), bound)
    Base.invokelatest(query, u)
end

@testset "Membership rows survive omission of either response" begin
    pair = @brm begin
        a_loc ~ 1 + (1 | p | mm(g1, g2))
        b_loc ~ 1 + (1 | q | mm(g1, g2))
        ya .~ Normal.(a_loc, 0.5)
        yb .~ Normal.(b_loc, 0.5)
    end
    data = (; g1=[1, 2, 3, 2, 1, 3], g2=[2, 3, 1, 3, 2, 1], ya=ones(6), yb=zeros(6))
    full = RKBRMI(pair(data))
    state = brm_fitted_state(full)
    u = collect(range(-0.4, 0.7; length=length(state.coordinates)))
    a, b = locations(full, u)
    @test length(a) == length(b) == 6
    # Keep the same ordered set of levels so one draw tests both bindings.
    rows = [5, 4, 6, 2]
    groups = (:g1, :g2)
    for (absent, observed) in ((:yb, :ya), (:ya, :yb))
        partial = Base.structdiff(data, NamedTuple{(absent,)})
        fit = RKBRMI(pair(partial))
        @test !haskey(rk_bound_data(fit), absent)
        @test haskey(rk_bound_data(fit), observed)

        # Membership levels are still taken from the new columns. Without
        # resampling we must reach the usual refusal to freeze those levels.
        @test_throws "do not freeze their group levels" reprocess(full, partial)
        design = map(column -> column[rows], partial)
        for replay in (reprocess(full, design; resample_groups=groups),
                       RKBRMI(pair(design), state; resample_groups=groups))
            # Rebinding the full program keeps a placeholder with no readable values.
            bound = rk_bound_data(replay)
            @test_throws ReactiveKernelsPPL.AbsentObservationError bound[absent][1]
            @test bound[observed] == design[observed]
            @test BRM._rk_layout_coordinate_names(replay) == state.coordinates
            ar, br = locations(replay, u)
            @test ar ≈ a[rows]
            @test br ≈ b[rows]
        end
    end
    # Each membership slot supplies one label per row, even without outcomes.
    @test_throws "group column `g2` has 2 rows" reprocess(full,
        (; g1=data.g1, g2=data.g2[1:2]))
end

@testset "Membership supplies only a missing row axis" begin
    data = (; g1=[1, 2, 1], g2=[2, 1, 2], x=[0.1, 0.2, 0.3], y=zeros(3))
    function design(model)
        context = BRM._brm_backend_context(model; retain_mm_sources=true)
        BRM._brm_prepare_predictor_geometry(model, context, :mu).design
    end
    grouped = @brm data begin
        mu ~ 1 + (1 | mm(g1, g2))
        y .~ Normal.(mu, 1)
    end
    intercept = design(grouped)
    @test intercept.row_source === :g1
    @test intercept.matrix == ones(3, 1)
    covariate = @brm data begin
        mu ~ 1 + x + (1 | mm(g1, g2))
        y .~ Normal.(mu, 1)
    end
    @test design(covariate).row_source === :x
    program = brm_fitted_state(RKBRMI(covariate)).program
    @test any(line -> occursin("ones(length(x))", line), program)

    fixed = @brm data begin
        mu ~ 1 + offset(x) + (1 | mm(g1, g2))
        y .~ Normal.(mu, 1)
    end
    @test design(fixed).row_source === :x
    plain = @brm data begin
        mu ~ 1 + x + (1 | g1)
        y .~ Normal.(mu, 1)
    end
    @test design(plain).row_source === :g1
    subjects = (; data..., idx=[1, 1, 2], y=zeros(2))
    gathered = @brm subjects begin
        mu ~ 1 + (1 | mm(g1, g2))
        pred ~ kernel(ragged(mu, idx)) do values
            sum(values)
        end
        y .~ Normal.(pred, 1)
    end
    @test design(gathered).row_source === :idx
end

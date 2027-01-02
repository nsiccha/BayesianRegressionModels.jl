include(joinpath(@__DIR__, "rk_consumer_support.jl"))

# HSGP options of decision 1fk9b29 on RKBRMI: the emitted RK graph evaluates
# an anchored or row-masked basis, an empty axis and a floor-bounded explicit
# length-scale prior with the same normalized density and gradient as the
# emitted Stan program. The Stan side is `test/hsgp_options.jl`.
const RK_HSGP_OPTION_DATA = (; t=[0.5, 1.0, 2.0, 3.5], carried=[true, true, false, true],
    p=Float64[], y=[0.2, -0.1, 0.4, 0.3])

# RK coordinate names onto the emitted Stan parameter names. `ids` pairs each
# term's RK name with its Stan name: `<rk>.<rest>` is `<stan>_<rest>`, with an
# anisotropic `rho_<j>` as `rho.<j>`; a `by=` term's scales live under
# `<stan>_by_<group>_` and its weights `z.<g>.<b>` in the flattened
# `zflat_hsgpw_<axes>_<group>` vector.
function rk_hsgp_option_mapping(names, ids; by=nothing)
    weights = [match(r"\.z\.(\d+)\.(\d+)$", string(name)) for name in names]
    B = maximum((parse(Int, w[2]) for w in weights if w !== nothing); init=0)
    mapping = Pair{Symbol,String}[]
    for (name, w) in zip(names, weights)
        text = string(name)
        id = findfirst(i -> startswith(text, first(i) * "."), ids)
        id === nothing && continue
        stem, rest = last(ids[id]), text[length(first(ids[id])) + 2:end]
        anisotropic = match(r"^rho_(\d+)$", rest)
        target = if w !== nothing
            g, b = parse(Int, w[1]), parse(Int, w[2])
            "zflat_hsgpw_$(chopprefix(stem, "hsgp_"))_$by.$((g - 1) * B + b)"
        elseif by !== nothing
            "$(stem)_by_$(by)_" * (rest == "rho" ? "rho_iso" : rest)
        elseif anisotropic !== nothing
            "$(stem)_rho.$(anisotropic[1])"
        else
            "$(stem)_$rest"
        end
        push!(mapping, name => target)
    end
    mapping
end

@stestset "HSGP options keep RK and Stan densities equal" begin
    data = RK_HSGP_OPTION_DATA
    before = deepcopy(data)
    # `@brm(...)` expands to an assignment, so each builder is bound before
    # it joins the case tuple.
    anchor_model = @brm begin
        location ~ 0 + hsgp(t; k=3, anchor=0.0)
        y .~ Normal.(location, 1.0)
    end
    rows_model = @brm begin
        location ~ 0 + hsgp(t; k=3, rows=carried)
        y .~ Normal.(location, 1.0)
    end
    anchor_rows_model = @brm begin
        location ~ 0 + hsgp(t; k=3, rows=carried, anchor=0.0)
        y .~ Normal.(location, 1.0)
    end
    floor_prior_model = @brm begin
        location ~ 0 + hsgp(t; k=3)
        length_scale(:, hsgp(t)) ~ Uniform(length_scale_floor, 5.0)
        y .~ Normal.(location, 1.0)
    end
    floor_truncated_model = @brm begin
        location ~ 0 + hsgp(t; k=3)
        length_scale(:, hsgp(t)) ~ truncated(LogNormal(0.0, 1.0); lower=length_scale_floor, upper=5.0)
        y .~ Normal.(location, 1.0)
    end
    floor_anisotropic_model = @brm begin
        location ~ 0 + hsgp(t, u; k=2, iso=false)
        length_scale(:, hsgp(t, u)) ~ Uniform(length_scale_floor, 20.0)
        y .~ Normal.(location, 1.0)
    end
    floor_grouped_model = @brm begin
        location ~ 0 + hsgp(t; k=3, by=g)
        length_scale(:, hsgp(t)) ~ Uniform(length_scale_floor, 5.0)
        y .~ Normal.(location, 1.0)
    end
    periodic_anchor_rows_model = @brm begin
        location ~ 0 + hsgp(t; k=2, cov=:periodic, period=4.0, anchor=0.0, rows=carried)
        y .~ Normal.(location, 1.0)
    end
    empty_domain_model = @brm begin
        location ~ 0 + hsgp(t; k=3)
        drift ~ 0 + hsgp(p; k=2, domain=(-1.5, 1.5))
        y .~ Normal.(location, 1.0)
    end
    with_u = merge(data, (; u=data.t .^ 2))
    with_g = merge(data, (; g=["a", "b", "a", "b"]))
    # Rows outside the mask may be missing.
    with_missing = merge(data, (; t=[0.5, 1.0, missing, 3.5]))
    # Each predictor is one `hsgp` term, so the RK draw has the predictor's
    # name; the Stan twin names the term for its axes.
    cases = (
        ("anchor", ["location" => "hsgp_t"], anchor_model, data, nothing),
        ("rows", ["location" => "hsgp_t"], rows_model, data, nothing),
        ("rows-missing", ["location" => "hsgp_t"], rows_model, with_missing, nothing),
        ("anchor-rows", ["location" => "hsgp_t"], anchor_rows_model, data, nothing),
        ("floor-prior", ["location" => "hsgp_t"], floor_prior_model, data, nothing),
        ("floor-truncated", ["location" => "hsgp_t"], floor_truncated_model, data, nothing),
        ("floor-anisotropic", ["location" => "hsgp_t_u"], floor_anisotropic_model, with_u, nothing),
        ("floor-grouped", ["location" => "hsgp_t"], floor_grouped_model, with_g, "g"),
        ("periodic-anchor-rows", ["location" => "hsgp_t"], periodic_anchor_rows_model, data, nothing),
        ("empty-domain", ["location" => "hsgp_t", "drift" => "hsgp_p"], empty_domain_model, data, nothing),
    )
    for (label, ids, builder, frame, by) in cases
        @testset "$label" begin
            brmi = builder(frame)
            backend, problem = consumer_problem(brmi)
            names = coordinate_names(backend.model.layout)
            stan = consumer_stan(brmi, "hsgp-option-" * label)
            mapping = rk_hsgp_option_mapping(names, ids; by)
            @test length(mapping) == length(names)
            for u in (zeros(length(names)), fill(0.13, length(names)),
                      collect(range(-0.2, 0.3; length=length(names))))
                check_consumer_stan(problem, stan, mapping, backend, u)
            end
        end
    end
    @test isequal(data, before)
end

@stestset "Clamping HSGP rows leaves an outside anchor in place" begin
    fitted = @brm begin
        location ~ 0 + hsgp(t; k=3, extrapolate=:clamp, anchor=0.0)
        y .~ Normal.(location, 1.0)
    end
    grouped = @brm begin
        location ~ 0 + hsgp(t; k=3, by=g, domain=(-5.0, 1.0), extrapolate=:clamp, anchor=0.0)
        y .~ Normal.(location, 1.0)
    end
    # Zero is below the first range and above the second. In both, the
    # nearest observation is the first row. Zero weights hide the shift.
    data = RK_HSGP_OPTION_DATA
    negative = (; data..., t=-data.t, g=["a", "b", "a", "b"])
    for (label, builder, frame) in (("below", fitted, data), ("above", grouped, negative))
        m = builder(frame)
        rk, problem = consumer_problem(m)
        sb = SBBRMI(m; mod=@__MODULE__, total_groups=())
        stan = build_stan(sb, "hsgp-clamp-anchor-" * label).model
        transport = brm_coordinate_transport(rk, sb, BridgeStan.param_unc_names(stan))
        n = length(transport)
        points = (fill(0.13, n), [0.25 * sin(1.7 * i) for i in 1:n])
        report = brm_backend_agreement(transport, problem, stan, points;
            value_rtol=1e-10, gradient_rtol=1e-9)
        @test report.n_compared == length(points)
        @test report.agree
        indices = brm_output_coordinates(brm_descriptor(sb), :location,
            BridgeStan.param_names(stan; include_tp=true))
        curves(backend) = rk_draw_values(backend, hcat(points...), (:location,)).location
        values = curves(rk)
        for (u, curve) in zip(points, values)
            v = brm_rk_point_to_stan(transport, u)
            @test curve ≈ BridgeStan.param_constrain(stan, v; include_tp=true)[indices]
            @test !iszero(first(curve))
        end
        # Replay still clamps both ends, even when a query equals the anchor.
        grid = (; frame..., t=[0.0, frame.t[2], frame.t[3], 10 * last(frame.t)])
        state = brm_fitted_state(rk)
        @test all(isapprox.(curves(reprocess(rk, grid)), values))
        @test all(isapprox.(curves(RKBRMI(builder(grid), state)), values))

        # Before the correction only the emitted anchor expression differed.
        # Reopening and re-exporting that program must keep its old zero point.
        old = [replace(s, "transpose(anchor)" =>
            "clamp.(transpose(anchor), transpose(lower), transpose(upper))") for s in state.program]
        @test old != state.program
        restored = RKBRMI(builder(grid), BRM._rk_with_fitted_program(state, old))
        @test all(iszero ∘ first, curves(restored))
        @test brm_fitted_state(restored).program == old
    end
end

@stestset "HSGP floor at or above the explicit upper bound is refused" begin
    # `t` spans [0.5, 3.5]: a k=3 basis has L = 1.5 * 1.75 = 2.625 and a
    # floor of about 2.54.
    # refused: the declared length-scale support is empty, so the density
    # could never be evaluated (decision 0ddmtf8)
    for prior in (:(Uniform(length_scale_floor, 1.0)),
                  :(truncated(LogNormal(0.0, 1.0); lower=length_scale_floor, upper=1.0)))
        builder = eval(:(@brm begin
            location ~ 0 + hsgp(t; k=3)
            length_scale(:, hsgp(t)) ~ $prior
            y .~ Normal.(location, 1.0)
        end))
        @test_throws "(k=3, c=1.5, L=2.625) is not below the upper bound 1.0" RKBRMI(
            builder(RK_HSGP_OPTION_DATA))
    end
    for prior in (:(Uniform(length_scale_floor, span)),
                  :(truncated(LogNormal(0, 1); lower=length_scale_floor, upper=span)))
        builder = eval(:(@brm begin
            location ~ 0 + hsgp(t; k=3)
            length_scale(:, hsgp(t)) ~ $prior
            y .~ Normal.(location, 1)
        end))
        data = (; RK_HSGP_OPTION_DATA..., span=5.0)
        sb = SBBRMI(builder(data); mod=@__MODULE__)
        floor = brm_length_scale_floor(brm_descriptor(sb), :location; term=:hsgp_t)
        for span in (1.0, floor)
            @test_throws "is not below the upper bound" RKBRMI(builder((; data..., span)))
        end
        rk = RKBRMI(builder(data))
        @test rk isa RKBRMI
        @test_throws "is not below the upper bound" reprocess(rk, (; data..., span=1.0))
        @test_throws "changes the fitted RK program" reprocess(rk, (; data..., span=6.5))
        @test rk_bound_data(reprocess(rk, RK_HSGP_OPTION_DATA)).span == data.span
        @test_throws "is not below the upper bound" reprocess(rk,
            (; data..., t=3 .* data.t); freeze_constants=false)
        fresh = reprocess(rk, (; data..., t=3 .* data.t, span=20.0);
            freeze_constants=false)
        @test rk_bound_data(fresh).span == 20.0
        @test reprocess(rk, data) isa RKBRMI
    end
end

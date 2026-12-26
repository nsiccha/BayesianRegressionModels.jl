include(joinpath(@__DIR__, "fitting_packages.jl"))
include("gmrf_stan.jl")
using ReactiveKernels, ReactiveKernelsPPL, Enzyme, Serialization
import BridgeStan as BS
import DifferentiationInterface as DI
import LogDensityProblems as LDP

# The learned hyperparameters' priors read their numbers from data fields.
const PRIOR_SCALARS = (; sd_rate=0.7, space_loc=0.5, space_scale=0.8, time_scale=0.6)
gmrf_learned() = @brm merge(data, PRIOR_SCALARS) begin
    field ~ 0 + gmrf((east, north), time, channel;
        mesh=(vertices=xy, cells=triangles), cor=Omega)
    sd(field, gmrf((east, north), time, channel)) ~ Exponential(sd_rate)
    length_scale(field, gmrf((east, north), time, channel), space) ~ LogNormal(space_loc, space_scale)
    length_scale(field, gmrf((east, north), time, channel), time) ~ LogNormal(0.7, time_scale)
    y .~ Normal.(field, 0.2)
end
# One field, without a channel.
gmrf_known() = @brm data begin
    field ~ 0 + gmrf((east, north), time; mesh=(vertices=xy, cells=triangles))
    sd(field, gmrf((east, north), time)) = 1.2
    length_scale(field, gmrf((east, north), time), space) = 0.4
    length_scale(field, gmrf((east, north), time), time) = 1.7
    y .~ Normal.(field, 0.2)
end
function gmrf_sampled_correlation()
    input = (; (k => v for (k, v) in pairs(data) if k !== :Omega)...)
    @brm input begin
        Omega ~ LKJCholesky(2, 2.0)
        field ~ 0 + gmrf((east, north), time, channel;
            mesh=(vertices=xy, cells=triangles), cor=Omega)
        sd(field, gmrf((east, north), time, channel)) = 1.2
        length_scale(field, gmrf((east, north), time, channel), space) = 0.4
        length_scale(field, gmrf((east, north), time, channel), time) = 1.7
        y .~ Normal.(field, 0.2)
    end
end

# Against Stan the errors are near 1e-14, in the value and in the gradient.
@testset "Native GMRF backend transport and exported fitted replay" begin
    # The hyperparameters' and the correlation's coordinates, and the field's channels.
    for (label, build, others, channels) in (
            ("learned scales, priors from data", gmrf_learned, 3, ["a", "b"]),
            ("known scales, no channel", gmrf_known, 0, nothing),
            ("known scales, sampled correlation", gmrf_sampled_correlation, 1, ["a", "b"]))
        @testset "$label" begin
            model = build()
            sampled_correlation = build === gmrf_sampled_correlation
            entries = 15 * (channels === nothing ? 1 : length(channels))
            artifact = BRM.emit_rk_artifact(model;
                case_id="gmrf-transport-$(nameof(build))")
            bound = BRM.rk_translate_artifact(artifact)
            built = build_kernel(bound)
            rk = RKBRMI(model, artifact.plan, built)
            sb = SBBRMI(model; mod=@__MODULE__)
            stan = StanBlocks.stan_instantiate(sb)
            transport = brm_coordinate_transport(rk, sb, BS.param_unc_names(stan.model))
            @test length(transport.pairs) == entries + others
            field = [p for p in transport.pairs if get(p.address, :parameter, nothing) === :field]
            @test length(field) == entries
            channels === nothing || @test Set(p.address.channel for p in field) == Set(channels)
            # A prior's number is an input of the program, not part of it.
            build === gmrf_learned && @test issubset(keys(PRIOR_SCALARS), keys(rk_bound_data(rk)))
            @test Set(p.address.time for p in field) == Set([0.0, 0.3, 1.7])
            @test Set(p.address.vertex for p in field) == Set(1:5)
            u = 0.1 .* sin.(1:built.layout.total)
            sampler = prepare_sampler(built, bound, u;
                backend=DI.AutoEnzyme(; mode=Enzyme.Reverse))
            for point in (zeros(length(u)), u)
                @test brm_check_coordinate_transport(transport, rk, stan.model, point).max_error < 1e-10
                value, gradient = sampler_value_and_gradient!(sampler, similar(u), point)
                sv, sg = BS.log_density_gradient(stan.model, brm_rk_to_stan(transport, point);
                    propto=false, jacobian=true)
                @test value ≈ sv atol=1e-12 rtol=1e-12
                @test gradient ≈ brm_stan_to_rk(transport, sg) atol=1e-12 rtol=1e-12
            end
            @testset "serialized fitted replay" begin
                state = brm_fitted_state(rk)
                io = IOBuffer()
                serialize(io, state)
                seekstart(io)
                state = deserialize(io)
                selected = [4, 2]
                input = build === gmrf_learned ? merge(data, PRIOR_SCALARS) : data
                fresh = merge(input, (; (k => getproperty(data, k)[selected]
                    for k in (:east, :north, :time, :channel, :y))...),
                    (; xy=data.xy .+ 10, Omega=[1.0 -0.2; -0.2 1.0]))
                sampled_correlation && (fresh = (; (k => v for (k, v) in pairs(fresh) if k !== :Omega)...))
                replay = reprocess(rk, fresh)
                from_state = RKBRMI(BRM._brm_rebind_brmi(model, fresh), state)
                @test BRM._rk_layout_coordinate_names(replay) == BRM._rk_layout_coordinate_names(rk)
                @test BRM._rk_layout_coordinate_names(from_state) == BRM._rk_layout_coordinate_names(rk)
                @test BRM._rk_replay_statements(BRM._rk_retained_program(replay), replay.plan) == state.program
                @test BRM._rk_replay_statements(BRM._rk_retained_program(from_state), from_state.plan) == state.program
                replay_lp = rk_logdensity_problem(replay; ad_backend=DI.AutoEnzyme(; mode=Enzyme.Reverse))
                state_lp = rk_logdensity_problem(from_state; ad_backend=DI.AutoEnzyme(; mode=Enzyme.Reverse))
                sb_replay = reprocess(sb, fresh)
                replay_stan = StanBlocks.stan_instantiate(sb_replay)
                for point in (zeros(length(u)), u)
                    sv = BS.log_density(replay_stan.model, brm_rk_to_stan(transport, point);
                        propto=false, jacobian=true)
                    @test LDP.logdensity(replay_lp, point) ≈ sv atol=1e-12 rtol=1e-12
                    @test LDP.logdensity(state_lp, point) ≈ sv atol=1e-12 rtol=1e-12
                end
            end
        end
    end
end

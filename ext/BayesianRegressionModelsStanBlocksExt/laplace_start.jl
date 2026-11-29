# Moved from src/laplace_start.jl: the definitions that use StanBlocks.

function brm_start(sb::SBBRMI, stan_model; chains::Union{Nothing,Integer}=nothing,
        rng::AbstractRNG=Random.default_rng(), rk=nothing, ad_backend=nothing,
        subject_group=nothing, nested_groups=NamedTuple(), shared_groups=(),
        integrate=nothing)
    if rk === nothing
        Base.get_extension(BayesianRegressionModels, :BayesianRegressionModelsReactiveKernelsExt) === nothing &&
            throw(ArgumentError("brm_start(sb, stan_model) computes the start from the data " *
                "on the ReactiveKernels backend. Add its packages to your environment and " *
                "run `import ReactiveKernels, ReactiveKernelsPPL` to load " *
                "BayesianRegressionModelsReactiveKernelsExt. For the default start, also run " *
                "`import Enzyme, DifferentiationInterface` and load Pathfinder " *
                "(`using WarmupHMC` loads it). " *
                "For the full set of fitting packages, run " *
                "`import $(join(keys(_BRM_FITTING_EXTENSIONS), ", "))`."))
        rk = RKBRMI(parent(sb))
    end
    t = brm_coordinate_transport(rk, sb, BridgeStan.param_unc_names(stan_model))
    U = _brm_laplace_start_draws(rk, _brm_start_count(chains); rng, ad_backend,
        subject_group, nested_groups, shared_groups, integrate)
    S = reduce(hcat, [brm_rk_point_to_stan(t, view(U, :, k)) for k in axes(U, 2)])
    _brm_start_result(S, chains)
end

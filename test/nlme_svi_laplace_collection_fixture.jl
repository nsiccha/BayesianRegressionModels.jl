# Shared toy collection models and a bounded value-only Gaussian oracle.
include(joinpath(@__DIR__, "fitting_packages.jl"))
using Test, LinearAlgebra, BayesianRegressionModels, Distributions
using ReactiveKernels, ReactiveKernelsPPL
const BRM = BayesianRegressionModels
const EXT = Base.get_extension(BRM, :BayesianRegressionModelsReactiveKernelsExt)

const DATA = (; subject=["s1", "s2", "s3"], y=[.1, -.2, .3],
    records=[(id=:a, g=["b", "a", "b"]),
        (id=:b, g=["a", "c", "b", "c"]), (id=:c, g=["c", "a"])])

@brm function scalar_member(record)
    value ~ 0 + (1 | q | record.g)
    return sum(value)
end
@brm function student_member(record)
    a ~ 0 + (1 | q | record.g)
    b ~ 0 + (1 | q | record.g)
    ranef(:, q) ~ TDist(4)
    return sum(a + b)
end
@brm function nonlinear_member(record)
    value ~ 0 + (1 | q | record.g)
    ranef(:, q) ~ TDist(4)
    return sum(exp.(value))
end
@brm function coupled_member(record, center)
    value ~ Normal(center, 1)
    return value + length(record.g)
end
opaque_mean(x) = x

function fixture(; member=:scalar_member, mean=:(mu + blocks), scale=1,
        assignments=Any[], arguments=Any[:record], data=DATA)
    call = Expr(:call, member, arguments...)
    source = quote
        mu ~ 1 + (1 | subject)
        for record in records
            blocks[record.id] ~ $call
        end
        $(assignments...)
        y .~ Normal.($mean, $scale)
    end
    backend = RKBRMI(BRM.brm(source; mod=@__MODULE__)(data))
    view = brm_nlme_view(backend; subject_group=:subject)
    (; backend, view, data)
end
certificate(f) = BRM._brm_svi_gaussian_certificate(f.backend, f.view)

# Dense algebra belongs only in this small oracle. The certificate above is
# structural: none of these value queries participates in deciding eligibility.
function dense_oracle(f)
    c = certificate(f)
    target = EXT._rk_translated(f.backend)
    obs = prepare_query(f.backend.model, target, :observations)
    joint = prepare_query(f.backend.model, target, :sampler)
    for shift in (0., .3)
        u = [shift * sin(i) for i in eachindex(f.view.coordinates)]
        u[c.latent] .= 0
        base = Base.invokelatest(obs, u).y
        offset, scale = base.location, base.scale
        columns = map(eachindex(c.latent)) do j
            point = copy(u)
            point[c.latent[j]] = 1
            Base.invokelatest(obs, point).y.location - offset
        end
        A = hcat(columns...)
        W = Diagonal(ones(length(f.data.y)) ./ scale.^2)
        P = Diagonal(c.prior_precision)
        H = Symmetric(A' * W * A + P)
        residual = f.data.y - offset
        score = A' * W * residual + P * c.prior_mean
        mode = H \ score
        base_joint = Base.invokelatest(joint, u)
        for z in (mode, [.2cos(i) for i in eachindex(mode)], -mode)
            point = copy(u)
            point[c.latent] = z
            response = Base.invokelatest(obs, point).y
            @test response.location ≈ offset + A * z atol=2e-12
            @test response.scale == scale
            @test Base.invokelatest(joint, point) ≈
                base_joint + dot(score, z) - dot(z, H * z) / 2 atol=2e-10
        end
        likelihood0 = sum(logpdf.(Normal.(offset, scale), f.data.y))
        prior0 = sum(logpdf.(Normal.(c.prior_mean, sqrt.(1 ./ c.prior_precision)), 0.))
        marginal = base_joint + dot(score, mode) / 2 +
            length(mode) * log(2pi) / 2 - logdet(H) / 2
        covariance = Symmetric(Diagonal(ones(length(f.data.y)) .* scale.^2) +
            A * Diagonal(1 ./ c.prior_precision) * A')
        expected = base_joint - likelihood0 - prior0 +
            logpdf(MvNormal(offset + A * c.prior_mean, covariance), f.data.y)
        @test marginal ≈ expected atol=2e-10
    end
end

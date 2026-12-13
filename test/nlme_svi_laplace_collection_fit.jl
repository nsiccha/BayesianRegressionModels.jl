# Exact conditional controls plus public serialized carry and optimizer resume.
include("nlme_svi_laplace_collection_fixture.jl")
using Enzyme, DifferentiationInterface, Random, LogDensityProblems, Serialization
include("nlme_svi_laplace_oracle.jl")
const COLLECTION_AD = AutoEnzyme(;mode=Enzyme.Reverse)
collection_saved(x) = deserialize(seekstart((io=IOBuffer(); serialize(io,x); io)))

@testset "first-order collection conditional Gaussian engine" begin
    for options in ((;), (;member=:student_member),
            (;mean=:(mu .* blocks), scale=:(exp.(blocks))))
        f=fixture(;options...)
        m=brm_nlme_model(f.backend;subject_group=:subject,ad_backend=COLLECTION_AD)
        t=BRM._brm_svi_laplace_target(m,GaussianBlockLaplace())
        point=first(BRM._brm_nlme_prior_median_point(m))
        point[t.globals].+=.12
        c=t.certificate
        exact=laplace_test_conditional(t.ad.full,point,c.latent)
        state=BRM._brm_svi_laplace_mode(t,point)
        @test state.mode[c.latent]≈exact.mu atol=2e-8
        v=[sin(i) for i in eachindex(c.latent)]
        @test BRM._brm_svi_laplace_precision(t,state.mode,v)≈exact.H*v atol=2e-8
        # A complete bounded basis gives exact second moments, eliminating
        # probe noise from the independent marginal-gradient comparison.
        d=length(c.latent)
        root=exact.F.U\Matrix{Float64}(I,d,d)
        score=sum(BRM._brm_svi_laplace_score_pair(t,state.mode,sqrt(d)*w)
            for w in eachcol(root))/d
        epsilon=1e-5
        difference=map(t.globals) do i
            plus,minus=copy(point),copy(point)
            plus[i]+=epsilon;minus[i]-=epsilon
            (laplace_test_conditional(t.ad.full,plus,c.latent).value-
                laplace_test_conditional(t.ad.full,minus,c.latent).value)/(2epsilon)
        end
        @test score[t.globals]≈difference atol=5e-6 rtol=5e-6
        @test norm(score[c.latent])<1e-8
        # The NLME model's optional higher-order workspace must remain lazy.
        @test m.eta_hvp.cached[]===nothing
    end
end

@testset "collection Gaussian carries and interrupted optimization" begin
    for member in (:scalar_member,:student_member)
        f=fixture(;member)
        method=GaussianBlockLaplace(averaging_window=2,carry_draws=8,carry_rank=2)
        options=(;laplace=method,subject_group=:subject,ad_backend=COLLECTION_AD,
            family=LowRankGlobal(2),max_iterations=4,ndraws=3)
        fit=brm_svi_fit(f.backend;options...,rng=Xoshiro(98))
        @test all(isfinite,fit.draws)
        @test isempty(fit.diagnostics.laplace.fields)
        @test fit.diagnostics.laplace.calls.score_pairs>0
        carry=collection_saved(brm_svi_checkpoint(fit))
        window=(;subject=reverse(DATA.subject),y=[-.15,.05,.25],records=reverse(DATA.records))
        next=fixture(;member,data=window).backend.parent
        update(;kwargs...)=brm_svi_fit(carry,next;ad_backend=COLLECTION_AD,
            rng=Xoshiro(99),max_iterations=4,ndraws=3,kwargs...)
        whole=update()
        stopped=update(;stop_after=2)
        saved=collection_saved(brm_svi_optimizer_checkpoint(stopped))
        resumed=brm_svi_resume(next,saved;ad_backend=COLLECTION_AD,ndraws=3)
        @test isequal(resumed.draws,whole.draws)
        @test isequal(resumed.diagnostics.elbo,whole.diagnostics.elbo)
        @test isequal(resumed.diagnostics.q,whole.diagnostics.q)
        @test resumed.diagnostics.laplace.calls==whole.diagnostics.laplace.calls
        @test brm_svi_checkpoint(resumed).updates==1
    end
end

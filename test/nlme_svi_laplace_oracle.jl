# Independent small Gaussian marginal from first-order scores.
function laplace_test_conditional(full,u,latent)
    length(latent)<=32 || error("test-only dense Gaussian oracle cap")
    point=copy(u);point[latent].=0
    f,g=LogDensityProblems.logdensity_and_gradient(full,point)
    h=g[latent];H=zeros(length(latent),length(latent))
    for (k,j) in enumerate(latent)
        point[j]=1
        _,score=LogDensityProblems.logdensity_and_gradient(full,point)
        H[:,k]=h-score[latent];point[j]=0
    end
    @test H≈H' atol=1e-10
    F=cholesky(Symmetric(H));mu=F\h
    (;H,F,mu,value=f+dot(h,mu)/2+length(latent)*log(2pi)/2-logdet(F)/2)
end

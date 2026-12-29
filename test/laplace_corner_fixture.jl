# At the zero population point the conditional log density, up to a constant,
# is -z²/2 - w((1 + |z-a|)² + (2-z)²)/2. Its maximum sits at a from weight
# a/(3-a) to a/(1-a) for 0 < a < 1. On either smooth piece the maximizer
# is w(a+3)/(1+2w) on the left or w(a+1)/(1+2w) on the right.
function corner_model(a)
    n = length(a)
    data = (; g=collect(1:n), a, y=fill(-1.0, n), x=fill(2.0, n))
    RKBRMI(@brm data begin
        mu ~ 1 + (1 | g)
        effect(mu, Intercept) ~ Normal(0, 10)
        sd(mu, g) ~ LogNormal(0, 1)
        @plate for i in eachindex(mu)
            distance = abs(mu[i] - a[i])
            y[i] ~ Normal(distance, 1.0)
            x[i] ~ Normal(mu[i], 1.0)
        end
    end)
end

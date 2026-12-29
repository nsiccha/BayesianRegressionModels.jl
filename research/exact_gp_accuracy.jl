module ExactGPAccuracy

using LinearAlgebra

# Independent first derivative for the single-axis, squared-exponential GP.
# Keep the kernel derivatives fixed when substituting measured intermediates.
function gradient(q, y, tau, directions, L, f)
    z = q[4:end]
    r = (y .- q[3] .- f) / tau^2
    hyper = map(directions) do dK
        # K = L Lᵀ implies L⁻¹ dL is the lower part of L⁻¹ dK L⁻ᵀ
        # with half the diagonal. Only its action on z is needed.
        A = LowerTriangular(L)
        T = tril((A \ dK) / A')
        T[diagind(T)] ./= 2
        dot(r, A * (T * z))
    end
    return [hyper[1]; hyper[2]; sum(r); L' * r] - q
end

factor(K) = Matrix(cholesky(Symmetric(K, :L)).L)

"""
    decompose(x, y, tau, q, trace; jitter=1e-9)

Locate rounding error in one successful evaluation of the exact Gaussian
process with mean `intercept + L*z` and fixed observation deviation `tau`.
The sampler coordinates `q = [log_rho; log_sigma; intercept; z]` have
independent standard normal priors. Supply the actual covariance (including
jitter), lower Cholesky factor, latent product and sampler gradient in
`trace = (; K, L, f, gradient)`. Use the same input values for each backend.

```julia
d = ExactGPAccuracy.decompose(x, y, tau, q, trace)
maximum(abs, d.reference.gradient - trace.gradient)
map(delta -> delta[2], d.contributions)  # signed errors in log sigma
```

The reference includes the input to the elementwise exponential (`argument`)
and its output (`correlation`) to locate differences before scaling and jitter.
Each contribution replaces one more reference value with its measured
counterpart. They sum to the observed gradient minus the 256-bit reference,
up to rounding. These are local sensitivities in this substitution order.
The remainder includes rounding in kernel derivatives and the reverse pass.
Use in a single-threaded diagnostic process since BigFloat precision is global.
"""
function decompose(x, y, tau, q, trace; jitter=1e-9)
    n = length(x)
    length(y) == n == length(trace.f) || throw(DimensionMismatch("GP observations"))
    length(q) == n + 3 == length(trace.gradient) || throw(DimensionMismatch("GP coordinates"))
    size(trace.K) == (n, n) == size(trace.L) || throw(DimensionMismatch("GP matrices"))
    istril(trace.L) || throw(ArgumentError("expected a lower Cholesky factor"))

    return setprecision(BigFloat, 256) do
        X, Y, S, Q = BigFloat.(x), BigFloat.(y), BigFloat(tau), BigFloat.(q)
        z = Q[4:end]
        width = 2 * exp(Q[1])^2
        argument = [-(a - b)^2 / width for a in X, b in X]
        correlation = exp.(argument)
        signal = exp(Q[2])^2 .* correlation
        directions = (-2 .* argument .* signal, 2 .* signal)
        K = signal + BigFloat(jitter) * I
        L = factor(K)
        f = L * z
        grad(l, product) = gradient(Q, Y, S, directions, l, product)
        g = grad(L, f)

        measured_K = Symmetric(BigFloat.(trace.K), :L)
        measured_L = BigFloat.(trace.L)
        measured_f = BigFloat.(trace.f)
        from_K = factor(measured_K)
        gK = grad(from_K, from_K * z)
        gL = grad(measured_L, measured_L * z)
        gf = grad(measured_L, measured_f)
        contributions = (covariance=gK - g, factor=gL - gK, product=gf - gL,
                         remainder=trace.gradient - gf)
        residuals = (factor=measured_K - measured_L * measured_L',
                     product=measured_f - measured_L * z)
        reference = (; argument, correlation, K, L, f, gradient=g)
        return (; reference, contributions, residuals)
    end
end

end

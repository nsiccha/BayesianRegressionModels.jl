# Shared smooth model declarations for frozen replay (`test/rk_reprocess.jl`)
# and data-free fitted-state replay (`test/rk_fitted_state.jl`). Included inside
# each file's own model module (`ReprocessModels` / `FittedStateModels`) so each
# declaration keeps its caller's module scope.
smooth(d) = @brm d begin
    sigma ~ Exponential(1)
    mu ~ 1 + hsgp(x; k=5)
    y .~ Normal.(mu, sigma)
end
smooth_rows(d) = @brm d begin
    sigma ~ Exponential(1)
    mu ~ 1 + hsgp(x; k=5, rows=keep)
    y .~ Normal.(mu, sigma)
end
smooth_2d(d) = @brm d begin
    sigma ~ Exponential(1)
    mu ~ 1 + hsgp(x, z; k=(3, 3))
    y .~ Normal.(mu, sigma)
end
smooth_orthogonal(d) = @brm d begin
    sigma ~ Exponential(1)
    mu ~ 1 + x + hsgp(x; k=5, orthogonal_to=:linear)
    y .~ Normal.(mu, sigma)
end
smooth_orthogonal_domain(d) = @brm d begin
    sigma ~ Exponential(1)
    mu ~ 1 + x + hsgp(x; k=5, domain=(0.0, 7.0), orthogonal_to=:linear)
    y .~ Normal.(mu, sigma)
end
smooth_2d_centered(d) = @brm d begin
    sigma ~ Exponential(1)
    mu ~ 1 + hsgp(x, z; k=(3, 3), orthogonal_to=:intercept)
    y .~ Normal.(mu, sigma)
end
smooth_rows_centered(d) = @brm d begin
    sigma ~ Exponential(1)
    mu ~ 1 + hsgp(x; k=5, rows=keep, orthogonal_to=:intercept)
    y .~ Normal.(mu, sigma)
end
# `by=`: each level's projection is fitted on that level's rows.
smooth_grouped_centered(d) = @brm d begin
    sigma ~ Exponential(1)
    mu ~ 1 + hsgp(x, z; k=(3, 3), by=gs, orthogonal_to=:intercept)
    y .~ Normal.(mu, sigma)
end
smooth_grouped_linear(d) = @brm d begin
    sigma ~ Exponential(1)
    mu ~ 1 + x + hsgp(x; k=5, by=gs, orthogonal_to=:linear)
    y .~ Normal.(mu, sigma)
end
smooth_clamped(d) = @brm d begin
    sigma ~ Exponential(1)
    mu ~ 1 + hsgp(x; k=5, extrapolate=:clamp)
    y .~ Normal.(mu, sigma)
end
smooth_clamped_domain(d) = @brm d begin
    sigma ~ Exponential(1)
    mu ~ 1 + hsgp(x; k=5, domain=(0.0, 20.0), extrapolate=:clamp)
    y .~ Normal.(mu, sigma)
end
smooth_clamped_linear(d) = @brm d begin
    sigma ~ Exponential(1)
    mu ~ 1 + hsgp(x; k=5, domain=(0.0, 20.0), orthogonal_to=:linear, extrapolate=:clamp)
    y .~ Normal.(mu, sigma)
end
smooth_clamped_automatic_linear(d) = @brm d begin
    sigma ~ Exponential(1)
    mu ~ 1 + hsgp(x; k=5, orthogonal_to=:linear, extrapolate=:clamp)
    y .~ Normal.(mu, sigma)
end
thin_plate(d) = @brm d begin
    sigma ~ Exponential(1)
    mu ~ 1 + s(x)
    y .~ Normal.(mu, sigma)
end
tensor(d) = @brm d begin
    sigma ~ Exponential(1)
    mu ~ 1 + t2(x, z)
    y .~ Normal.(mu, sigma)
end

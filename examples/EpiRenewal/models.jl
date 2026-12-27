# The models of the documentation page "Epidemic renewal models", spelled with EpiRenewal's operators.
#
# Read by the page (its closing section shows two of them verbatim) and by test/runtests.jl, which
# requires each to have the same log density and gradient as the page's hand-written Stan functions.
# `page` is the module holding research/epi_renewal/renewal.jl: it supplies the simulated data.

function epirenewal_delay_model(data = page.reporting_delay_data())
    @brm data begin
        mu    ~ Normal(1.0, 0.5; lower=0.0, upper=3.0)
        sigma ~ Normal(0.5, 0.25; lower=0.1, upper=2.0)
        # both ends known to the day; each row right-truncated at its own window
        delay .~ double_interval_censored.(LogNormal(mu, sigma), Uniform(0, 1), nothing, window;
            interval=1)
    end
end

function epirenewal_single_model(data = page.renewal_single_data())
    @brm data begin
        log_I0  ~ Normal(log(50.0), 0.5)
        cluster ~ Normal(0.0, 0.1; lower=0.0)
        log_R   ~ 1 + rw(time)
        effect(log_R, Intercept) ~ Normal(log(1.3), 0.1)
        sd(:, rw(time)) ~ Normal(0.0, 0.05)
        past    = seeded_history(log_I0, exp.(log_R), gen_pmf, 14)    # infections on days -13 … 0
        I       = renewal(gen_pmf, exp.(log_R), past)
        Y       = delay(delay_pmf, I, past)
        cases   ~ nb_cases(Y, cluster, observed)
    end
end

# both kernels as functions of the lag; the bodies read the shared data vectors
function epirenewal_single_model_functions(data = page.renewal_single_data())
    @brm data begin
        log_I0  ~ Normal(log(50.0), 0.5)
        cluster ~ Normal(0.0, 0.1; lower=0.0)
        log_R   ~ 1 + rw(time)
        effect(log_R, Intercept) ~ Normal(log(1.3), 0.1)
        sd(:, rw(time)) ~ Normal(0.0, 0.05)
        past    = seeded_history(log_I0, exp.(log_R), gen_pmf, 14)
        I       = renewal(exp.(log_R), past, 13) do s
            gen_pmf[s]
        end
        Y       = delay(I, past, 15) do d
            delay_pmf[d + 1]
        end
        cases   ~ nb_cases(Y, cluster, observed)
    end
end

# the reporting delay ESTIMATED inside the renewal model: its daily masses follow the sampled parameters
function epirenewal_estimated_delay_model(data = page.renewal_single_data())
    @brm data begin
        mu_delay    ~ Normal(1.5, 0.2)
        sigma_delay ~ Normal(0.5, 0.1; lower=0.0)
        log_I0  ~ Normal(log(50.0), 0.5)
        cluster ~ Normal(0.0, 0.1; lower=0.0)
        log_R   ~ 1 + rw(time)
        effect(log_R, Intercept) ~ Normal(log(1.3), 0.1)
        sd(:, rw(time)) ~ Normal(0.0, 0.05)
        past    = seeded_history(log_I0, exp.(log_R), gen_pmf, 14)
        I       = renewal(gen_pmf, exp.(log_R), past)
        masses  = censored_pmf(LogNormal(mu_delay, sigma_delay); D=15)   # lags 0 … 14
        Y       = delay(masses, I, past)
        cases   ~ nb_cases(Y, cluster, observed)
    end
end

# an estimated delay as a function of the lag: the `do` body reads a sampled parameter
function epirenewal_geometric_delay_model(data = page.renewal_single_data())
    @brm data begin
        p_delay ~ Beta(2.0, 4.0)
        log_I0  ~ Normal(log(50.0), 0.5)
        cluster ~ Normal(0.0, 0.1; lower=0.0)
        log_R   ~ 1 + rw(time)
        effect(log_R, Intercept) ~ Normal(log(1.3), 0.1)
        sd(:, rw(time)) ~ Normal(0.0, 0.05)
        past    = seeded_history(log_I0, exp.(log_R), gen_pmf, 14)
        I       = renewal(gen_pmf, exp.(log_R), past)
        Y       = delay(I, past, 15) do d                            # d = 0 … 14
            p_delay * (1 - p_delay)^d / (1 - (1 - p_delay)^15)
        end
        cases   ~ nb_cases(Y, cluster, observed)
    end
end

function epirenewal_patch_model(data = page.renewal_patch_data())
    @brm data begin
        gamma   ~ Normal(1.5, 0.5; lower=0.0)
        cluster ~ Normal(0.0, 0.1; lower=0.0)
        log_R   ~ 1 + rw(time) + cdar(week; by=patch, cor=C)
        effect(log_R, Intercept) ~ Normal(log(1.3), 0.1)
        sd(:, rw(time)) ~ Normal(0.0, 0.05)
        sd(:, cdar(week)) ~ Normal(0.0, 0.2)
        ar(:, cdar(week)) ~ Normal(0.8, 0.1)
        log_I0  ~ 0 + offset(seed_mean) + factor(patch)
        effect(log_I0, patch) ~ Normal(0.0, 0.5)
        seeds   = per_patch(log_I0, pop)                             # one seed per patch
        mixing  = gravity(pop, dist_flat, gamma)                     # P × P mixing weights
        past    = seeded_history(seeds, exp.(log_R), gen_pmf, 14)     # 14 × P
        I       = renewal(gen_pmf, exp.(log_R), past, mixing)
        Y       = delay(delay_pmf, I, past)
        cases   ~ nb_cases(Y, cluster, observed)
    end
end

# One declaration for line lists and counts that share a sampled reporting delay
# (`shared_delay.jl` simulates the data and fits it). The line list observes the
# delay through BRM's censored-delay family; the same LogNormal's daily masses
# (`censored_pmf`) convolve each zone's infections into its expected reports.
# Zones renew on their own (`mixing` is the identity) and pool their reproduction
# numbers: `(1 | zone)` around one shared walk.
function epirenewal_shared_delay_model(data = shared_delay_data())
    @brm data begin
        mu_delay    ~ Normal(1.5, 0.5)
        sigma_delay ~ truncated(Normal(0.5, 0.25); lower=0.05)
        report_delay .~ weighted.(double_interval_censored.(LogNormal(mu_delay, sigma_delay),
            Uniform(0, 1), nothing, obs_time; interval=1), fweights(n))
        delay_pmf = censored_pmf(LogNormal(mu_delay, sigma_delay); D=15)   # lags 0 … 14
        cluster ~ truncated(Normal(0.0, 0.1); lower=0.0)
        log_R   ~ 1 + rw(time) + (1 | zone)
        effect(log_R, Intercept) ~ Normal(log(1.3), 0.1)
        sd(:, rw(time)) ~ Normal(0.0, 0.05)
        sd(log_R, zone) ~ truncated(Normal(0.0, 0.2); lower=0.0)
        log_I0  ~ 0 + offset(seed_mean) + factor(zone)
        effect(log_I0, zone) ~ Normal(0.0, 0.5)
        seeds   = per_patch(log_I0, pop)                              # one seed per zone
        past    = seeded_history(seeds, exp.(log_R), gen_pmf, 14)      # 14 × zones
        I       = renewal(gen_pmf, exp.(log_R), past, mixing)
        Y       = delay(delay_pmf, I, past)
        cases   ~ nb_cases(Y, cluster, observed)
    end
end

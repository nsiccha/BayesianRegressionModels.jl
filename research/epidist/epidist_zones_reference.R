# epidist reference with delays that vary by zone: simulate line lists in four
# zones, each with its own lognormal delay, fit epidist's marginal model with
# partial pooling on both delay parameters,
#
#     bf(mu ~ 1 + (1 | zone), sigma ~ 1 + (1 | zone)),
#
# and export its brms-generated Stan program, the Stan data and the aggregated
# rows, for the parity and fit comparison in `epidist_zones.jl`.
#
#   Rscript research/epidist/epidist_zones_reference.R <outdir> <rows_per_zone> <seed>
#
# Library: epidist 1.0.0, brms and cmdstanr, optionally from an extra R library
# named by R_EPIDIST_LIB; CmdStan from CMDSTAN (default ~/.cmdstan/cmdstan-2.40.0).
args <- commandArgs(trailingOnly = TRUE)
outdir <- if (length(args) >= 1) args[[1]] else "research/epidist/results/zones"
per_zone <- if (length(args) >= 2) as.integer(args[[2]]) else 60L
seed <- if (length(args) >= 3) as.integer(args[[3]]) else 101L
lib <- Sys.getenv("R_EPIDIST_LIB", "")
if (nzchar(lib)) .libPaths(c(lib, .libPaths()))
suppressPackageStartupMessages({
  library(epidist); library(dplyr); library(cmdstanr); library(jsonlite)
})
cmdstan <- Sys.getenv("CMDSTAN", path.expand("~/.cmdstan/cmdstan-2.40.0"))
set_cmdstan_path(cmdstan)
dir.create(outdir, recursive = TRUE, showWarnings = FALSE)

# --- simulation: one outbreak per zone, each zone's own delay ---------------
truth <- data.frame(zone = c("A", "B", "C", "D"),
                    meanlog = c(1.5, 1.7, 1.9, 2.1),
                    sdlog = c(0.40, 0.50, 0.60, 0.45))
obs_time <- 25
obs <- bind_rows(lapply(seq_len(nrow(truth)), function(k) {
  simulate_gillespie(seed = seed + k) |>
    simulate_secondary(meanlog = truth$meanlog[k], sdlog = truth$sdlog[k]) |>
    mutate(zone = truth$zone[k])
})) |>
  mutate(ptime_lwr = floor(.data$ptime), ptime_upr = .data$ptime_lwr + 1,
         stime_lwr = floor(.data$stime), stime_upr = .data$stime_lwr + 1,
         obs_time = obs_time)
truncated_obs <- obs |> filter(.data$stime_upr <= .data$obs_time)
set.seed(seed)
sampled <- truncated_obs |> group_by(.data$zone) |>
  slice_sample(n = per_zone, replace = FALSE) |> ungroup()
linelist <- as_epidist_linelist_data(
  sampled$ptime_lwr, sampled$ptime_upr, sampled$stime_lwr, sampled$stime_upr,
  obs_time = sampled$obs_time)
linelist$zone <- sampled$zone
marginal <- as_epidist_marginal_model(linelist)
formula <- brms::bf(mu ~ 1 + (1 | zone), sigma ~ 1 + (1 | zone))

# --- the exact program and data epidist hands to Stan ------------------------
code <- epidist(data = marginal, formula = formula, fn = brms::make_stancode)
sdata <- epidist(data = marginal, formula = formula, fn = brms::make_standata)
writeLines(code, file.path(outdir, "epidist_zones.stan"))
cmdstanr::write_stan_json(unclass(sdata)[names(sdata)], file.path(outdir, "epidist_zones.data.json"))
# brms numbers the zones by their sorted labels (J_1, J_2).
write_json(list(zones = sort(unique(sampled$zone)), n_linelist = nrow(linelist),
                n_rows = sdata$N, per_zone = per_zone, seed = seed, obs_time = obs_time,
                truth = truth,
                versions = list(epidist = as.character(packageVersion("epidist")),
                                brms = as.character(packageVersion("brms")),
                                primarycensored = as.character(packageVersion("primarycensored")),
                                cmdstan = cmdstanr::cmdstan_version())),
           file.path(outdir, "zones_meta.json"), digits = NA, auto_unbox = TRUE)
cat("rows", sdata$N, "from", nrow(linelist), "line-list rows\n")

# --- epidist's own fit: 4 chains x (1000 warmup + 1000 draws), one core -------
t_fit <- system.time(fit <- epidist(data = marginal, formula = formula, chains = 4, cores = 1,
                                    iter = 2000, seed = 1, backend = "cmdstanr", refresh = 0))[["elapsed"]]
draws <- posterior::as_draws_df(fit)
keep <- c("b_Intercept", "b_sigma_Intercept", "sd_zone__Intercept", "sd_zone__sigma_Intercept",
          grep("^r_zone(__sigma)?\\[", names(draws), value = TRUE))
summ <- posterior::summarise_draws(posterior::subset_draws(draws, keep))
times <- rstan::get_elapsed_time(fit$fit)
write_json(list(wall_s = t_fit,
                stan_warmup_s = as.numeric(times[, "warmup"]), stan_sample_s = as.numeric(times[, "sample"]),
                summary = as.data.frame(summ),
                divergences = rstan::get_num_divergent(fit$fit)),
           file.path(outdir, "epidist_fit.json"), digits = NA, auto_unbox = TRUE)
print(summ, n = 50)
cat("wall (incl. compile)", t_fit, "s; chain totals", rowSums(times), "\n")

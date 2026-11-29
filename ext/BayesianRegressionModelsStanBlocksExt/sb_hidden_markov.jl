# Moved from src/sb_hidden_markov.jl: the definitions that use StanBlocks.

StanBlocks.@deffun begin
    "The log density of one sequence under a hidden Markov chain (forward algorithm, log weights)."
    brm_hidden_markov_lpdfs(y::vector[hmm_T], log_initial::vector[hmm_K],
            log_transition::matrix[hmm_K, hmm_K], emit, emit_rng)::real = begin
        hmm_alpha::vector[hmm_K]
        hmm_next::vector[hmm_K]
        hmm_total::real = 0.0
        for hmm_t in 1:hmm_T
            for hmm_j in 1:hmm_K
                if hmm_t == 1
                    hmm_next[hmm_j] = log_initial[hmm_j] + emit(y[hmm_t], hmm_j, hmm_t)
                else
                    hmm_next[hmm_j] = log_sum_exp(hmm_alpha + log_transition[:, hmm_j]) +
                        emit(y[hmm_t], hmm_j, hmm_t)
                end
            end
            hmm_alpha = hmm_next
        end
        if hmm_T > 0
            hmm_total = log_sum_exp(hmm_alpha)
        end
        return hmm_total
    end
    @lpxf brm_hidden_markov_lpdf(y::vector[hmm_T], log_initial::vector[hmm_K],
            log_transition::matrix[hmm_K, hmm_K], emit, emit_rng)::real =
        brm_hidden_markov_lpdfs(y, log_initial, log_transition, emit, emit_rng)
    "One forward simulation of a sequence: the state from its log weights, then the state's emission."
    brm_hidden_markov_rng(vector[hmm_T], log_initial::vector[hmm_K],
            log_transition::matrix[hmm_K, hmm_K], emit, emit_rng)::vector[hmm_T] = begin
        hmm_y::vector[hmm_T]
        hmm_z = 1
        for hmm_t in 1:hmm_T
            if hmm_t == 1
                hmm_z = categorical_logit_rng(log_initial)
            else
                hmm_z = categorical_logit_rng(log_transition[hmm_z, :]')
            end
            hmm_y[hmm_t] = emit_rng(hmm_z, hmm_t)
        end
        return hmm_y
    end
    "The log probability of one integer sequence under a hidden Markov chain (forward algorithm, log weights)."
    brm_hidden_markov_discrete_lpmfs(y::int[hmm_T], log_initial::vector[hmm_K],
            log_transition::matrix[hmm_K, hmm_K], emit, emit_rng)::real = begin
        hmm_alpha::vector[hmm_K]
        hmm_next::vector[hmm_K]
        hmm_total::real = 0.0
        for hmm_t in 1:hmm_T
            for hmm_j in 1:hmm_K
                if hmm_t == 1
                    hmm_next[hmm_j] = log_initial[hmm_j] + emit(y[hmm_t], hmm_j, hmm_t)
                else
                    hmm_next[hmm_j] = log_sum_exp(hmm_alpha + log_transition[:, hmm_j]) +
                        emit(y[hmm_t], hmm_j, hmm_t)
                end
            end
            hmm_alpha = hmm_next
        end
        if hmm_T > 0
            hmm_total = log_sum_exp(hmm_alpha)
        end
        return hmm_total
    end
    @lpxf brm_hidden_markov_discrete_lpmf(y::int[hmm_T], log_initial::vector[hmm_K],
            log_transition::matrix[hmm_K, hmm_K], emit, emit_rng)::real =
        brm_hidden_markov_discrete_lpmfs(y, log_initial, log_transition, emit, emit_rng)
    "One forward simulation of an integer sequence."
    brm_hidden_markov_discrete_rng(int[hmm_T], log_initial::vector[hmm_K],
            log_transition::matrix[hmm_K, hmm_K], emit, emit_rng)::int[hmm_T] = begin
        hmm_y::int[hmm_T]
        hmm_z = 1
        for hmm_t in 1:hmm_T
            if hmm_t == 1
                hmm_z = categorical_logit_rng(log_initial)
            else
                hmm_z = categorical_logit_rng(log_transition[hmm_z, :]')
            end
            hmm_y[hmm_t] = emit_rng(hmm_z, hmm_t)
        end
        return hmm_y
    end
    # State k's (and step t's) entry of a broadcast emission argument, by
    # Julia's broadcasting rules: a number is shared, a vector is read at its
    # state, a states × steps matrix at its state and step; an axis of length
    # one is shared.
    brm_hmm_at(x::real, hmm_k::int, hmm_t::int)::real = x
    brm_hmm_at(x::int, hmm_k::int, hmm_t::int)::int = x
    brm_hmm_at(x::vector[hmm_n], hmm_k::int, hmm_t::int)::real =
        x[hmm_n == 1 ? 1 : hmm_k]
    brm_hmm_at(x::int[hmm_n], hmm_k::int, hmm_t::int)::int =
        x[hmm_n == 1 ? 1 : hmm_k]
    brm_hmm_at(x::matrix[hmm_m, hmm_n], hmm_k::int, hmm_t::int)::real =
        x[hmm_m == 1 ? 1 : hmm_k, hmm_n == 1 ? 1 : hmm_t]
end

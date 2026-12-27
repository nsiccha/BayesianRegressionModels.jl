# A keyed collection whose members return a number for some records and a
# vector for others, or vectors of different lengths, joins its members' rows
# (`_brm_concat_members`) before a parent `@plate` reads them with
# `brm_subject_value`, as `test/component_collection_subject_gather.jl` checks
# against Stan.
module KeyedMembers
using BayesianRegressionModels, Distributions
"A record's readings: its grid or its level, moved by a bias of its own."
@brm function reading(entry)
    bias ~ Normal(0, 1)
    if entry.series
        value = bias .+ entry.grid
    else
        value = bias + entry.level
    end
    return (; value)
end
"A record's grid, moved by a bias of its own or scaled by it."
@brm function scaled_reading(entry)
    bias ~ Normal(0, 1)
    if entry.series
        value = bias .+ entry.grid
    else
        value = bias .* entry.grid
    end
    return (; value)
end
gathered = @brm begin
    for entry in records
        channels[entry.id] ~ reading(entry)
    end
    values = channels.value
    n_members = constant(length(records))
    @plate for i in eachindex(y)
        selected = [brm_subject_value(values[j], i) for j in 1:n_members]
        shared[i] = sum(weights .* selected)
        y[i] ~ Normal(shared[i], 1)
    end
end
gathered_scaled = @brm begin
    for entry in records
        channels[entry.id] ~ scaled_reading(entry)
    end
    values = channels.value
    n_members = constant(length(records))
    @plate for i in eachindex(y)
        selected = [brm_subject_value(values[j], i) for j in 1:n_members]
        shared[i] = sum(weights .* selected)
        y[i] ~ Normal(shared[i], 1)
    end
end

function examples()
    vector_b = (; id = :b, series = true, grid = [0.5, 1.2, -0.3], level = 0.0)
    vector_a = (; id = :a, series = true, grid = [1.1, -0.2, 0.7], level = 0.0)
    scalar_b = (; id = :b, series = false, grid = Float64[], level = 0.4)
    scalar_a = (; id = :a, series = false, grid = Float64[], level = -0.3)
    joined(records) = (; records, weights = [0.3, 0.8], y = [0.2, -0.1, 0.3])
    longer = (; id = :a, series = false, grid = [1.1, -0.2, 0.7, 0.4], level = 0.0)
    (; vector_first=gathered(joined([vector_b, scalar_a])),
       scalar_first=gathered(joined([scalar_b, vector_a])),
       two_vectors=gathered(joined([vector_b, vector_a])),
       two_scalars=gathered(joined([scalar_b, scalar_a])),
       unequal_lengths=gathered_scaled(joined([vector_b, longer])))
end
end

# Run: julia --startup-file=no --project=test test/description_cell_combinators.jl
#
# A `@plate for` cell resolves StanBlocks' builtin vocabulary first, so an
# in-cell `censored`/`truncated`/`weighted`/`interval_censored` is StanBlocks'
# distribution combinator, not the formula-level wrapper. Both spellings it
# accepts are built-in scientific descriptions: the call form, whose family is
# an argument child, and the token form, whose family is a `:family` child over
# the token's arguments (snag in-cell-censored-aaf99cff).
using Test, BayesianRegressionModels
using Distributions: Exponential, Normal
import StanBlocks

const combinator_data = (;
    subject=[1, 2], obs_subject=[1, 2, 1],
    time=[0.2, 0.3, 0.8], lloq=[0.1, 0.1, 0.1], weight=[1.0, 0.5, 0.25],
    lo=[0.0, 0.1, 0.2], hi=[0.5, 0.6, 0.9], y=[[0.4, 1.2], [0.6]],
)
const SB = StanBlocks.stan.builtin

describe(builder, data=combinator_data) =
    brm_description(SBBRMI(builder(data); mod=@__MODULE__, total_groups=()))
components(r, f) = filter(c -> c.callable === f, brm_description_components(r))
covered(r, c) = only(filter(x -> x.id == c.id, r.coverage)).status === :covered

const call_censored = @brm begin
    sigma_add ~ Exponential(1)
    sigma_prop ~ Exponential(1)
    eta ~ 1 + (1 | p | subject)
    obs = groups(obs_subject => subject)
    @plate for i in eachindex(subject)
        loc[i] = exp(eta[i]) .+ time[obs[i]]
        y[i] .~ censored.(Normal.(loc[i], addprop(loc[i], sigma_add, sigma_prop)),
            lloq[obs[i]], nothing)
    end
end

@testset "in-cell call-form censored is a built-in description" begin
    for data in (combinator_data, Base.structdiff(combinator_data, NamedTuple{(:y,)}))
        r = describe(call_censored, data)
        @test r.complete
        @test isempty(r.diagnostics)
        c = only(components(r, SB.censored))
        @test SB.censored !== censored
        @test covered(r, c)
        @test only(c.children).callable === Normal
        @test covered(r, only(c.children))
        cases = only(filter(e -> startswith(e, "p(y)=\\begin{cases}"), r.equations))
        @test occursin("F(", cases) && occursin("&y=", cases)
        # No upper row is read from the family's arguments.
        @test !occursin("1-F(", cases)
    end
end

@testset "in-cell censoring shares the formula wrapper's law" begin
    # The formula wrapper over the collected plate result, one number per
    # subject: a law over a vector per subject would be a `Normal` of a vector.
    formula = @brm begin
        sigma_add ~ Exponential(1)
        sigma_prop ~ Exponential(1)
        eta ~ 1 + (1 | p | subject)
        @plate for i in eachindex(subject)
            loc[i] = exp(eta[i]) + time[i]
        end
        y .~ censored.(Normal.(loc, addprop(loc, sigma_add, sigma_prop)), lloq, nothing)
    end
    top = describe(formula, (; subject=[1, 2, 3], time=[0.2, 0.3, 0.8], y=[0.4, 1.2, 0.6],
        lloq=[0.1, 0.1, 0.1]))
    cell = describe(call_censored)
    @test top.complete && cell.complete
    prose(r) = filter(p -> startswith(p, "Censoring contributes"), r.prose)
    @test !isempty(prose(top)) && prose(top) == prose(cell)
end

@testset "token-form combinators describe their family as a child" begin
    censored_token = @brm begin
        eta ~ 1 + (1 | p | subject)
        obs = groups(obs_subject => subject)
        @plate for i in eachindex(subject)
            loc[i] = exp(eta[i]) .+ time[obs[i]]
            y[i] ~ censored(normal, loc[i], 0.3; lower=lloq[obs[i]])
        end
    end
    r = describe(censored_token)
    @test r.complete
    c = only(components(r, SB.censored))
    family = only(filter(x -> last(x.id) === :family, c.children))
    @test family.callable === SB.normal
    @test family.id == (c.id..., :family)
    @test length(family.arguments) == 2 && last(family.arguments) == 0.3
    @test covered(r, c) && covered(r, family)
    cases = only(filter(e -> startswith(e, "p(y)=\\begin{cases}"), r.equations))
    # The token's arguments are not bounds: 0.3 is the SD, never an upper limit.
    @test !occursin("1-F(", cases) && !occursin("0.3", cases)

    # A family hook sees the family by its actual callable and token arguments.
    hook = SB.normal => x -> BRMDescriptionFragment(prose=("family hook",), covers=(x.id,))
    hooked = brm_description(SBBRMI(censored_token(combinator_data); mod=@__MODULE__,
        total_groups=()); hooks=(hook,))
    @test hooked.complete
    @test "family hook" in hooked.prose
end

@testset "in-cell truncated, weighted and interval_censored" begin
    truncated_call = @brm begin
        eta ~ 1 + (1 | p | subject)
        obs = groups(obs_subject => subject)
        @plate for i in eachindex(subject)
            loc[i] = exp(eta[i]) .+ time[obs[i]]
            y[i] .~ truncated.(Normal.(loc[i], 0.3), 0.0, nothing)
        end
    end
    weighted_token = @brm begin
        eta ~ 1 + (1 | p | subject)
        obs = groups(obs_subject => subject)
        @plate for i in eachindex(subject)
            loc[i] = exp(eta[i]) .+ time[obs[i]]
            y[i] ~ weighted(normal, weight[obs[i]], loc[i], 0.3)
        end
    end
    interval_token = @brm begin
        eta ~ 1 + (1 | p | subject)
        obs = groups(obs_subject => subject)
        @plate for i in eachindex(subject)
            loc[i] = exp(eta[i]) .+ time[obs[i]]
            y[i] ~ interval_censored(normal, lo[obs[i]],
                hi[obs[i]], loc[i], 0.3)
        end
    end
    r = describe(truncated_call)
    @test r.complete
    @test covered(r, only(components(r, SB.truncated)))
    @test any(e -> occursin("\\mathbf1\\{0.0\\le y\\le \\infty\\}", e), r.equations)

    r = describe(weighted_token)
    @test r.complete
    w = only(components(r, SB.weighted))
    @test only(filter(x -> last(x.id) === :family, w.children)).callable === SB.normal
    @test any(e -> startswith(e, "\\log\\mathcal L=\\sum_j "), r.equations)

    r = describe(interval_token)
    @test r.complete
    i = only(components(r, SB.interval_censored))
    family = only(filter(x -> last(x.id) === :family, i.children))
    @test family.callable === SB.normal && length(family.arguments) == 2
    @test any(e -> startswith(e, "\\mathcal L=F("), r.equations)
end

@testset "weighted over an in-cell censored law keeps its bounds in both spellings" begin
    weighted_call = @brm begin
        eta ~ 1 + (1 | p | subject)
        obs = groups(obs_subject => subject)
        @plate for i in eachindex(subject)
            loc[i] = exp(eta[i]) .+ time[obs[i]]
            y[i] .~ weighted.(censored.(Normal.(loc[i], 0.3), lloq[obs[i]], nothing),
                weight[obs[i]])
        end
    end
    weighted_token = @brm begin
        eta ~ 1 + (1 | p | subject)
        obs = groups(obs_subject => subject)
        @plate for i in eachindex(subject)
            loc[i] = exp(eta[i]) .+ time[obs[i]]
            y[i] ~ weighted(censored, weight[obs[i]], normal, loc[i], 0.3;
                lower=lloq[obs[i]])
        end
    end
    cases(r) = only(filter(e -> startswith(e, "p(y)=\\begin{cases}"), r.equations))
    call, token = describe(weighted_call), describe(weighted_token)
    @test call.complete && token.complete
    # The token's `lower=` rides on `weighted` but bounds its censored family.
    @test occursin("F(", cases(token)) && occursin("&y=", cases(token))
    @test cases(token) == cases(call)
    @test any(e -> startswith(e, "\\log\\mathcal L=\\sum_j "), token.equations)
    w = only(components(token, SB.weighted))
    c = only(filter(x -> last(x.id) === :family, w.children))
    @test c.callable === SB.censored && haskey(c.keywords, :lower)
    family = only(filter(x -> last(x.id) === :family, c.children))
    @test family.callable === SB.normal && length(family.arguments) == 2
    @test covered(token, c) && covered(token, family)
end

# A cell law that broadcasts takes its bounds by position (snag
# censored-bounds-a6c0c5df). `law` is the observation of the toy cell.
macro toy_cell(law)
    esc(quote
        @brm begin
            eta ~ 1 + (1 | p | subject)
            obs = groups(obs_subject => subject)
            @plate for i in eachindex(subject)
                loc[i] = exp(eta[i]) .+ time[obs[i]]
                $law
            end
        end
    end)
end
# The toy cell of one number.
macro toy_number(law)
    esc(quote
        @brm begin
            eta ~ 1 + (1 | p | subject)
            @plate for i in eachindex(subject)
                loc[i] = exp(eta[i]) + time[i]
                $law
            end
        end
    end)
end
density(r) = only(filter(e -> startswith(e, "p(y)="), r.equations))
function described_density(builder, data=combinator_data)
    r = describe(builder, data)
    @test r.complete && isempty(r.diagnostics)
    density(r)
end

@testset "positional bounds in a cell are described with their open side" begin
    lower = described_density(@toy_cell(
        y[i] .~ censored.(Normal.(loc[i], 0.3), lo[obs[i]], nothing)))
    upper = described_density(@toy_cell(
        y[i] .~ censored.(Normal.(loc[i], 0.3), nothing, hi[obs[i]])))
    both = described_density(@toy_cell(
        y[i] .~ censored.(Normal.(loc[i], 0.3), lo[obs[i]], hi[obs[i]])))
    # Three different laws, none of them unbounded.
    @test allunique((lower, upper, both))
    @test occursin("F(", lower) && !occursin("1-F(", lower)
    @test occursin("1-F(", upper) && count("&y=", upper) == 1
    @test occursin("1-F(", both) && count("&y=", both) == 2
    @test !any(occursin("\\mathbb R"), (lower, upper, both))
    # Inside `weighted` the bounds are those of the censored law.
    @test described_density(@toy_cell(y[i] .~ weighted.(
        censored.(Normal.(loc[i], 0.3), lo[obs[i]], nothing), weight[obs[i]]))) == lower

    truncated_both = described_density(@toy_cell(
        y[i] .~ truncated.(Normal.(loc[i], 0.3), 0.0, 5.0)))
    @test occursin("\\mathbf1\\{0.0\\le y\\le 5.0\\}", truncated_both)
    # A dotted cell law takes its bounds by position only, so the keyword
    # spelling is a formula's.
    @test truncated_both == described_density((@brm begin
        mu ~ 1 + x
        y .~ truncated.(Normal.(mu, 0.3); lower=0.0, upper=5.0)
    end), (; x=[0.1, 0.2, 0.3], y=[0.4, 1.2, 0.6]))
end

@testset "one number per cell: positional bounds are described as the keyword ones" begin
    # A cell of several entries has no undotted law, so only this one can give
    # its bounds by keyword.
    data = (; subject=[1, 2], time=[0.2, 0.3], lo=[0.0, 0.1],
        hi=[0.5, 0.9], y=[0.4, 1.2])
    for (keyword, positional) in (
            @toy_number(y[i] ~ censored(Normal(loc[i], 0.3); lower=lo[i])) =>
                @toy_number(y[i] .~ censored.(Normal.(loc[i], 0.3), lo[i], nothing)),
            # The keyword `upper=nothing` is no limit either.
            @toy_number(y[i] ~ censored(Normal(loc[i], 0.3); lower=lo[i], upper=nothing)) =>
                @toy_number(y[i] .~ censored.(Normal.(loc[i], 0.3), lo[i], nothing)),
            @toy_number(y[i] ~ censored(Normal(loc[i], 0.3); upper=hi[i])) =>
                @toy_number(y[i] .~ censored.(Normal.(loc[i], 0.3), nothing, hi[i])),
            @toy_number(y[i] ~ censored(Normal(loc[i], 0.3); lower=lo[i], upper=hi[i])) =>
                @toy_number(y[i] .~ censored.(Normal.(loc[i], 0.3), lo[i], hi[i])),
            @toy_number(y[i] ~ truncated(Normal(loc[i], 0.3); lower=0.0, upper=5.0)) =>
                @toy_number(y[i] .~ truncated.(Normal.(loc[i], 0.3), 0.0, 5.0)))
        @test described_density(keyword, data) == described_density(positional, data)
    end
end

@testset "a formula's positional `nothing` leaves its side open" begin
    formula = @brm begin
        mu ~ 1 + x
        y .~ censored.(Normal.(mu, 1.0), lloq, nothing)
    end
    data = (; x=[0.1, 0.2, 0.3], y=[0.4, 1.2, 0.6], lloq=[0.1, 0.1, 0.1])
    r = describe(formula, data)
    @test r.complete
    @test occursin("F(", density(r)) && !occursin("1-F(", density(r))
    @test !occursin("nothing", density(r))
end

@testset "a latent through a bijection keeps its positional bound" begin
    shares = @brm begin
        sigma ~ Exponential(1)
        @plate for i in eachindex(total)
            T::shares(total[i]) .~ truncated.(Normal.(loc[i], sigma), y_lower[i], nothing)
            y[i] .~ Normal.(T, 0.7)
        end
    end
    r = describe(shares, (; loc=[[1.0, 1.5], [1.0]], y_lower=[[1.0, 2.0], [2.0]],
        total=[8.0, 2.0], y=[[2.5, 5.5], [2.1]]))
    c = only(components(r, SB.truncated))
    @test covered(r, c)
    @test occursin("lower", density(r)) && !occursin("-\\infty", density(r))
end

@testset "bounds that are not read leave a coverage gap" begin
    c = only(components(describe(call_censored), SB.censored))
    call(arguments, keywords) = BRMDescriptionContext(c.id, c.kind, c.callable, arguments,
        keywords, c.axes, c.outputs, c.priors, c.fitted_constants, c.children, c.provenance,
        c.notation, c.bindings)
    law = first(c.arguments)
    # The built-in description, which `nothing` leaves a gap.
    fragment(arguments, keywords=(;)) =
        BayesianRegressionModels._brmd_builtin_call(SB.censored, call(arguments, keywords))
    @test fragment((law, 0.1, nothing)) isa BRMDescriptionFragment
    @test fragment((law,), (; lower=0.1)) isa BRMDescriptionFragment
    @test fragment((SB.normal, 0.5, 0.3), (; lower=0.1)) isa BRMDescriptionFragment
    @test fragment((law,)) === nothing
    @test fragment((law, 0.1, 0.9, 2.0)) === nothing
    @test fragment((law, 0.1, nothing), (; upper=0.9)) === nothing
    # A family token's arguments are never bounds.
    @test fragment((SB.normal, 0.5, 0.3)) === nothing

    # An infinite bound leaves its side open, as `nothing` does. A law carries
    # `Inf` as a name and `-Inf` as a call before BRM lowers the cell to Stan.
    infinite = BRMDescriptionReference(:Inf, :local)
    negative = BRMDescriptionContext((c.id..., :negative), :call, -, (infinite,), (;), (), (),
        (), (), (), c.provenance, (), ())
    equation(arguments) = only(fragment(arguments).equations)
    for open_side in (Inf, infinite)
        @test equation((law, 0.1, open_side)) == equation((law, 0.1, nothing))
    end
    for open_side in (-Inf, negative)
        @test equation((law, open_side, 0.9)) == equation((law, nothing, 0.9))
    end
end

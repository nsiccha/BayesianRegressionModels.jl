# Verify that every `@docs` entry in `docs/src/api.md` resolves to a bound
# docstring in `BayesianRegressionModels` or its StanBlocks extension, so a
# misplaced docstring (such as inserting a helper or `const` between a docstring
# and its function) fails here in seconds rather than only in `Docs.yml`.
# Run: julia --project=test test/api_docstrings.jl
using Test, BayesianRegressionModels, Distributions, StanBlocks

const _API_DOC_PATH = joinpath(@__DIR__, "..", "docs", "src", "api.md")

function _api_docs_entries(path::AbstractString)
    entries = String[]
    in_docs = false
    for raw in eachline(path)
        line = strip(raw)
        if line == "```@docs"
            in_docs = true
            continue
        elseif in_docs && line == "```"
            in_docs = false
            continue
        elseif in_docs && !isempty(line)
            push!(entries, line)
        end
    end
    return entries
end

function _api_doc_binding(entry::AbstractString)
    base = first(split(entry, '('; limit=2))
    if startswith(base, "Main.StanBlocks.")
        return Base.Docs.Binding(StanBlocks, Symbol(base[(ncodeunits("Main.StanBlocks.") + 1):end]))
    elseif startswith(base, "StanBlocks.")
        return Base.Docs.Binding(StanBlocks, Symbol(base[(ncodeunits("StanBlocks.") + 1):end]))
    elseif startswith(base, "BayesianRegressionModels.")
        return Base.Docs.Binding(BayesianRegressionModels,
            Symbol(base[(ncodeunits("BayesianRegressionModels.") + 1):end]))
    else
        return Base.Docs.Binding(BayesianRegressionModels, Symbol(base))
    end
end

@testset "api.md @docs bindings" begin
    stan_ext = Base.get_extension(BayesianRegressionModels, :BayesianRegressionModelsStanBlocksExt)
    @test stan_ext !== nothing
    brm_meta = Base.Docs.meta(BayesianRegressionModels)
    ext_meta = Base.Docs.meta(stan_ext)

    entries = _api_docs_entries(_API_DOC_PATH)
    @test !isempty(entries)
    missing_docs = [entry for entry in entries
                    if !(haskey(brm_meta, _api_doc_binding(entry)) ||
                         haskey(ext_meta, _api_doc_binding(entry)))]
    @test isempty(missing_docs)

    # Regression guard for BRM 0.3.9 (`Docs.yml` run 49315298300): `double_interval_censored`'s
    # docstring must stay attached to `double_interval_censored`, never to the internal slot
    # constant or helper defined above it.
    for sym in (:PrimaryCensored, :primary_censored, :DoubleIntervalCensored, :double_interval_censored)
        @test haskey(brm_meta, Base.Docs.Binding(BayesianRegressionModels, sym))
    end
    @test !haskey(brm_meta, Base.Docs.Binding(BayesianRegressionModels, :_BRM_DOUBLE_INTERVAL_CENSORED_SLOTS))
    dic_doc = string(@doc double_interval_censored)
    @test !occursin("No documentation found.", dic_doc)
    @test occursin("double_interval_censored(dist, primary_event", dic_doc)

    # Constructors remain identical after reordering helper definitions above the docstring.
    d_kw = double_interval_censored(LogNormal(1.6, 0.5);
        primary_event=Uniform(0, 1), upper=12.0, interval=1.0)
    @test double_interval_censored(LogNormal(1.6, 0.5), Uniform(0, 1), nothing, 12.0, 1.0) == d_kw
    @test double_interval_censored(LogNormal(1.6, 0.5), nothing, nothing, 12.0; interval=1.0) == d_kw
end

@testset "every exported name is defined" begin
    undefined = filter(name -> !isdefined(BayesianRegressionModels, name),
        names(BayesianRegressionModels))
    @test undefined == Symbol[]
end

# Run with --project=research/adaptive_centering/plots: AoV remains optional.
using Test, BayesianRegressionModels, TreeArrays, AlgebraOfVega, JSON

function objects(value)
    if value isa AbstractDict
        vcat([value], reduce(vcat, (objects(v) for v in values(value)); init=Any[]))
    elseif value isa AbstractVector
        reduce(vcat, (objects(v) for v in value); init=Any[])
    else
        Any[]
    end
end

# Inline data tables: `values` holding row objects, outside AoV's `_aov*`
# runtime records (a summarised figure keeps a copy of its rows in
# `_aovSummary`). AoV also writes `values` on an axis that lists its ticks
# (every log axis since AoV 0.2.40), so a bare `haskey(d, "values")` can find a
# tick list beside the table.
spec_objects(value) = value isa AbstractDict ?
    vcat([value], reduce(vcat, (spec_objects(v) for (k, v) in value
                                if !startswith(string(k), "_aov")); init=Any[])) :
    value isa AbstractVector ? reduce(vcat, (spec_objects(v) for v in value); init=Any[]) :
    Any[]
datatables(spec) = filter(d -> get(d, "values", nothing) isa AbstractVector &&
    all(r -> r isa AbstractDict, d["values"]), spec_objects(spec))

# The value axis title of a ribbon figure and what its tooltip calls the estimate.
function intervals_named(spec)
    axis = only(unique(string(d["y"]["title"]) for d in objects(spec)
                       if get(d, "y", nothing) isa AbstractDict && get(d["y"], "title", nothing) isa AbstractString))
    rows = unique(string(d["title"]) for d in objects(spec)
                  if startswith(string(get(d, "title", "")), axis * ": "))
    axis, chopprefix(only(rows), axis * ": ")
end

@testset "optional AoV diagnostic specifications" begin
    @test !isnothing(Base.get_extension(BayesianRegressionModels,
                                       :BayesianRegressionModelsAlgebraOfVegaExt))
    draws = reshape(collect(1.0:15.0), 5, 3)
    posterior = to_vegalite(brm_posteriorplot(draws; x=[2, 4, 6], probs=[0.9, 0.8, 0.5]);
                            interactive=false)
    tables = datatables(posterior)
    @test !isempty(tables)
    @test all(d -> !haskey(d, "params"), objects(posterior))
    @test_throws DimensionMismatch brm_posteriorplot(draws; x=[1, 2])
    @test_throws ErrorException brm_posteriorplot(draws; probs=[1.0])
    @test_throws ErrorException brm_posteriorplot(draws; probs=[0.5, 0.9])
    @test_throws ErrorException brm_posteriorplot(draws; probs=Float64[])
    @test_throws ErrorException brm_posteriorplot(fill(NaN, 2, 3))

    # The figure says which intervals it draws: on the axis their masses and
    # kind, and in the tooltip the point and the widest band.
    @test intervals_named(posterior) == ("Response (90/80/50% ETI)", "median (90% interval)")
    saved = [(; time, q05=0.0, q10=0.1, q25=0.2, q50=0.5, q75=0.8, q90=0.9, q95=1.0)
             for time in 1:3]
    @test intervals_named(to_vegalite(brm_posteriorplot(saved; ylabel="Level"); interactive=false)) ==
        ("Level (90/80/50% ETI)", "median (90% interval)")
    # Bands the caller names without their masses are not guessed.
    own = to_vegalite(brm_posteriorplot(saved; bands=[:q10 => :q90]); interactive=false)
    @test intervals_named(own) == ("Response", "median (q10–q90)")
    @test_throws ArgumentError brm_posteriorplot(saved; how=:other)
    # A draws matrix is summarized by equal tails only.
    @test_throws ArgumentError brm_posteriorplot(draws; how=:hdi)

    observations = (; x=[2, 4, 6], response=[5.0, 8.0, 11.0])
    observed = to_vegalite(brm_posteriorplot(draws; x=observations.x, observations);
                            interactive=false)
    @test any(d -> get(d, "size", nothing) == 24.5, objects(observed))
    larger_observed = to_vegalite(brm_posteriorplot(draws; x=observations.x,
        observations, observation_markersize=10); interactive=false)
    @test any(d -> get(d, "size", nothing) == 50, objects(larger_observed))
    @test datatables(observed) ==
          datatables(larger_observed)

    rows = [(; coordinate=Float64(i), gradient=-2.0i,
               configuration=c, basis_label="Basis 01")
            for c in ("NCP", "Post-hoc", "Online") for i in 1:2000]
    gradient = to_vegalite(brm_gradientplot(rows); interactive=false)
    @test any(d -> get(d, "x", nothing) == "independent" &&
                   get(d, "y", nothing) == "independent", objects(gradient))
    @test all(d -> !haskey(d, "params"), objects(gradient))
    @test any(d -> haskey(d, "values") && length(d["values"]) == 6000, objects(gradient))
    @test sizeof(JSON.json(gradient)) > 48 * 1024 # No scientific data cap in BRM.

    pair_rows = [(; hyperparameter=exp(i/100), coordinate=Float64(i),
                   parameter=p, basis_label="Basis 20")
                 for p in ("Length scale", "Marginal SD") for i in 1:5]
    pair = to_vegalite(brm_pairplot(pair_rows); interactive=false)
    @test any(d -> get(d, "type", nothing) == "log", objects(pair))
    @test any(d -> get(d, "x", nothing) == "independent" &&
                   get(d, "y", nothing) == "independent", objects(pair))
    @test any(d -> haskey(d, "values") && length(d["values"]) == 10, objects(pair))
    larger_pair = to_vegalite(brm_pairplot(pair_rows; markersize=12, opacity=0.2);
                               interactive=false)
    @test any(d -> get(d, "size", nothing) == 72, objects(larger_pair))
    @test any(d -> get(d, "opacity", nothing) == 0.2, objects(larger_pair))
    @test only(datatables(larger_pair))["values"] ==
          only(datatables(pair))["values"]
    gp = (; coordinates=reshape(collect(1.0:10), 5, 2), marginal_sd=ones(5),
             length_scales=fill(0.5, 5, 1))
    gp_pair = to_vegalite(brm_pairplot(gp; bases=[2], markersize=12, opacity=0.2);
                          interactive=false)
    @test any(d -> get(d, "size", nothing) == 72, objects(gp_pair))
    @test all(r -> r["basis_label"] == "Basis 02",
        only(datatables(gp_pair))["values"])

    centering = [(; basis=b, predictor=p, centeredness=0.1b,
                    configuration=c) for b in 1:3 for p in ("Mean", "Log-SD")
                   for c in ("Online", "Post-hoc")]
    selected = to_vegalite(brm_centerednessplot(centering; compare=true); interactive=false)
    @test any(d -> get(d, "field", nothing) == "configuration", objects(selected))
    school_selection = to_vegalite(brm_centerednessplot(centering;
        compare=true, xlabel="School"); interactive=false)
    @test any(d -> get(d, "title", nothing) == "School", objects(school_selection))
    selected_values = only(datatables(selected))["values"]
    # The line and point layers may each carry a copy of the input table.
    @test Set((r["basis"], r["predictor"], r["centeredness"], r["configuration"])
              for r in selected_values) == Set(Tuple(r) for r in centering)

    losses = [(; centeredness=0.1i, loss=Float64(i), predictor="Mean",
                 basis_label="Basis 01", segment="one") for i in 0:10]
    loss_spec = to_vegalite(brm_centering_lossplot(losses); interactive=false)
    @test any(d -> haskey(d, "values") && length(d["values"]) == 11, objects(loss_spec))
    @test any(d -> get(d, "field", nothing) == "loss", objects(loss_spec))
    bounded_loss = to_vegalite(brm_centering_lossplot(losses; ylimits=(-1, 0));
                               interactive=false)
    @test any(d -> get(d, "domain", nothing) == [-1, 0], objects(bounded_loss))
    @test only(datatables(bounded_loss))["values"] ==
          only(datatables(loss_spec))["values"]

    loss_rows = Base.get_extension(BayesianRegressionModels,
        :BayesianRegressionModelsAlgebraOfVegaExt).loss_plot_rows
    inputs = [(; configuration=c, predictor="Mean", basis_label="Basis 01",
                 segment=string(i), centeredness=0.5(i-1), loss=v)
              for (c, vs) in (("A", [-0.8, -0.5, -0.2]), ("B", [2.0, 3.0, 4.0]))
              for (i, v) in enumerate(vs)]
    saved = copy(inputs)
    normalized = loss_rows(inputs, :minmax)
    @test inputs == saved
    @test getproperty.(normalized, :raw_loss) == getproperty.(inputs, :loss)
    @test getproperty.(normalized, :loss) ≈ [0.0, 0.5, 1.0, 0.0, 0.5, 1.0]
    @test argmin(getproperty.(normalized[1:3], :loss)) == argmin(getproperty.(inputs[1:3], :loss))
    @test loss_rows(inputs, :none) === inputs
    @test_throws ArgumentError loss_rows(inputs, :unknown)
    special = [merge(first(inputs), (; loss=v)) for v in (2.0, 2.0, missing, Inf)]
    result = loss_rows(special, :minmax)
    @test getproperty.(result[1:2], :loss) == [0.0, 0.0]
    @test ismissing(result[3].loss)
    @test result[4].loss == Inf
end

@testset "conditional predictions / comparisons / slopes" begin
    draws = [Float64(i) + j / 10 + sin(i * j) / 5
             for i in 1:20, j in 1:4]
    cond = (; grid=(; x=[0.0, 1.0, 2.0, 3.0], g=[1, 1, 2, 2]), draws,
              target=:mean, logical=:mu, response=:y, scale=:response,
              focal=:x)
    pred = to_vegalite(brm_predictionsplot(cond); interactive=false)
    tables = datatables(pred)
    @test !isempty(tables)
    @test all(d -> !haskey(d, "params"), objects(pred))
    @test any(d -> length(d["values"]) == 4, tables)
    expected = brm_summarize_draws(draws; probs=[0.95, 0.8, 0.5])
    plotted = filter(r -> haskey(r, "q50"), only(tables)["values"])
    @test length(plotted) == length(expected)
    for (row, summary) in zip(sort(plotted; by=r -> r["element"]), expected)
        @test all(row[string(key)] == getproperty(summary, key)
                  for key in keys(summary))
    end
    @test any(d -> get(d, "field", nothing) == "q50", objects(pred))
    @test intervals_named(pred) == ("Response (95/80/50% HDI)", "median (95% interval)")
    equal_tailed = brm_predictionsplot(cond; probs=[0.975, 0.5], how=:eti)
    @test intervals_named(to_vegalite(equal_tailed; interactive=false))[1] ==
        "Response (97.5/50% ETI)"
    @test_throws ErrorException brm_predictionsplot((; grid=cond.grid))
    @test_throws ErrorException brm_predictionsplot(cond; by=:nope)
    nofocal = merge(cond, (; focal=nothing))
    @test_throws ErrorException brm_predictionsplot(nofocal)
    @test to_vegalite(brm_predictionsplot(nofocal; by=:x);
                      interactive=false) isa AbstractDict

    slope = merge(cond, (; wrt=:x))
    slope_spec = to_vegalite(brm_slopesplot(slope); interactive=false)
    @test intervals_named(slope_spec) ==
        ("Slope wrt x (95/80/50% HDI)", "median (95% interval)")
    @test_throws ErrorException brm_slopesplot(cond)

    contrast = (; draws=[Float64(i + j) for i in 1:20, j in 1:6],
                  labels=["b vs a", "c vs a"], pairs=[("b", "a"), ("c", "a")],
                  by=:g, how=:diff, subgrid=(; x=[0.0, 1.0, 2.0]), n_sub=3,
                  target=:mean, logical=:mu, scale=:response)
    comp = to_vegalite(brm_comparisonsplot(contrast; x_by=:x); interactive=false)
    @test all(d -> !haskey(d, "params"), objects(comp))
    @test any(d -> get(d, "field", nothing) == "pair", objects(comp))
    @test intervals_named(comp) == ("Difference (95% HDI)", "median (95% interval)")
    comp_tables = datatables(comp)
    # AoV merges the ribbon and null-reference layers into one table with
    # `__src` provenance: 6 ribbon rows plus 6 reference rows here.
    rows = only(comp_tables)["values"]
    @test length(rows) == 12
    nulls = filter(r -> haskey(r, "y"), rows)
    @test length(nulls) == 6
    @test all(r -> r["y"] == 0.0, nulls)
    @test sort!(unique!([r["pair"] for r in nulls])) ==
        ["b vs a", "c vs a"]
    @test count(r -> haskey(r, "q50"), rows) == 6
    ratio = merge(contrast, (; how=:ratio))
    ratio_spec = to_vegalite(brm_comparisonsplot(ratio; x_by=:x);
                             interactive=false)
    ratio_rows = only(datatables(ratio_spec))["values"]
    @test all(r -> r["y"] == 1.0, filter(r -> haskey(r, "y"), ratio_rows))
    # A second column that varies at one x gives one coloured curve per level,
    # in grid order; without it one ribbon ran through all three rows of an x.
    colors(spec) = [e["color"] for e in objects(spec) if get(e, "color", nothing) isa AbstractDict &&
                    get(e["color"], "field", nothing) == "series"]
    curves(spec) = Dict(s => sort!([r["x"] for r in only(datatables(spec))["values"]
                                    if get(r, "series", nothing) == s])
                        for s in unique(r["series"] for r in only(datatables(spec))["values"]
                                        if haskey(r, "series")))
    xs, levels = [0.0, 1.0, 2.0], ["c", "a", "b"]
    crossed = (; x=repeat(xs, 3), g=repeat(levels; inner=3), w=fill(0.5, 9))
    several = merge(cond, (; grid=crossed, draws=[Float64(i + j) for i in 1:20, j in 1:9]))
    for spec in (to_vegalite(brm_predictionsplot(several); interactive=false),
                 to_vegalite(brm_slopesplot(merge(several, (; wrt=:x))); interactive=false))
        @test curves(spec) == Dict(l => xs for l in levels)
        @test !isempty(colors(spec))
        @test all(c -> get(c, "title", "g") == "g", colors(spec))
    end
    @test isempty(colors(pred)) && isempty(curves(pred))
    # Two further columns that vary name each curve by both values.
    both = merge(several, (; grid=merge(crossed, (; w=[0.25, 1/3, 0.5, 0.25, 1/3, 0.5, 0.25, 1/3, 0.5]))))
    @test curves(to_vegalite(brm_predictionsplot(both); interactive=false)) ==
        Dict(l => xs for l in levels)
    paired = merge(several, (; grid=merge(crossed, (; w=repeat([1/3, 2/3, 1.0]; inner=3)))))
    @test Set(keys(curves(to_vegalite(brm_predictionsplot(paired); interactive=false)))) ==
        Set(["g = c, w = 0.333", "g = a, w = 0.667", "g = b, w = 1.0"])
    split = merge(contrast, (; draws=[Float64(i + j) for i in 1:20, j in 1:12],
        subgrid=(; x=repeat(xs, 2), h=repeat([10, 2]; inner=3)), n_sub=6))
    split_spec = to_vegalite(brm_comparisonsplot(split; x_by=:x); interactive=false)
    @test curves(split_spec) == Dict("10" => repeat(xs; inner=2), "2" => repeat(xs; inner=2))
    @test count(r -> haskey(r, "y"), only(datatables(split_spec))["values"]) == 6
    @test_throws ErrorException brm_comparisonsplot(contrast; x_by=:nope)
    @test_throws ErrorException brm_comparisonsplot((; draws=contrast.draws);
                                                   x_by=:x)
end

# test/readable_model_text.jl — what a reader sees of a printed model and of its
# description (snag `brm-description-6a825b1d`): record members under their keys,
# no source places, rounded numbers, notation entries that say something and
# headings at the caller's level. The text a fitted state stores stays as BRM
# 0.3.158 wrote it.
#
# Run: julia --startup-file=no --project=test test/readable_model_text.jl

include(joinpath(@__DIR__, "fitting_packages.jl"))
using Test, BayesianRegressionModels, Distributions, StanBlocks
const RMT_BRM = BayesianRegressionModels
include(joinpath(@__DIR__, "testset_filter.jl"))

module ReadableModels
using BayesianRegressionModels, Distributions
@brm function listed_block(entry, exposure)
    base ~ Normal(0.0, entry.width)
    if entry.sloped
        slope ~ Normal(0.0, entry.width)
    else
        slope = entry.unused
    end
    scale ~ Exponential(1.0)
    @plate for s in eachindex(entry.y)
        loc[s] = base .+ slope .* exposure[s]
    end
    @plate for s in eachindex(entry.y)
        entry.y[s] ~ Normal(loc[s], scale)
    end
    return (; base, slope)
end
entry(id; sloped, width=1.0) = (; id, width, sloped, unused=0.0, y=[1.0, 2.0, 1.5])
const listing = @brm begin
    for entry in entries
        endpoints[entry.id] ~ listed_block(entry, exposure)
    end
    y .~ Normal.(exposure, 1.0)
end
bind(entries...) = listing((; exposure=[0.1, 0.2, 0.3], y=[1.0, 2.0, 1.5], entries=collect(entries)))

@brm function sensor(entry)
    base ~ 1 + (1 | parentblock(:p) | entry.subject)
    if entry.wide
        sd(base, parentblock(:p)) ~ Exponential(entry.width)
    end
    @plate for i in eachindex(entry.y)
        entry.y[i] ~ Normal(base[i], 1)
    end
    return (; base)
end
const sensors = @brm begin
    mu ~ 0 + (1 | p | subject)
    y .~ Normal.(mu, 1)
    for entry in records
        sensors[entry.id] ~ sensor(entry)
    end
end
reading(id; wide) = (; id, wide, subject=[1, 2, 1], width=0.4, y=[0.1, 0.2, 0.3])

@brm function documented(x)
    """
    A reused mean.

    # Notes

    ```julia
    # a comment in code
    ```
    """
    level ~ Normal(0, 1)
    return level .+ x
end
const explained = @brm begin
    "The expected response."
    mu ~ documented(x)
    y .~ Normal.(mu, 1.0)
end
end
const RM = ReadableModels

# The first model below (`pd2` and `alt`) as a declaration of BRM 0.3.158 holds it.
const STORED_DECLARATION = """
@plate for brm_entry in eachindex(endpoints_axis_0)
    endpoints_member_0 ~ function listed_block(exposure, entry_width, entry_unused, entry_y)
    base ~ Normal(0.0, entry_width)
    slope = entry_unused
    scale ~ Exponential(1.0)
    #= line 0 =# @plate for s = eachindex(entry_y)
            #= line 0 =#
            loc[s] = base .+ slope .* exposure[s]
            #= line 0 =#
        end
    #= line 0 =# @plate for s = eachindex(entry_y)
            #= line 0 =#
            entry_y[s] ~ Normal(loc[s], scale)
            #= line 0 =#
        end
    return (; base, slope)
end(exposure, endpoints_0_entry_width[brm_entry], endpoints_0_entry_unused[brm_entry], endpoints_0_entry_y[brm_entry])
    endpoints_result_0_base[brm_entry] = endpoints_member_0.base
    endpoints_result_0_slope[brm_entry] = endpoints_member_0.slope
end
@plate for brm_entry_ in eachindex(endpoints_axis_1)
    endpoints_member_1 ~ function listed_block(exposure, entry_width, entry_y)
    base ~ Normal(0.0, entry_width)
    slope ~ Normal(0.0, entry_width)
    scale ~ Exponential(1.0)
    #= line 0 =# @plate for s = eachindex(entry_y)
            #= line 0 =#
            loc[s] = base .+ slope .* exposure[s]
            #= line 0 =#
        end
    #= line 0 =# @plate for s = eachindex(entry_y)
            #= line 0 =#
            entry_y[s] ~ Normal(loc[s], scale)
            #= line 0 =#
        end
    return (; base, slope)
end(exposure, endpoints_1_entry_width[brm_entry_], endpoints_1_entry_y[brm_entry_])
    endpoints_result_1_base[brm_entry_] = endpoints_member_1.base
    endpoints_result_1_slope[brm_entry_] = endpoints_member_1.slope
end
endpoints_base = _brm_concat_members(endpoints_result_0_base, endpoints_result_1_base)[endpoints_row_order]
endpoints_slope = _brm_concat_members(endpoints_result_0_slope, endpoints_result_1_slope)[endpoints_row_order]
y .~ Normal.(exposure, 1.0)"""

@stestset "a printed model names record members, not codes or places" begin
    pd2, alt = RM.entry(:pd2; sloped=true, width=1493.3712725528133), RM.entry(:alt; sloped=false)
    model = RM.bind(pd2, alt)
    text = string(structure_of(model))
    @test !occursin("#=", text)
    @test !occursin(@__FILE__, text)
    @test !occursin(r"endpoints_(axis_|member_|result_)?[01]", text)
    @test occursin("endpoints_result_pd2_base[brm_entry_] = endpoints_member_pd2.base", text)
    @test occursin("end(exposure, endpoints_pd2_entry_width[brm_entry_], endpoints_pd2_entry_y[brm_entry_])", text)
    # The component's statements and its nested plates are indented one level each.
    @test occursin("""
    @plate for brm_entry in eachindex(endpoints_axis_alt)
        endpoints_member_alt ~ function listed_block(exposure, entry_width, entry_unused, entry_y)
            base ~ Normal(0.0, entry_width)
            slope = entry_unused
            scale ~ Exponential(1.0)
            @plate for s in eachindex(entry_y)
                loc[s] = base .+ slope .* exposure[s]
            end
            @plate for s in eachindex(entry_y)
                entry_y[s] ~ Normal(loc[s], scale)
            end
            return (; base, slope)
        end(exposure, endpoints_alt_entry_width[brm_entry], """, text)
    @test string(model) == text
    # A component and an unbound model print the same way.
    @test occursin("\n    @plate for s in eachindex(entry.y)\n        loc[s] = ", string(RM.listed_block))
    @test !occursin("#=", string(RM.listed_block))
    @test !occursin("#=", string(RM.listing))

    # Several members of one group, and more than fit a name.
    shared = string(RM.bind(pd2, alt, RM.entry(:ast; sloped=false)))
    @test occursin("endpoints_result_alt_ast_base", shared)
    many = string(RM.bind(pd2, (RM.entry(Symbol(:marker_, k); sloped=false) for k in 'a':'e')...))
    @test occursin("endpoints_result_marker_a_and_4_more_base", many)
    # A numeric or unusual key stays distinct from a code and from another key.
    keyed = string(RM.bind(RM.entry(1; sloped=true), RM.entry(2; sloped=false)))
    @test occursin("endpoints_result_member1_base[brm_entry_] = endpoints_member_member1.base", keyed)
    clash = brm_collections(RM.bind(RM.entry("a b"; sloped=true), RM.entry(:a_b; sloped=false)))
    @test allunique(shown for group in clash for (name, shown) in group.names if startswith(string(name), "endpoints"))
end

@stestset "a cell prints with the row groups it reads" begin
    data = (; subject=["b", "a", "c"], obs_subject=["a", "c", "b", "a", "b", "c"],
        time=[0.5, 0.25, 1.5, 1.0, 3.0, 2.0], y=[0.81, 0.76, 0.52, 0.49, 0.21, 0.33])
    unordered = @brm data begin
        sigma ~ Exponential(1)
        level ~ 1 + (1 | subject)
        rows = groups(obs_subject => subject)
        @plate for i in eachindex(level)
            y[rows[i]] ~ normal(level[i] .* time[rows[i]], sigma)
        end
    end
    ordered = @brm data begin
        sigma ~ Exponential(1)
        level ~ 1 + (1 | subject)
        rows = groups(obs_subject => subject; order = time)
        @plate for i in eachindex(level)
            y[rows[i]] ~ normal(level[i] .* time[rows[i]], sigma)
        end
    end
    cell = """
        @plate for i in eachindex(level)
            y[rows[i]] ~ normal(level[i] .* time[rows[i]], sigma)
        end"""
    for (model, binding) in ((unordered, "rows = groups(obs_subject => subject)"),
            (ordered, "rows = groups(obs_subject => subject; order = time)"))
        @test endswith(string(model), string("\n", binding, "\n", cell))
        @test string(structure_of(model)) == string(model) == RMT_BRM._brm_declaration_text(model)
        # The descriptor prints the cell too.
        page = brm_description_markdown(brm_description(SBBRMI(model; mod=@__MODULE__)))
        @test occursin(string("`", binding, "`"), page)
    end
end

@stestset "a collection's groups can be read" begin
    model = RM.bind(RM.entry(:pd2; sloped=true), RM.entry(:alt; sloped=false), RM.entry(:ast; sloped=false))
    groups = brm_collections(model)
    @test [g.members for g in groups] == [(:alt, :ast), (:pd2,)]
    @test all(g -> g.collection === :endpoints, groups)
    @test Dict(last(groups).names)[:endpoints_result_1_base] === :endpoints_result_pd2_base
    # Every generated name is a name of the model, and every shown one is printed.
    declaration, text = RMT_BRM._brm_declaration_text(model), string(model)
    for group in groups, (name, shown) in group.names
        @test occursin(Regex("\\b$name\\b"), declaration)
        @test occursin(Regex("\\b$shown\\b"), text)
    end
    @test brm_collections(SBBRMI(model; mod=RM)) == groups
    @test brm_collections(@brm((; y=[0.1, 0.2]), begin
        mu ~ Normal(0, 1)
        y .~ Normal.(mu, 1)
    end)) == ()
end

@stestset "a prior fragment names the members its columns no longer show" begin
    model = RM.sensors((; subject=[1, 2], y=[0.1, 0.2],
        records=[RM.reading(:north; wide=true), RM.reading(:south; wide=false)]))
    priors = string(priors_of(model))
    @test priors == "sd(sensors_north_base_effect, p, sensors_north_base_margin_dummy_1) ~ " *
        "Exponential(sensors_north_base_width_1)"
    @test !occursin(r"sensors_[01]", priors)
    @test !occursin(r"sensors_(axis_|member_|result_)?[01]", string(structure_of(model)))
    # A merge lists the priors last; its statements are the model's.
    statements(x) = sort(split(string(x), '\n'))
    @test statements(merge(structure_of(model), priors_of(model))) == statements(model)
end

@stestset "a declaration keeps the text a fitted state stores" begin
    model = RM.bind(RM.entry(:pd2; sloped=true, width=1493.3712725528133), RM.entry(:alt; sloped=false))
    @test RMT_BRM._brm_declaration_text(model) == chomp(STORED_DECLARATION)
end

@stestset "a description rounds its numbers and says so" begin
    number(x; digits=4) = RMT_BRM._brmd_number(digits, x)
    @test number.([1493.3712725528133, 0.123456789, 12.34567, 123456.789, 99.99612, 9999.7]) ==
        ["1493", "0.1235", "12.35", "123457", "100.0", "10000"]
    # What rounding leaves alone prints as before.
    @test number.([0.0, 1.0, -2.5, 1.0e-7, 1.0e20, Inf]) == ["0.0", "1.0", "-2.5", "1.0e-7", "1.0e20", "Inf"]
    @test number(3) == "3"
    # A fitted value in a sentence rounds each of its numbers the same way.
    value(x) = RMT_BRM._brmd_value_text(description_texts(), x)
    @test value((size=(2, 2), values=(1.0, 0.123456, 1493.37))) == "(size = (2, 2), values = (1.0, 0.1235, 1493))"
    @test value([0.123456, 2.0]) == "[0.1235, 2.0]"
    @test value((:a, 0.123456)) == "(:a, 0.1235)"
    @test value(1:3) == "1:3" && value((0.5, 1.5)) == "(0.5, 1.5)"
    @test number(-0.000123456) == "-0.0001235"
    @test number(0.123456789; digits=nothing) == "0.123456789"

    model = @brm (; y=[0.1, 0.2]) begin
        mu ~ Normal(1493.3712725528133, 0.123456789)
        y .~ Normal.(mu, 1.0)
    end
    descriptor = brm_descriptor(SBBRMI(model))
    rounded = brm_description(descriptor)
    page = brm_description_markdown(rounded)
    @test occursin("\\mathcal N\\left(1493,{0.1235}^{2}\\right)", page)
    @test count("Numbers are rounded to 4 significant digits", page) == 1
    @test !occursin("1493.37", page)
    # The described prior keeps its numbers.
    @test only(rounded.priors).distribution.arguments == (1493.3712725528133, 0.123456789)
    full = brm_description_markdown(brm_description(descriptor; digits=nothing))
    @test occursin("1493.3712725528133", full) && occursin("0.123456789", full)
    @test !occursin("rounded", full)
    @test_throws "positive number of significant digits" brm_description(descriptor; digits=0)
    german = brm_description_markdown(brm_description(descriptor; texts=description_texts(:de)))
    @test count("Zahlen sind auf 4 signifikante Stellen gerundet", german) == 1
    # A page whose numbers are short has nothing to say about rounding.
    short = @brm (; y=[0.1, 0.2]) begin
        mu ~ Normal(0, 2.5)
        y .~ Normal.(mu, 1.0)
    end
    @test !occursin("rounded", brm_description_markdown(brm_description(SBBRMI(short))))
end

@stestset "a notation entry says something, and an expression names its quantity" begin
    data = (; y=[0.1, 0.2, 0.3], dose=[1.0, 2.0, 3.0], weight=[60.0, 70.0, 80.0], time_since_dose=[1.0, 2.0, 4.0])
    model = @brm data begin
        clearance ~ Normal(0, 1)
        volume ~ Normal(0, 1)
        absorption ~ Normal(0, 1)
        concentration = dose ./ (exp(volume) .* (weight ./ 70.0)) .* exp(absorption) ./ (exp(absorption) .-
            exp(clearance) .* (weight ./ 70.0) .^ 0.75 ./ exp(volume)) .* (exp.(-(exp(clearance) .* (weight ./ 70.0) .^ 0.75 ./
            exp(volume)) .* time_since_dose) .- exp.(-exp(absorption) .* time_since_dose))
        y .~ Normal.(concentration, 1.0)
    end
    description = brm_description(SBBRMI(model); labels=Dict(:dose => (; unit="mg"), :y => "Observed concentration"))
    page = brm_description_markdown(description)
    notation = last(split(page, "\nNotation:\n"))
    entries = split(notation, r"\n(?=\*\*N\d+\.\*\*)"; keepempty=false)
    entries = filter(startswith("**N"), strip.(entries))
    @test !isempty(entries)
    @test all(e -> occursin(r"Symbol: |Meaning: |Supplied unit: |Axis: ", e), entries)
    @test !occursin("`declared`", page)
    @test !occursin("`weight`.", notation)
    @test any(n -> n.name === :weight, description.notation)
    @test occursin("Quantity: `dose`.", notation) && occursin("Supplied unit: mg", notation)
    @test occursin("Meaning: Observed concentration", notation)
    @test occursin("Quantity: a part of `concentration`.", notation)
    @test !occursin("description_expression", page)
end

@stestset "headings start at the caller's level" begin
    model = RM.explained((; y=[0.1, 0.2], x=[1.0, 2.0]))
    description = brm_description(SBBRMI(model; mod=RM))
    headings(page) = [m.match for m in eachmatch(r"^#+ .*$"m, page)]
    usual = headings(brm_description_markdown(description))
    @test first(usual) == "## Authored declaration documentation"
    @test "### `mu`" in usual && "# Notes" in usual
    @test usual == headings(brm_description_markdown(description; heading_level=2))
    deeper = headings(brm_description_markdown(description; heading_level=4))
    @test first(deeper) == "#### Authored declaration documentation"
    @test "##### `mu`" in deeper && "### Notes" in deeper && "# a comment in code" in deeper
    @test startswith(brm_documentation_markdown(model), "### `")
    @test startswith(brm_documentation_markdown(model; heading_level=2), "## `")
end

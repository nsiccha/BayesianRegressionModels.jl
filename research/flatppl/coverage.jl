include("corpus.jl")
include("RKPPLFlatPPL.jl")
using .RKPPLFlatPPL
using Test

# Keep the denominator fixed. If a previously unsupported operation starts
# working, include that case in the numerical comparison before changing this list.
const BINDING_LIMITS = Dict(
    :categorical_zerocorr => "random effect `factor(...)` slopes",
    :simple_and_horseshoe_priors => "prior `Horseshoe`",
)
const EXPORT_LIMITS = Dict(
    :r2d2 => "unsupported transform logistic",
    :hsgp => "brm_hsgp_basis_fit",
    :weighted_observation => "unsupported distribution weighted.",
    :interval_observation => "unsupported distribution interval_censored.",
    :joint_response => "eachrow(hcat(y, y2))",
    :ordinal => "unsupported layout vector",
    :ragged_kernel => "indexed observations",
)

function check_case(item, out, cli)
    dest = joinpath(out, string(item.name))
    expected = get(BINDING_LIMITS, item.name, nothing)
    stage = "binding"
    try
        rk = bind_case(item)
        plan = rk_bound_plan(rk)
        stage = "export"
        expected = get(EXPORT_LIMITS, item.name, nothing)
        write_flatppl(rk.model, plan, dest; cli)
    catch e
        expected === nothing && rethrow()
        msg = sprint(showerror,e)
        occursin(expected, msg) || rethrow()
        @test !ispath(dest)
        println(item.name, "\t", stage, "\t", expected)
        return stage
    end
    @test !haskey(BINDING_LIMITS,item.name) && !haskey(EXPORT_LIMITS,item.name)
    @test isfile(joinpath(dest, "main.flatppl"))
    println(item.name, "\temitted")
    "emitted"
end

out, cli = ARGS
mkdir(out)
@testset "Independent BRM fixtures" begin
    results = [check_case(item, out, cli) for item in Corpus.fixtures()]
    @test length(results) == 14
    @test count(==("binding"), results) == length(BINDING_LIMITS)
    @test count(==("export"), results) == length(EXPORT_LIMITS)
    @test count(==("emitted"), results) == 5
end

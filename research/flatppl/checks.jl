include("examples.jl")
include("RKPPLFlatPPL.jl")
using .RKPPLFlatPPL
using Test

@testset "RKPPL binding and publication" begin
    b, plan = bare_model()
    a = flatppl_source(b,plan)
    @test a.code == flatppl_source(b,plan).code
    @test length(a.meta.coordinates) == b.layout.total == 2
    @test Set(values(a.meta.coordinates)) == Set(["a", "b"])
    @test occursin("lawof(record(", a.code) && occursin("restrict(joint", a.code)
    @test length(a.meta.observations) == 1
    @test a.data[only(a.meta.observations)] == plan.columns[:y]

    # The kernel from the wrong model must never supply the coordinate order.
    other = RKBRMI(last(first(fixtures())))
    @test_throws ReactiveKernelsPPL.ContractValidationError flatppl_source(other.model,plan)

    mktempdir() do root
        dest = joinpath(root, "export")
        # A failed compiler check leaves no bundle, even if the data were written.
        @test_throws ProcessFailedException write_flatppl(b,plan,dest; cli="false")
        @test isempty(readdir(root))
        write_flatppl(b,plan,dest; cli=only(ARGS))
        @test read(joinpath(dest,"main.flatppl"),String) == a.code
        @test_throws ArgumentError write_flatppl(b,plan,dest)
        @test read(joinpath(dest,"main.flatppl"),String) == a.code
    end
    # The input snapshot must contain exactly representable finite data.
    p = RKPPLFlatPPL.Program(plan, b.layout)
    @test_throws ArgumentError RKPPLFlatPPL.input!(p, :absent)
    @test_throws ArgumentError RKPPLFlatPPL.value(p, Inf)
    @test_throws ArgumentError RKPPLFlatPPL.value(p, :(x[9]))
    @test_throws ArgumentError RKPPLFlatPPL.value(p, :(unknown(x)))
    @test_throws ArgumentError RKPPLFlatPPL.law(p, :(restricted(Normal(0.5, 1), 0, Inf)), ())
end

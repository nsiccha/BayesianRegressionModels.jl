include("examples.jl")
include("RKPPLFlatPPL.jl")
using .RKPPLFlatPPL

out, cli = ARGS[1:2]
cases(ARGS[3:end]) do name, built, plan
    dest = write_flatppl(built, plan, joinpath(out,name); cli)
    println(name,"  ",built.layout.total," coordinates  ",dest)
end

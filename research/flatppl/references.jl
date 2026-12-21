# Reference computations never read a FlatPPL file.
include("examples.jl")
using DifferentiationInterface: AutoEnzyme
import Enzyme, MutatingFunctions, JSON, LinearAlgebra
LinearAlgebra.BLAS.set_num_threads(1)

function reference(built, plan)
    names = String.(collect(ReactiveKernelsPPL.coordinate_names(built.layout)))
    pts = [zeros(length(names)), [0.23*sin(1.07*j) for j in eachindex(names)],
           [0.41*cos(0.53*j) for j in eachindex(names)]]
    q = prepare_sampler(built, plan, first(pts);
                        backend=AutoEnzyme(;mode=Enzyme.Reverse), warm=true)
    g = similar(first(pts))
    results = map(pts) do u
        lp, grad = ReactiveKernelsPPL.sampler_value_and_gradient!(q,g,u)
        @assert isfinite(lp) && all(isfinite,grad) && lp ≈ q(u)
        (; u, lp, gradient=copy(grad))
    end
    (; names, results)
end

function save_reference(name, built, plan)
    println("Reference ", name)
    flush(stdout)
    ref = reference(built, plan)
    open(joinpath(out,"$name.json"),"w") do io
        JSON.print(io,ref)
    end
    println("Verified ",name," dim ",length(ref.names)," log densities ",[p.lp for p in ref.results])
    flush(stdout)
end

out = mkpath(first(ARGS))
if get(ARGS,2,"") == "--corpus"
    include("corpus.jl")
    for item in Corpus.fixtures()
        string(item.name) in ARGS[3:end] || continue
        rk = bind_case(item)
        save_reference(item.name,rk.model,rk_bound_plan(rk))
    end
else
    cases(save_reference,ARGS[2:end])
end

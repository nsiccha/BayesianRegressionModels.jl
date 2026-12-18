# test/rk_cpp_cells.jl — C++ entries of RKBRMI models whose `@plate` cells
# hold a joint latent: one simplex per cell, `theta ~ Dirichlet(K, a)` or
# `theta ~ Dirichlet(alpha)` (src/cell_total_coordinates.jl).
#
# RKBRMI declares the latent as `theta[i] ~ _BRMCellDirichlet(K, 1.0, args…)`,
# whose geometry (BRM's ReactiveKernels extension) gives its map and
# log-Jacobian as `@kernel` graphs over BRM's `@_brm_source` maps. RKPPL 0.2.78
# composes such endpoints into the program, so `cpp_entry(rk.model, plan;
# want = :data)` and `want = :sampler` translate the model. Closures as
# endpoints refused it (`ContractValidationError` naming the latent).
#
# Checked, for each model and data set: one C++ source serves every data set;
# the cut the entries translate is the sampler; compiled with a C++17
# compiler, the data entry computes the tables native binding computes and the
# sampler, called on them, gives the native log density. Without a compiler the
# compiled checks skip; without Boost.Math headers (`RK_CPP_BOOST_INCLUDE`,
# which a cell Dirichlet's `loggamma` needs) the sampler's do.
#
# Run: julia --startup-file=no --project=test test/rk_cpp_cells.jl

using Test, Libdl, BayesianRegressionModels, Distributions
using ReactiveKernels, ReactiveKernelsPPL
include(joinpath(@__DIR__, "testset_filter.jl"))

symmetric_cell(data) = @brm data begin
    @plate for i in eachindex(y)
        theta ~ Dirichlet(n, a)
        y[i] ~ Normal(theta[1], 0.2)
    end
end
asymmetric_cell(data) = @brm data begin
    @plate for i in eachindex(y)
        theta ~ Dirichlet(alpha)
        y[i] ~ Normal(theta[1], 0.2)
    end
end

# Data sets of each model: other numbers of cells and other simplex lengths,
# a simplex of length 1 (no coordinates).
ys(m) = collect(range(0.1, 0.6; length = m))
const CASES = (
    (:symmetric, symmetric_cell, [(; y = ys(2), n = 3, a = 1.5), (; y = ys(5), n = 4, a = 0.7),
                                  (; y = ys(3), n = 1, a = 2.0)]),
    (:asymmetric, asymmetric_cell, [(; y = ys(2), alpha = [0.8, 1.5, 2.0]),
                                    (; y = ys(4), alpha = [2.0, 1.0])]),
)
point(total) = [0.4 * sin(1.3k) for k in 1:total]

# Every field of these entries' records is 8-byte words (as in RKPPL's
# test/test_cpp_cell_latents.jl): a number is one, an input array its data
# pointer and length (a vector of vectors points to its entries' records), an
# output array its pointer, capacity and length.
words!(w, keep, x::AbstractFloat) = push!(w, reinterpret(UInt64, Float64(x)))
words!(w, keep, x::Integer) = push!(w, reinterpret(UInt64, Int64(x)))
function words!(w, keep, x::AbstractVector{<:AbstractVector})
    inner = UInt64[]
    foreach(v -> words!(inner, keep, v), x)
    push!(keep, inner)
    push!(w, UInt64(UInt(pointer(inner))), UInt64(length(x)))
end
function words!(w, keep, x::Vector{<:Union{Number,Tuple}})
    push!(keep, x)
    push!(w, UInt64(UInt(pointer(x))), UInt64(length(x)))
end
function record(values)
    w, keep = UInt64[], Any[]
    foreach(v -> words!(w, keep, v), values)
    w, keep
end
const CAPACITY = 64
# Output buffers shaped like the values native binding prepares.
buffer(x::Number) = nothing
buffer(x::AbstractVector) = similar(collect(x), CAPACITY)
function outputs(prepared)
    w, buffers = UInt64[], map(buffer, prepared)
    for b in buffers
        b === nothing ? push!(w, 0) :
            push!(w, UInt64(UInt(pointer(b))), UInt64(CAPACITY), reinterpret(UInt64, Int64(-1)))
    end
    w, buffers
end
function readback(w, buffers, prepared)
    k, out = 1, Any[]
    for (b, x) in zip(buffers, prepared)
        if b === nothing
            push!(out, x isa AbstractFloat ? reinterpret(Float64, w[k]) : reinterpret(Int64, w[k]))
            k += 1
        else
            push!(out, b[1:reinterpret(Int64, w[k + 2])])
            k += 3
        end
    end
    out
end

const COMPILER = Sys.which("c++")
const BOOST = get(ENV, "RK_CPP_BOOST_INCLUDE", "")
boost_flags() = isempty(BOOST) ? String[] : ["-isystem", BOOST]
function has_boost(dir)
    COMPILER === nothing && return false
    probe = joinpath(dir, "boost.cpp")
    write(probe, "#include <boost/math/special_functions/gamma.hpp>\n")
    success(pipeline(`$COMPILER -std=c++17 -fsyntax-only $(boost_flags()) $probe`; stderr = devnull))
end
function compile(dir, label, source; flags = String[])
    file, library = joinpath(dir, "$label.cpp"), joinpath(dir, "$label." * Libdl.dlext)
    write(file, source)
    run(`$COMPILER -std=c++17 -O1 -fPIC -shared -fno-exceptions $flags $file -o $library`)
    Libdl.dlopen(library)
end
call(f, inputs, outs) = ccall(f, Cint, (Ptr{UInt64}, Ptr{UInt64}), inputs, outs)

@stestset "C++ entries of RKBRMI cell Dirichlet latents" begin
    for (label, model, datasets) in CASES
        rks = [RKBRMI(model(d)) for d in datasets]
        plans = map(rk_bound_plan, rks)
        names = (data = Symbol(label, :_data), sampler = Symbol(label, :_lp))
        entries = map(zip(rks, plans)) do (rk, plan)
            (data = cpp_entry(rk.model, plan; want = :data, name = names.data),
             sampler = cpp_entry(rk.model, plan; want = :sampler, name = names.sampler))
        end
        # One source serves every data set of the model.
        @test allequal(e.data.source for e in entries)
        @test allequal(e.sampler.source for e in entries)
        for (rk, plan) in zip(rks, plans)
            u = point(length(coordinate_names(rk.model.layout)))
            # The cut the entries translate is the sampler.
            @test Base.invokelatest(prepare(entry_kernel(rk.model, plan; want = :sampler)),
                u, entry_data(plan)) ≈
                Base.invokelatest(prepare_query(rk.model, plan, :sampler), u) rtol = 1e-13
        end
        COMPILER === nothing && (@test_skip "a C++17 compiler is needed to call the entries"; continue)
        mktempdir() do dir
            data_handle = compile(dir, "$(label)_data", first(entries).data.source)
            sampler = has_boost(dir) ? compile(dir, "$(label)_lp", first(entries).sampler.source;
                flags = boost_flags()) : nothing
            sampler === nothing && @test_skip "Boost.Math headers (RK_CPP_BOOST_INCLUDE) are needed to call a cell Dirichlet's sampler"
            try
                data_entry = Libdl.dlsym(data_handle, names.data)
                for (rk, plan) in zip(rks, plans)
                    raw = entry_data(plan; derived = false)
                    full = entry_data(plan)
                    prepared = Tuple(full[k] for k in keys(full) if !haskey(raw, k))
                    # The data entry computes the tables binding computes.
                    inputs, keep = record(values(raw))
                    outs, buffers = outputs(prepared)
                    @test GC.@preserve(keep, buffers, call(data_entry, inputs, outs)) == 0
                    computed = readback(outs, buffers, prepared)
                    @test all(computed .== collect(prepared))
                    sampler === nothing && continue
                    # The sampler on the tables the data entry computed.
                    f = Libdl.dlsym(sampler, names.sampler)
                    native = prepare_query(rk.model, plan, :sampler)
                    total = length(coordinate_names(rk.model.layout))
                    for u in (point(total), zeros(total))
                        inputs, keep = record((u, values(raw)..., computed...))
                        value = [reinterpret(UInt64, NaN)]
                        @test GC.@preserve(keep, call(f, inputs, value)) == 0
                        @test reinterpret(Float64, only(value)) ≈
                            Base.invokelatest(native, u) rtol = 1e-12
                    end
                end
            finally
                Libdl.dlclose(data_handle)
                sampler === nothing || Libdl.dlclose(sampler)
            end
        end
    end
end

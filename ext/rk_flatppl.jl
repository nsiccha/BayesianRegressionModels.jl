# FlatPPL programs of a footprint `gmrf` field (`ReactiveKernels.flatppl_source`,
# `ReactiveKernelsPPL.flatppl_model`). The native density is one in-place pass over
# the footprint (`_brm_vecchia_logdensity`), which has no translation. A program
# reads the same footprint as plain padded tables, and its density is the graph
# below, built from the scalar definitions the native code uses
# (`src/gmrf_vecchia_kernels.jl`). `test/gmrf_vecchia_flatppl.jl` compares the two.
using LinearAlgebra: LowerTriangular, diag

# The footprint's conditioning systems as tables of one width, padded as the SVI
# buckets are (`_brm_svi_field_pattern`). Distances and lags are listed once each.
function _gmrf_vecchia_tables(f)
    P, C, n = length(f.pattern_ptr) - 1, f.nchannels, length(f.position)
    m = max(f.max_items, 1)
    distance, gap = Float64[], Float64[]
    distances, gaps = Dict{Float64,Int}(), Dict{Float64,Int}()
    entry(table, slots, x) = get!(() -> (push!(table, x); length(table)), slots, x)
    system = (; space=ones(Int, P, m, m), gap=ones(Int, P, m, m), active=fill(false, P, m, m),
        diagonal=[i == j for _ in 1:P, i in 1:m, j in 1:m])
    cross = (; space=ones(Int, P, m), gap=ones(Int, P, m), active=fill(false, P, m))
    pattern = zeros(Int, n)
    for p in 1:P
        h = BRM._brm_svi_field_pattern(f, p; parents=m)
        space(i, j) = entry(distance, distances, BRM._svi_field_distance(h.east, h.north, i, j))
        lag(i, j) = entry(gap, gaps, BRM._svi_field_gap(h.lag, i, j))
        # The target is point 1 of a pattern, its parents the points after it.
        for j in 1:m
            cross.active[p, j] = h.active[j + 1]
            cross.space[p, j], cross.gap[p, j] = space(1, j + 1), lag(1, j + 1)
            for i in 1:m
                system.active[p, i, j] = h.active[i + 1] && h.active[j + 1]
                system.space[p, i, j], system.gap[p, i, j] = space(i + 1, j + 1), lag(i + 1, j + 1)
            end
        end
        for slot in f.pattern_ptr[p]:(f.pattern_ptr[p + 1] - 1)
            pattern[f.pattern_states[slot]] = p
        end
    end
    # A padded parent has weight zero. It reads the coordinate itself.
    parents = [Int[C * ((a <= length(items) ? f.neighbor[items[a]] : s) - 1) + c for a in 1:m]
        for (s, items) in ((s, f.neighbor_ptr[s]:(f.neighbor_ptr[s + 1] - 1)) for s in 1:n) for c in 1:C]
    (; distance, gap, system_space=vec(system.space), system_gap=vec(system.gap),
        system_active=vec(system.active), system_diagonal=vec(system.diagonal),
        cross_space=vec(cross.space), cross_gap=vec(cross.gap), cross_active=vec(cross.active),
        pattern=repeat(pattern; inner=C), parents,
        patterns=P, width=m, channels=C, states=n, ncoordinates=f.ncoordinates)
end

ReactiveKernels.@kernel function _gmrf_vecchia_table_graph(field, spatial_length,
        temporal_length, L, tables)
    P = tables.patterns
    m = tables.width
    kappa = BRM._svi_field_kappa(spatial_length)[1]
    space = plate(tables.distance) do distance
        return BRM._brm_vecchia_matern(kappa * distance)
    end
    correlation = plate(tables.gap) do gap
        return BRM._svi_field_time(gap, temporal_length)[1]
    end
    system = plate(tables.system_space, tables.system_gap, tables.system_active,
            tables.system_diagonal) do s, g, active, diagonal
        return BRM._svi_field_correlation(space[s], correlation[g], active, diagonal)
    end
    cross = plate(tables.cross_space, tables.cross_gap, tables.cross_active) do s, g, active
        return BRM._svi_field_correlation(space[s], correlation[g], active, false)
    end
    systems = reshape(system, P, m * m)
    crosses = reshape(cross, P, m)
    # Each pattern's conditional weights, then its variance. -1 marks a system
    # that has no factor.
    factors = plate(1:P) do p
        (R, factored) = ReactiveKernels.rk_try_cholesky_lower(reshape(systems[p, :], m, m))
        half = first(ReactiveKernels.rk_try_triangular_solve(R, crosses[p, :]))
        weights = first(ReactiveKernels.rk_try_triangular_solve(R', half))
        variance = 1.0 - sum(abs2.(half))
        return vcat(weights, factored ? variance : -1.0)
    end
    z = vec(first(ReactiveKernels.rk_try_triangular_solve(LowerTriangular(L),
        reshape(field, tables.channels, tables.states))))
    terms = plate(z, tables.pattern, tables.parents) do own, p, parents
        factor = factors[p]
        variance = factor[m + 1]
        residual = own - sum(factor[1:m] .* z[parents])
        return BRM._svi_field_density(residual^2, 1, variance > 0.0 ? variance : 1.0)[1]
    end
    outside = plate(1:P) do p
        variance = factors[p][m + 1]
        return (variance > 0.0) & (variance < Inf) ? 0.0 : 1.0
    end
    value = BRM._svi_field_normalizer(tables.states, tables.channels, sum(log.(diag(L)))) + sum(terms)
    inside = (spatial_length > 0.0) & (spatial_length < Inf) &
        (temporal_length > 0.0) & (temporal_length < Inf) & (sum(outside) == 0.0)
    return inside ? value : -Inf
end

# The column holding a term's fitted footprint is a record of those tables. Their
# sizes are numbers in the program, because FlatPPL fixes array sizes when it compiles.
struct _FlatPPLFootprint
    code::String
    tables::NamedTuple
end
Base.print(io::IO, x::_FlatPPLFootprint) = print(io, x.code)

function ReactiveKernels._FlatPPL.input(code, data::Vector{<:BRM._BRMGMRFFootprintSupport})
    F = ReactiveKernels._FlatPPL
    tables = _gmrf_vecchia_tables(only(data).geometry)
    _FlatPPLFootprint(code, NamedTuple{keys(tables)}(map(keys(tables), values(tables)) do name, x
        x isa Int ? F.Term(string(x), Int, nothing, (x, x)) : F.input("$code.$name", x)
    end))
end
# `footprint[1]`, whose `geometry` the field's law reads. The column holds one footprint.
function ReactiveKernels._FlatPPL.gather(x::_FlatPPLFootprint, i, f=getindex; ctx=nothing)
    i.bounds == (1, 1) || ReactiveKernels._FlatPPL.unsupported("entry $i of one footprint")
    (; geometry=x.tables)
end
function ReactiveKernelsPPL._flatppl_data(input, x::Vector{<:BRM._BRMGMRFFootprintSupport})
    tables = _gmrf_vecchia_tables(only(x).geometry)
    fields = Pair{String,String}[]
    record = Dict{String,Any}()
    for (name, table) in pairs(tables)
        table isa Int && continue
        domain, record[string(name)] = ReactiveKernelsPPL._flatppl_data(input, table)
        push!(fields, string(name) => domain)
    end
    ("cartprod($(ReactiveKernelsPPL._flatppl_record(fields)))", record)
end

ReactiveKernels._flatppl_function_call(ctx, ::typeof(_gmrf_vecchia_density), args) =
    only(ReactiveKernels._FlatPPL.body!(ctx, ReactiveKernels.plan(_gmrf_vecchia_table_graph),
        collect(Any, args)))

# x K₁(x). FlatPPL differentiates the product, and the two parts of that derivative
# cancel as x goes to zero: at 1e-12 its error exceeds the slope. Below 0.1 the
# program uses the series 1 + 2q Σ qᵏ (log(x/2) - dₖ) / (k! (k + 1)!), q = x²/4,
# whose first five terms are exact to rounding there. FlatPPL evaluates both forms,
# so each reads an x of its own range.
function ReactiveKernels._flatppl_elementwise(ctx, ::typeof(BRM._brm_vecchia_matern))
    F = ReactiveKernels._FlatPPL
    special = F.once!(id -> "$id = standard_module(\"special-functions\", \"0.1\")", ctx, :special)
    F.once!(ctx, :brm_matern) do id
        digamma(n) = sum(1 / k for k in 1:(n - 1); init=0.0) - Float64(MathConstants.eulergamma)
        series = foldr(0:4; init="0.0") do k, tail
            c, d = 2 / (factorial(k) * factorial(k + 1)), (digamma(k + 1) + digamma(k + 2)) / 2
            "($c * (l - ($d)) + q * $tail)"
        end
        push!(ctx.definitions, "$(id)_series(q, l) = 1.0 + q * $series",
            "$(id)_small(x) = $(id)_series(x * x / 4.0, log(x / 2.0))",
            "$(id)_large(x) = x * $special.bessel_k(1.0, x)")
        "$id(x) = ifelse(x > 0.0, ifelse(x < 0.1, $(id)_small(ifelse((x > 0.0) && (x < 0.1), x, 0.05)), " *
            "$(id)_large(ifelse(x < 0.1, 1.0, x))), 1.0)"
    end
end

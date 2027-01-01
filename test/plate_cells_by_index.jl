# test/plate_cells_by_index.jl — one cell of a plate output whose cells hold arrays.
#
# The index can be one that the model computes: `pred[end]`, `pred[k[1]]`, a field of a
# record, a component's input. With a name, `s = pred[end]` is the array of that cell and no
# list of cells, so `length(s)` counts its entries. Cells of one size that hold whole numbers
# or multiples of one matrix have a storage of their own in Stan.
#
# Run: julia --startup-file=no --project=test test/plate_cells_by_index.jl
include(joinpath(@__DIR__, "rk_consumer_support.jl"))
include(joinpath(@__DIR__, "model_line_support.jl"))

@brm function total(v, a)
    out = a * sum(v)
    return out
end
@brm function total_at(M, j, a)
    cell = M[j]
    out = a * sum(cell) + length(cell)
    return out
end
@brm function one_of(M, j, a)
    cell = M[j]
    out = a * length(cell) + sum(cell) + cell[2]
    return out
end
@brm function count_of(v, a)
    out = a * length(v)
    return out
end
@brm function count_renamed(M, j, a)
    cell = M[j]
    other = cell
    out = a * length(other)
    return out
end
@brm function count_doubled(M, j, a)
    cell = M[j]
    other = 2 .* cell
    out = a * length(other)
    return out
end
@brm function count_passed(M, j, a)
    cell = M[j]
    v ~ count_of(cell, a)
    return v
end
@brm function renamed_cell(M, j)
    cell = M[j]
    other = cell
    return other
end
@brm function same_cell(M, j)
    cell = M[j]
    return cell
end
@brm function rows_of(M, j, a)
    cell = M[j]
    out = a * size(cell, 1)
    return out
end
@brm function turned(M, j, a)
    cell = M[j]
    out = a * transpose(cell)[2]
    return out
end
@brm function last_row(M, j, a)
    cell = M[j]
    out = a * cell[end, 1]
    return out
end
@brm function times_cell(M, j, a)
    v = M[j]
    out = a * v
    return out
end
@brm function scaled_entry(c, s, t, a)
    scaled = a .* c[s]
    out = scaled[t]
    return out
end
@brm function last_of(k)
    out = k[end]
    return out
end
@brm function whole_cells(x)
    @plate for i in eachindex(x)
        q[i] = [i, 2]
    end
    return q
end
@brm function matrix_cells(x, S)
    @plate for i in eachindex(x)
        q[i] = x[i] .* S
    end
    return q
end
@brm function matrix_field(x, S)
    q ~ matrix_cells(x, S)
    level = sum(x)
    return (; q, level)
end
@brm function given_back(v)
    out = v
    return out
end
@brm function two_columns(D)
    picked = D[:, [1, 2]]
    return picked
end
StanBlocks.@deffun begin
    only_stan_has(a::real, b::real)::real = a * b
    only_stan_picks(k::int)::int = k
    only_stan_curve(a::real, x::vector[n])::vector[n] = a * x
    only_stan_lists(k::int[n])::int[n] = k
end

const CELLS = (; eta=[1.0, 2.0, 0.5], y=[0.3, -0.1, 0.2], x=[1.0, 3.0, -2.0], k=[2, 1, 3], j=2,
    settings=(; k=3, name=:q), S=[1.0 2.0; 3.0 4.0], D=[1 2 3; 4 5 6],
    groups=[[1, 2], [2, 3], [3, 1]], mask=[true, false, true],
    M=[[1.0 2.0; 3.0 4.0], [0.5 -1.0; 2.0 1.5], [2.0 0.0; 1.0 -0.5]],
    # Of several sizes.
    N=[[1.0 2.0; 3.0 4.0], [0.5 -1.0 3.0; 2.0 1.5 0.0], [2.0 1.0]],
    # No cells: Julia's length counts the entries.
    box=reshape(collect(1.0:12.0), 3, 2, 2))

# A line that reads the output `name` of a plate, whose cell `i` holds `cell`.
const OUTPUTS = Ref(0)
function of_output(value, cell, julia, after=_ -> [])
    name = Symbol(:out_of_plate_, OUTPUTS[] += 1)
    plate = :(@plate for i in eachindex(eta)
        $name[i] = $cell
    end)
    line(value(name), julia, plate, after(name)...)
end
scaled(M, d, a) = [(a * e) .* m for (e, m) in zip(d.eta, M)]
function one_cell_lines(cells, M)
    lines = []
    for (index, at) in (
            (Symbol("end"), d -> 3), (Expr(:call, :-, Symbol("end"), 1), d -> 2), (:(k[1]), d -> 2),
            (:(k[end]), d -> 3), (:(max(j - 1, 2)), d -> 2), (:(min(j, 3)), d -> 2), (:j, d -> 2), (:(j + 1), d -> 3), (2, d -> 2))
        named = Symbol(:one_, OUTPUTS[] + 1)
        push!(lines, of_output(_ -> :(sum($named) + a * length($named)), cells,
            (d, a) -> (c = scaled(M(d), d, a)[at(d)]; sum(c) + a * length(c)), p -> [:($named = $p[$index])]))
    end
    named = Symbol(:one_, OUTPUTS[] + 1)
    push!(lines, of_output(_ -> :(mean($named) + a * $named[2]), cells,
        (d, a) -> (c = scaled(M(d), d, a)[3]; mean(c) + a * c[2]), p -> [:($named = $p[end])]))
    for (call, at) in ((p -> :(total($p[end], a)), 3), (p -> :(total($p[k[1]], a)), 2))
        w = Symbol(:w_, OUTPUTS[] + 1)
        push!(lines, of_output(_ -> w, cells, (d, a) -> a * sum(scaled(M(d), d, a)[at]), p -> [:($w ~ $(call(p)))]))
    end
    w = Symbol(:w_, OUTPUTS[] + 1)
    push!(lines, of_output(_ -> w, cells, (d, a) -> (c = scaled(M(d), d, a)[2]; a * sum(c) + length(c)),
        p -> [:($w ~ total_at($p, j, a))]))
    lines
end
const ONE_CELL = [one_cell_lines(:((a * eta[i]) .* M[i]), d -> d.M); one_cell_lines(:((a * eta[i]) .* N[i]), d -> d.N)]

@stestset "one cell of matrices at an index that the model computes" begin
    @test wrong_lines(stan_density, ONE_CELL, CELLS, "plate_cells_by_index") == []
    @test wrong_lines(rk_density, ONE_CELL, CELLS, "") == []
end

@stestset "one cell at a field of a record, which RKBRMI does not read" begin
    lines = [of_output(_ -> :(sum(of_field)), :((a * eta[i]) .* M[i]),
        (d, a) -> sum(scaled(d.M, d, a)[3]), p -> [:(of_field = $p[settings.k])])]
    @test wrong_lines(stan_density, lines, CELLS, "plate_cells_by_field") == []
end

# In a cell the component knows only the name of its index.
@stestset "a component that a cell calls with the index of one cell" begin
    lines = []
    for (cells, M) in ((:((a * eta[i]) .* M[i]), d -> d.M), (:((a * eta[i]) .* N[i]), d -> d.N)),
            (index, at) in ((:(k[i]), d -> d.k), (:(k[k[i]]), d -> d.k[d.k]), (:j, d -> fill(d.j, 3)))
        p, q, w = (Symbol(name, :_called_, length(lines) + 1) for name in (:p, :q, :w))
        made = :(@plate for i in eachindex(eta)
            $p[i] = $cells
        end)
        called = :(@plate for i in eachindex(eta)
            $w ~ one_of($p, $index, a)
            $q[i] = $w
        end)
        push!(lines, line(q, (d, a) -> [a * length(c) + sum(c) + c[2] for c in scaled(M(d), d, a)[at(d)]],
            made, called))
    end
    @test wrong_lines(stan_density, lines, CELLS, "plate_cells_by_component") == []
    @test wrong_lines(rk_density, lines, CELLS, "") == []
end

@stestset "one cell at an index that only Stan can compute" begin
    lines = [
        of_output(p -> :(sum($p[only_stan_picks(j)])), :([a * eta[i], 2.0 * a]), (d, a) -> 4a),
        of_output(p -> :(sum($p[only_stan_picks(j)]) + a * length($p[only_stan_picks(j)])), :((a * eta[i]) .* M[i]),
            (d, a) -> (c = scaled(d.M, d, a)[2]; sum(c) + a * length(c))),
        of_output(p -> :(a * sum($p[only_stan_lists(k)[1]])), :((a * eta[i]) .* M[i]), (d, a) -> a * sum(scaled(d.M, d, a)[2])),
        of_output(_ -> :(sum(stan_number) + a * length(stan_number) + mean(stan_number)), :(a * eta[i]), (d, a) -> 5a,
            p -> [:(stan_number = $p[only_stan_picks(j)])]),
    ]
    @test wrong_lines(stan_density, lines, CELLS, "plate_cells_by_stan") == []
end

# Stan stores one matrix like a list of vectors. A value made from the cell keeps what it is
# where BRM knows the index. Where it does not, only `length`, `sum` and `mean` of the
# selection itself are taken.
@stestset "a value made from one cell" begin
    cells = :((a * eta[i]) .* M[i])
    called(call) = p -> (w = Symbol(:made_, OUTPUTS[]); q = Symbol(:made_out_, OUTPUTS[]);
        made = :(@plate for i in eachindex(eta)
            $w ~ $(call(p))
            $q[i] = $w
        end);
        [made])
    in_cells(call, julia, of=cells) = of_output(_ -> Symbol(:made_out_, OUTPUTS[]), of, julia,
        called(call))
    entries(at) = (d, a) -> [a * c[at...] for c in scaled(d.M, d, a)[d.k]]
    known = [
        in_cells(p -> :(count_renamed($p, k[i], a)), (d, a) -> 4a),
        in_cells(p -> :(count_doubled($p, k[i], a)), (d, a) -> 4a),
        in_cells(p -> :(count_passed($p, k[i], a)), (d, a) -> 4a),
        in_cells(p -> :(rows_of($p, k[i], a)), (d, a) -> 2a),
        in_cells(p -> :(turned($p, k[i], a)), entries((1, 2))),
        in_cells(p -> :(last_row($p, k[i], a)), entries((2, 1))),
        in_cells(p -> :(count_of($p[k[i]], a)), (d, a) -> 4a),
        in_cells(p -> :(count_of(2 .* $p[k[i]], a)), (d, a) -> 4a),
        # A list of cells for each call.
        in_cells(p -> :(count_of($p[groups[i]], a)), (d, a) -> 2a),
        in_cells(p -> :(count_of($p[groups[i]], a)), (d, a) -> 2a, :([a * eta[i], 2.0, 1.0])),
        in_cells(p -> :(count_of($p[groups[i]], a)), (d, a) -> 2a, :([i, 2, 1])),
        # An index that the model computes from the data.
        of_output(_ -> :known_f, cells, (d, a) -> 4a, p -> [:(found = findall(mask)), :(known_f ~ count_of($p[found[1]], a))]),
        of_output(_ -> :(a * length(known_back)), cells, (d, a) -> 2a,
            p -> [:(marked = findall(mask)), :(back = reverse(marked)), :(known_back = 2 .* $p[back])]),
        of_output(_ -> :(a * length(known_double)), cells, (d, a) -> 4a, p -> [:(known_one = $p[j]), :(known_double = 2 .* known_one)]),
        of_output(_ -> :(a * length(known_second)), cells, (d, a) -> 4a, p -> [:(known_first = $p[3]), :(known_second = known_first)]),
        of_output(_ -> :known_w, cells, (d, a) -> 4a, p -> [:(known_cell = $p[2]), :(known_w ~ count_of(known_cell, a))]),
        of_output(_ -> :(a * length(known_r)), cells, (d, a) -> 4a, p -> [:(known_r ~ renamed_cell($p, j))]),
        of_output(_ -> :known_v, cells, (d, a) -> 4a, p -> [:(known_v ~ count_of($p[2], a))]),
    ]
    @test wrong_lines(stan_density, known, CELLS, "plate_cells_made") == []
    @test wrong_lines(rk_density, known, CELLS, "") == []
    # BRM does not know what these cells hold.
    unseen = :(only_stan_has(a, eta[i]))
    of_stan = [
        in_cells(p -> :(times_cell($p, k[i], a)), (d, a) -> a^2 .* d.eta[d.k], unseen),
        in_cells(p -> :(same_cell($p, k[i])), (d, a) -> a .* d.eta[d.k], unseen),
        in_cells(p -> :(scaled_entry($p, k[i], 1, a)), (d, a) -> a^2 .* d.eta[d.k] .* d.x[1], :(only_stan_curve(a * eta[i], x))),
        of_output(p -> :(sum($p[turned_back] .+ a)), unseen, (d, a) -> a * (d.eta[3] + d.eta[1]) + 2a,
            p -> [:(places = findall(mask)), :(turned_back = reverse(places))]),
        of_output(p -> :(sum($p[only_stan_picks(j)] .+ a)), unseen, (d, a) -> 3a),
    ]
    @test wrong_lines(stan_density, of_stan, CELLS, "plate_cells_of_stan") == []
    refused = Dict(
        "a name" => p -> [:(s = $p[only_stan_picks(j)]), :(r = length(s))],
        "a sum for each cell where it is written" => p -> [:(r = sum.($p[only_stan_picks(j)]))],
        "a product where it is written" => p -> [:(r = 2 .* $p[only_stan_picks(j)])],
        "its rows" => p -> [:(r = size($p[only_stan_picks(j)], 1))],
        "a second name" => p -> [:(s = $p[only_stan_picks(j)]), :(t = s), :(r = length(t))],
        "a product" => p -> [:(s = $p[only_stan_picks(j)]), :(t = 2 .* s), :(r = length(t))],
        "a sum for each cell" => p -> [:(s = $p[only_stan_picks(j)]), :(r = sum.(s))],
        "a component's input" => p -> [:(r ~ count_of($p[only_stan_picks(j)], a))],
        "an index that a component returns" => p -> [:(s ~ last_of(k)), :(r ~ count_of($p[s], a))],
        "a component's result" => p -> [:(w ~ same_cell($p, only_stan_picks(j))), :(r = length(w))],
        "a renamed result" => p -> [:(w ~ renamed_cell($p, only_stan_picks(j))), :(r = length(w))],
    )
    for (what, after) in refused
        err = try
            SBBRMI(model_of([of_output(_ -> :(a .* r), cells, nothing, after)], CELLS); mod=@__MODULE__, total_groups=())
        catch caught
            caught
        end
        @test (what, occursin("is one matrix or a list of cells", sprint(showerror, err))) == (what, true)
    end
end

# Cells of whole numbers are rows of an integer array in Stan.
@stestset "cells of whole numbers, selected and returned" begin
    lines = [
        of_output(p -> :(a * sum($p[[1, 3]][2])), :([i, 2]), (d, a) -> 5a),
        of_output(_ -> :(a * sum(two_whole[2]) + length(two_whole)), :([i, 2]), (d, a) -> 5a + 2, p -> [:(two_whole = $p[[1, 3]])]),
        line(:(a * length(w_1)), (d, a) -> 3a, :(w_1 ~ whole_cells(eta))),
        line(:(a * sum(w_2[2])), (d, a) -> 4a, :(w_2 ~ whole_cells(eta))),
        line(:(a * length(w_3[[1, 3]])), (d, a) -> 2a, :(w_3 ~ whole_cells(eta))),
        line(:(a .* sum(w_4)[[1, 2, 2]]), (d, a) -> a .* [6, 6, 6], :(w_4 ~ whole_cells(eta))),
        line(:((a .* reduce(vcat, w_5))[[2, 3, 5]]), (d, a) -> a .* [2, 2, 3], :(w_5 ~ whole_cells(eta))),
        # A matrix of whole numbers is no list of cells.
        line(:((a .* reduce(vcat, w_6))[1:3]), (d, a) -> a .* [1, 4, 2], :(w_6 ~ two_columns(D))),
    ]
    @test wrong_lines(stan_density, lines, CELLS, "plate_cells_whole") == []
    @test wrong_lines(rk_density, lines, CELLS, "") == []
end

one_matrix(d, a) = [(a * e) .* d.S for e in d.eta]
whole(i) = [i, 2]
const EQUAL_CELLS = [
    of_output(p -> :(sum($p[2])), :((a * eta[i]) .* S), (d, a) -> sum(one_matrix(d, a)[2])),
    of_output(p -> :(sum.($p) .+ a .* length.($p)), :((a * eta[i]) .* S),
        (d, a) -> sum.(one_matrix(d, a)) .+ a .* length.(one_matrix(d, a))),
    of_output(p -> :(maximum.($p)), :((a * eta[i]) .* S), (d, a) -> maximum.(one_matrix(d, a))),
    of_output(_ -> :(sum.(twice)), :((a * eta[i]) .* S), (d, a) -> 2 .* sum.(one_matrix(d, a)), p -> [:(twice = 2 .* $p)]),
    of_output(_ -> :(sum.(times_x)), :((a * eta[i]) .* S), (d, a) -> d.x .* sum.(one_matrix(d, a)),
        p -> [:(times_x = $p .* x)]),
    of_output(p -> :(a .* sum.($p)), :([i, 2]), (d, a) -> a .* sum.(whole.(1:3))),
    of_output(p -> :(a .* maximum.($p) .+ length.($p)), :([i, 2]), (d, a) -> a .* maximum.(whole.(1:3)) .+ 2),
    of_output(p -> :(a * sum(reduce(vcat, $p))), :([i, 2]), (d, a) -> a * 12),
    of_output(p -> :(a .* reduce(vcat, $p[[1, 3]])[2:4]), :([i, 2]), (d, a) -> a .* [2, 3, 2]),
    of_output(p -> :(sum(a .* sum($p) ./ length($p))), :([i, 2]), (d, a) -> a * 12 / 3),
    of_output(p -> :(a * sum(mean($p[[1, 3]]))), :([i, 2]), (d, a) -> a * 4),
    of_output(_ -> :(a * sum(last_whole)), :([i, 2]), (d, a) -> a * 5, p -> [:(last_whole = $p[end])]),
]
@stestset "cells of one size" begin
    @test wrong_lines(stan_density, EQUAL_CELLS, CELLS, "plate_cells_of_one_size") == []
    @test wrong_lines(rk_density, EQUAL_CELLS, CELLS, "") == []
end

# A plate whose cells compute `stmts` and keep the last one under `name`.
function plated(name, stmts...)
    made = :(@plate for i in eachindex(eta)
        0
    end)
    made.args[end].args[2] = Expr(:block, stmts[1:end-1]..., :($name[i] = $(last(stmts))))
    made
end
# Several of these cells are an array of matrices in Stan, whose functions count every entry.
@stestset "a list of matrix cells of one size" begin
    cells = :((a * eta[i]) .* S)
    function listed(julia, body)
        name = Symbol(:listed_, OUTPUTS[] + 1)
        of_output(_ -> name, cells, julia, function (p)
            [plated(name, body(p)...)]
        end)
    end
    lines = [
        listed((d, a) -> 2a, p -> [:(a * length($p[groups[i]]))]),
        listed((d, a) -> 4a, p -> [:(c = $p[k[i]]), :(a * length(c))]),
        line(:(a * length(w_7)), (d, a) -> 3a, :(w_7 ~ matrix_cells(eta, S))),
        line(:(a * length(w_8[[1, 3]])), (d, a) -> 2a, :(w_8 ~ matrix_cells(eta, S))),
        line(:(a * length(w_9[2])), (d, a) -> 4a, :(w_9 ~ matrix_cells(eta, S))),
        line(:(a * sum(w_10[2])), (d, a) -> a * sum(2 .* d.S), :(w_10 ~ matrix_cells(eta, S))),
        line(:(a * length(w_11.q) + w_11.level), (d, a) -> 3a + 3.5, :(w_11 ~ matrix_field(eta, S))),
        of_output(_ -> :(a * length(w_13)), cells, (d, a) -> 3a, p -> [:(w_13 ~ given_back($p))]),
        line(:in_cell_14, (d, a) -> 3a, :(w_14 ~ matrix_cells(eta, S)), plated(:in_cell_14, :(a * length(w_14)))),
        line(:in_cell_15, (d, a) -> 12a, :(w_15 ~ given_back(box)), plated(:in_cell_15, :(a * length(w_15)))),
        # A position that the model computes from lists of the data.
        of_output(_ -> :known_most, cells, (d, a) -> 2a, p -> [:(turned_groups = reverse(groups)),
            :(most = maximum(turned_groups)), :(known_most ~ count_of($p[most], a))]),
    ]
    # RKBRMI takes no array of three dimensions in a likelihood.
    boxed = line(:(a * length(w_12)), (d, a) -> 12a, :(w_12 ~ given_back(box)))
    @test wrong_lines(stan_density, [lines; boxed], CELLS, "plate_cells_listed") == []
    @test wrong_lines(rk_density, lines, CELLS, "") == []
end

@brm function count_of_named(M, j, a)
    N = M
    cell = N[j]
    n ~ count_of(cell, a)
    return n
end
@brm function count_of_one(M, j, a)
    cell = M[j]
    n ~ count_of(cell, a)
    return n
end
# Stan reads one matrix or several by their type, where only Stan knows the index.
@stestset "a cell of a component's result at an index that only Stan computes" begin
    from(name) = [:($name ~ matrix_cells(eta, S)), :($(Symbol(name, :_s)) = $name[only_stan_picks(j)])]
    lines = [
        line(:(a * sum(r_1_s)), (d, a) -> a * sum(2 .* d.S), from(:r_1)...),
        line(:(a * r_2_s[1, 2]), (d, a) -> a * 4, from(:r_2)...),
        line(:(a * sum(2 .* r_3_s)), (d, a) -> 2a * sum(2 .* d.S), from(:r_3)...),
        line(:(a * length(r_4_s)), (d, a) -> 4a, from(:r_4)...),
        line(:r_5_n, (d, a) -> 4a, from(:r_5)..., :(r_5_n ~ count_of(r_5_s, a))),
        line(:r_6_n, (d, a) -> 4a, :(r_6 ~ matrix_cells(eta, S)), :(r_6_n ~ count_of_one(r_6, only_stan_picks(j), a))),
        line(:r_7_n, (d, a) -> 4a, :(r_7 ~ matrix_cells(eta, S)), :(r_7_n ~ count_of_named(r_7, only_stan_picks(j), a))),
    ]
    @test wrong_lines(stan_density, lines, CELLS, "plate_cells_stan_index") == []
end

# A cell's second name for a whole output.
@stestset "a whole output under a name of the cell" begin
    vectors, whole_numbers, equal = :([a * eta[i], 2.0]), :([i, 2]), :((a * eta[i]) .* S)
    named(cell, julia, value) = (name = Symbol(:named_, OUTPUTS[] + 1);
        of_output(_ -> name, cell, julia, p -> [plated(name, :(picked = $p), value)]))
    passed(cell) = (name = Symbol(:named_, OUTPUTS[] + 1); of_output(_ -> name, cell, (d, a) -> 3a,
        p -> [plated(name, :(picked = $p), :(w ~ count_of(picked, a)), :w)]))
    in_loop(give) = (name = Symbol(:named_, OUTPUTS[] + 1);
        of_output(_ -> name, vectors, (d, a) -> [a * (d.eta[j] + d.eta[2] + d.eta[3]) for j in d.k],
            p -> [plated(name, give(p), :(@scan begin
                h[1] = picked[k[i]][1]
                for t in 2:3
                    h[t] = h[t - 1] + picked[t][1]
                end
            end), :(h[3]))]))
    lines = [
        named(equal, (d, a) -> [a * sum(one_matrix(d, a)[j]) for j in d.k], :(a * sum(picked[k[i]]))),
        named(equal, (d, a) -> [one_matrix(d, a)[j][1, 2] for j in d.k], :(picked[k[i]][1, 2])),
        named(equal, (d, a) -> 3a, :(a * length(picked))),
        named(vectors, (d, a) -> [a * (a * d.eta[j] + 2) for j in d.k], :(a * sum(picked[k[i]]))),
        named(vectors, (d, a) -> 3a, :(a * length(picked))),
        named(whole_numbers, (d, a) -> [a * (j + 2) for j in d.k], :(a * sum(picked[k[i]]))),
        named(whole_numbers, (d, a) -> 3a, :(a * length(picked))),
        named(:(a * eta[i]), (d, a) -> [a * d.eta[j] for j in d.k], :(picked[k[i]])),
        passed(equal), passed(vectors), passed(:(a * eta[i])), passed(whole_numbers), passed(:((a * eta[i]) .* M[i])),
        # A second name for the second name.
        (name = Symbol(:named_, OUTPUTS[] + 1); of_output(_ -> name, equal, (d, a) -> 3a,
            p -> [plated(name, :(picked = $p), :(again = picked), :(w ~ count_of(again, a)), :w)])),
        # Read in a loop of the cell.
        in_loop(p -> :(picked = $p)),
    ]
    @test wrong_lines(stan_density, lines, CELLS, "plate_cells_second_name") == []
    # StanBlocks takes no generator in a cell. One can have either name for its own variable.
    generators = [
        named(equal, (d, a) -> 3a + sum(d.eta), :(a * length(picked) + sum(picked for picked in eta))),
        (name = Symbol(:named_, OUTPUTS[] + 1); of_output(_ -> name, equal, (d, a) -> 3a + sum(d.eta),
            p -> [plated(name, :(picked = $p), :(total = sum($p for $p in eta)), :(a * length(picked) + total))])),
    ]
    @test wrong_lines(rk_density, [lines; generators], CELLS, "") == []
    # A choice between two outputs, read by cell.
    chosen(cell, julia, value) = (name = Symbol(:named_, OUTPUTS[] + 1);
        of_output(_ -> name, cell, julia, p -> [plated(name, :(picked = eta[i] > 1 ? $p : $p), value)]))
    choices = [
        chosen(equal, (d, a) -> [sum(one_matrix(d, a)[j]) for j in d.k], :(sum(picked[k[i]]))),
        chosen(vectors, (d, a) -> [a * d.eta[j] + 2 for j in d.k], :(sum(picked[k[i]]))),
        chosen(vectors, (d, a) -> fill(a * d.eta[3], 3), :(picked[end][1])),
        (name = Symbol(:named_, OUTPUTS[] + 1);
         of_output(_ -> name, vectors, (d, a) -> [a * d.eta[j] + 2 for j in d.k], p -> [plated(name,
             :(picked = if eta[i] > 1; $p; elseif eta[i] > 0.7; $p; else $p end), :(sum(picked[k[i]])))])),
        # Second names, and a condition on a value of the cell.
        (name = Symbol(:named_, OUTPUTS[] + 1);
         of_output(_ -> name, vectors, (d, a) -> [a * d.eta[j] + 2 for j in d.k],
             p -> [plated(name, :(one = $p), :(level = eta[i]), :(picked = level > 1 ? one : one), :(sum(picked[k[i]])))])),
    ]
    @test wrong_lines(stan_density, choices, CELLS, "plate_cells_chosen") == []
    # StanBlocks 0.2.176 stores a condition that a loop does not change as a real number.
    in_loops = [in_loop(p -> :(picked = eta[i] > 1 ? $p : $p)),
        in_loop(p -> :(picked = if eta[i] > 1; $p; elseif eta[i] > 0.7; $p; else $p end))]
    @test wrong_lines(rk_density, [choices; in_loops], CELLS, "") == []
    # Stan would take the numbers of all cells of these.
    for (what, statements) in (
            "more than once" => p -> [:(picked = $p), :(picked = $p), :(a * length(picked))],
            "by a condition" => p -> [:(picked = eta[i] > 0 ? $p : $p), :(a * length(picked))],
            "by a condition" => p -> [:(one = $p), :(picked = eta[i] > 0 ? one : one), :(a * length(picked))])
        refused = of_output(_ -> :named_refused, equal, nothing, p -> [plated(:named_refused, statements(p)...)])
        err = try
            stan_density([refused], CELLS, "plate_cells_named_refused")
            nothing
        catch err
            err
        end
        @test (what, occursin(what, sprint(showerror, err))) == (what, true)
    end
end

# The component's plate fills the cells, and a cell of the model's plate reads them.
@brm function filled_matrices(eta, S, a)
    @plate for i in eachindex(eta)
        cells[i] = (a * eta[i]) .* S
    end
    return cells
end
@brm function filled_vectors(eta, a)
    @plate for i in eachindex(eta)
        cells[i] = [a * eta[i], 2.0]
    end
    return cells
end
@brm function filled_numbers(eta, a)
    @plate for i in eachindex(eta)
        cells[i] = a * eta[i]
    end
    return cells
end
@stestset "the cells of a component that a cell calls" begin
    filled(call, julia, value...) = (name = Symbol(:filled_, OUTPUTS[] += 1);
        line(name, julia, plated(name, :(w ~ $call), value...)))
    matrices, vectors, numbers = :(filled_matrices(eta, S, a)), :(filled_vectors(eta, a)), :(filled_numbers(eta, a))
    lines = [
        filled(matrices, (d, a) -> 3a, :(a * length(w))),
        filled(matrices, (d, a) -> [sum(one_matrix(d, a)[j]) for j in d.k], :(sum(w[k[i]]))),
        filled(matrices, (d, a) -> fill(one_matrix(d, a)[3][1, 2], 3), :(w[end][1, 2])),
        filled(matrices, (d, a) -> 3a, :(v ~ count_of(w, a)), :v),
        filled(vectors, (d, a) -> 3a, :(a * length(w))),
        filled(vectors, (d, a) -> [a * d.eta[j] + 2 for j in d.k], :(sum(w[k[i]]))),
        filled(vectors, (d, a) -> sum(a * e + 2 for e in d.eta), :(sum(sum(v) for v in w))),
        filled(vectors, (d, a) -> 3a, :(v ~ count_of(w, a)), :v),
        filled(numbers, (d, a) -> [3a + a * d.eta[j] for j in d.k], :(a * length(w) + w[k[i]])),
        filled(numbers, (d, a) -> a * sum(d.eta), :(v = w), :(sum(v))),
    ]
    # StanBlocks 0.2.176 declares such cells twice, and Stan refuses the program.
    @test wrong_lines(rk_density, lines, CELLS, "") == []
end

@stestset "a plate without cells of matrices or whole numbers" begin
    none = (; eta=Float64[], y=Float64[], x=Float64[], S=CELLS.S)
    sums = [of_output(p -> :(a .* sum.($p)), cell, nothing) for cell in (:((a * eta[i]) .* S), :([i, 2]))]
    # RKBRMI refuses the product for cells that hold `[i, 2]`.
    products = [of_output(p -> :(sum.($p .* x)), cell, nothing) for cell in (:((a * eta[i]) .* S), :([i, 2]))]
    @test isapprox(stan_density([sums; products], none, "plate_cells_none")(0.7), logpdf(Normal(), 0.7))
    @test isapprox(rk_density([sums; products[1:1]], none, "")(0.7), logpdf(Normal(), 0.7))
end

# Without a Julia method BRM does not know what the cells hold. Stan does.
const UNSEEN = [
    of_output(p -> :(a * sum($p .> 0)), :(only_stan_has(a, x[i])), (d, a) -> a * count(>(0), a .* d.x)),
    of_output(p -> :(a * sum(0 .< $p)), :(only_stan_has(a, x[i])), (d, a) -> a * count(>(0), a .* d.x)),
    of_output(_ -> :(a .* above), :(only_stan_has(a, x[i])), (d, a) -> a .* (a .* d.x .> 0), p -> [:(above = $p .> 0)]),
]
@stestset "a comparison of cells that only Stan knows" begin
    @test wrong_lines(stan_density, UNSEEN, CELLS, "plate_cells_unseen") == []
end

@stestset "a function of each number of a column is refused" begin
    for f in (:maximum, :minimum, :mean)
        err = try
            stan_density([line(:(a .* $f.(x)), nothing)], CELLS, "plate_cells_refused")
        catch caught
            caught
        end
        @test occursin("an entry is one number", sprint(showerror, err))
    end
end

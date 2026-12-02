include(joinpath(@__DIR__, "..", "tsv_fields.jl"))

const DEFAULT_MATRIX_PATH = normpath(joinpath(@__DIR__, "..", "model_matrix.tsv"))

"""One source row, kept losslessly as the strings recorded in `model_matrix.tsv`."""
struct InventoryRow
    line::Int
    values::Dict{String,String}
end

Base.getindex(row::InventoryRow, key::AbstractString) = get(row.values, String(key), "")

"""
Read the authoritative inventory matrix at runtime.

The inventory is deliberately not compiled into this module. Empty fields and
all recorded columns remain distinguishable. Fields decode the assembler's
escaping, and malformed row widths fail closed instead of shifting evidence
into the wrong fields.
"""
function load_matrix(path::AbstractString=DEFAULT_MATRIX_PATH)
    lines = readlines(path)
    isempty(lines) && throw(ArgumentError("inventory matrix is empty: $path"))
    header = split(first(lines), '\t'; keepempty=true)
    length(unique(header)) == length(header) ||
        throw(ArgumentError("inventory matrix has duplicate column names: $path"))

    rows = InventoryRow[]
    for (offset, line) in enumerate(Iterators.drop(lines, 1))
        line_number = offset + 1
        values = split(line, '\t'; keepempty=true)
        length(values) == length(header) || throw(ArgumentError(
            "inventory matrix row $line_number has $(length(values)) fields; " *
            "expected $(length(header))",
        ))
        push!(rows, InventoryRow(line_number, Dict(zip(header, tsv_unescape.(values)))))
    end
    rows
end

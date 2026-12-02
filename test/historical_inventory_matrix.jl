using Test

module InventoryMatrix
include(joinpath(@__DIR__, "..", "research", "historical_model_inventory",
                 "gallery", "inventory_matrix.jl"))
end

@testset "historical matrix fields round trip to gallery values" begin
    values = ["", "plain", "μ ~ 1 + x\ny ~ Normal(μ, 1)", "tab\there",
              "carriage\rreturn", raw"literal\n and \t and \r", raw"C:\models\toy",
              "trailing\\", "slash\\\nnewline"]
    mktemp() do path, io
        println(io, "row_key\tformula_return\tempty")
        for (i, value) in enumerate(values)
            println(io, "toy:$i\t", InventoryMatrix.tsv_escape(value), "\t")
        end
        close(io)
        rows = InventoryMatrix.load_matrix(path)
        @test length(rows) == length(values)
        @test [row["formula_return"] for row in rows] == values
        @test [row["row_key"] for row in rows] == ["toy:$i" for i in eachindex(values)]
        @test [row.line for row in rows] == collect(2:(length(values) + 1))
        @test all(row -> row["empty"] == "", rows)
        @test all(row -> row["absent"] == "", rows)
        @test length(readlines(path)) == length(values) + 1
    end
    @test InventoryMatrix.tsv_unescape(raw"unknown\q") == raw"unknown\q"
end

@testset "historical matrix malformed input remains an error" begin
    for contents in ("", "row_key\trow_key\na\tb\n", "row_key\tformula\na\n",
                     "row_key\na\textra\n")
        mktemp() do path, io
            write(io, contents)
            close(io)
            @test_throws ArgumentError InventoryMatrix.load_matrix(path)
        end
    end
    mktemp() do path, io
        println(io, "row_key\tformula")
        close(io)
        @test isempty(InventoryMatrix.load_matrix(path))
    end
end

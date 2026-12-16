# Moved from src/sb_cell_formulas.jl: the definitions that use StanBlocks.

_sb_cell_formula_syntax(x::StanBlocks.SlicModel) =
    (; model=_sb_cell_formula_syntax(x.model), x.data, x.mod, x.observations, x.derived)

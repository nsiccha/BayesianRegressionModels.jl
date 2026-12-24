# The screen for typed formulas and the list of names they may call are BRM's
# (`brm_formula_violation`, src/formula_screen.jl), so the web app follows what
# BRM exports. Here are only the names the gallery writes for syntax BRM does not
# have yet: `centered(g)` and `dp(g)`. Nothing defines them, so a model that calls
# one stops when it is built. A confidential `<prefix>-ext.jl` pushes its own
# functions into `_ALLOWED_CALLS`.
const _ALLOWED_CALLS = union!(brm_formula_calls(), (:centered, :dp))
walk(x) = brm_formula_violation(x; calls=_ALLOWED_CALLS)

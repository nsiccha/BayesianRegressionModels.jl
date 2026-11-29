# Moved from src/nlme_conditional.jl: the definitions that use StanBlocks.

function _brm_nlme_copy_conditional_target(::SBBRMI, target, stack)
    model = target.model
    copied = BridgeStan.StanModel(Libdl.dlpath(model.lib), model.data,
        model.seed; warn=false)
    stack[model] = copied
    Base.deepcopy_internal(target, stack)
end

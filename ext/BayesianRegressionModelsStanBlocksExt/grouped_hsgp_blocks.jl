# Moved from src/grouped_hsgp_blocks.jl: the definitions that use StanBlocks.

_grouped_hsgp_blocks(d::BRMDescriptor{<:Any,<:StanBlocks.ModelDescriptor}) =
    _grouped_hsgp_blocks(d.plan, d.stan)

# The existing regression corpus was assembled before this exporter. Only its
# BRM declarations and data are used. No Stan backend is constructed or run.
module Corpus
include(joinpath(@__DIR__, "..", "..", "test", "stanblocks_preservation_corpus.jl"))
end

using BayesianRegressionModels, ReactiveKernels, ReactiveKernelsPPL

function bind_case(item)
    rk = RKBRMI(item.builder(item.data))
    hasproperty(item,:replay) ? reprocess(rk,item.replay) : rk
end

module BayesianRegressionModelsStanBlocksExt

# BRM's Stan backend: SBBRMI lowers a BRMI to a StanBlocks SLIC model, which
# BridgeStan compiles and runs. StanBlocks (which requires BridgeStan) is a
# weak dependency of BRM, so an environment that only uses the RK backend
# carries neither (snag `stanblocks-and-b-0e9cf921`, user pick `079l8hv`).
#
# These files hold the definitions that use StanBlocks or BridgeStan, moved
# here from BRM's own files of the same names, in BRM's include order; the
# backend-neutral lowering they build on stays in BRM. Every BRM name is
# imported, so the definitions read and extend BRM's bindings exactly as they
# did inside BRM: a method here adds to BRM's function, and a function only
# these files define is declared in BRM (src/stan_backend_functions.jl)
# wherever BRM code or a consumer calls it. SBBRMI's default model module is
# this module, where BRM's SLIC submodels are defined.

using BayesianRegressionModels
using StanBlocks
import StanBlocks: EachCol, NestedRaggedVector, RaggedMatrix, RaggedVector
const BridgeStan = StanBlocks.BridgeStan

# The packages BRM's own files load at top level, so the definitions moved here
# see the names they saw inside BRM. The import loop below covers BRM's
# explicit imports but not a whole-module `using`. test/stanblocks_boundary.jl
# checks that every top-level `using`/`import` in src/ appears here.
using OrderedCollections
using LogExpFunctions, InverseFunctions, Distributions, Libdl, LogDensityProblems, LinearAlgebra, SpecialFunctions, Random, Statistics
using StaticArrays: SMatrix, SVector, MMatrix, MVector
using SparseArrays: SparseMatrixCSC, sparse, spzeros, spdiagm, nonzeros, rowvals, nzrange, blockdiag
using Bessels: besselk, besselk0, besselk1
import SparseArrays
import PowerScaling
import Treebars
using Treebars: ProgressNode
import FixedEffects
using StatsBase: AbstractWeights, AnalyticWeights, FrequencyWeights, ProbabilityWeights, UnitWeights, Weights, aweights, fweights, inverse_rle, pweights, uweights, weights
import CategoricalArrays as CA
import StatsFuns
using StatsFuns: normcdf, norminvcdf
using Serialization
using SHA: sha256
using Preferences: @load_preference
using DataStructures: IntDisjointSets, find_root
using DataStructures: BinaryMinHeap
using ReparametrizableDistributions: PartiallyCentered, reparam
using ReparametrizableDistributions: dirichlet_log_simplex!

for name in names(BayesianRegressionModels; all=true, imported=true)
    text = String(name)
    (startswith(text, "#") || name in (:eval, :include, :BayesianRegressionModels)) && continue
    # A name BRM exports but never defines has no binding to import.
    isdefined(BayesianRegressionModels, name) || continue
    # StanBlocks' own exports stay StanBlocks' (BRM defines none of them).
    isdefined(StanBlocks, name) && name in names(StanBlocks) && continue
    @eval import BayesianRegressionModels: $name
end

include("sb_vocabulary.jl")
include("derived_data.jl")
include("sbimpl.jl")
include("sb_family_by.jl")
include("condition_groups.jl")
include("sb_gmrf.jl")
include("sb_gmrf_multiresolution.jl")
include("sb_marginal_ranef.jl")
include("sb_cell_julia.jl")
include("sb_hidden_markov.jl")
include("sb_cell_formulas.jl")
include("sb_plate_outputs.jl")
include("component_backends.jl")
include("component_cells.jl")
include("component_collection_cells.jl")
include("rk_artifact.jl")
include("sb_affine.jl")
include("sb_censored_delays.jl")
include("cell_total_coordinates.jl")
include("lower_bounded_shares.jl")
include("total_effects.jl")
include("total_effects_plan.jl")
include("s2z_plan.jl")
include("descriptor.jl")
include("prediction.jl")
include("grouped_hsgp_blocks.jl")
include("population_model.jl")
include("new_level_draws.jl")
include("coordinate_transport.jl")
include("nlme_joint_start.jl")
include("nlme_conditional.jl")
include("start_values.jl")
include("start_components.jl")
include("laplace_start.jl")
include("covariate_resampling.jl")
include("description_priors.jl")
include("description_render.jl")
include("description_semantics.jl")
include("adaptive_centering.jl")
include("conditional_effects.jl")

end

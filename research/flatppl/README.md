# A core FlatPPL exporter for bound RKPPL models

This research module takes the kernel and bound plan produced by
ReactiveKernelsPPL (RKPPL). For a BayesianRegressionModels (BRM) user, these
are already available from the ReactiveKernels (RK) backend. The module
depends on RKPPL, JSON and SHA. It adds no package dependency or public BRM API.

## Export a model

Run Julia from the repository root in the test environment. Use a fresh
destination. The files include the response data and prepared input values.

```julia
using BayesianRegressionModels, Distributions, ReactiveKernels, ReactiveKernelsPPL
include("research/flatppl/RKPPLFlatPPL.jl")
using .RKPPLFlatPPL

model = @brm begin
    log(rate) ~ 1 + x + w
    count .~ Poisson.(rate)
end
rk = RKBRMI(model((; x=[-0.8, 0.1, 0.6], w=[0.5, 0.0, -0.5], count=[0, 3, 1])))
write_flatppl(rk.model, rk_bound_plan(rk), "counts"; cli=ENV["FLATPPL"])
```

The optional `cli` runs the Rust compiler's `infer` check before the directory
is published. For a directly authored RKPPL model, use
`write_flatppl(build_kernel(plan), plan, "counts")` with its bound plan.
See `bare_model()` in [examples.jl](examples.jl) for a complete example.

- `main.flatppl` declares the joint law, conditions on the observed fields
  and exposes a log density in constrained coordinates.
- `data.json` holds the numeric values needed by this particular binding.
  Matrix entries are serialized by row. Array sizes are fixed in the program.
- `map.json` links generated identifiers to the original names and flat
  coordinates to RK sampler coordinates. It also labels correlation factors.
- `SHA256SUMS` detects accidental changes to those three files.

With the pinned Python environment, run from the same directory as before.

```python
import sys
import jax
sys.path.insert(0, "research/flatppl")
from consumer import load_target

target, names, meta = load_target("counts")
value, grad = jax.jit(jax.value_and_grad(target.flat.fn))(target.flat.init)
print(float(value), dict(zip(names, grad.tolist())))
```

Here `names` gives the RK names in FlatPPL order. The reader requests free
coordinates and includes the change-of-variables Jacobian. Correlation factors
need an annotation only exposed by the private `flatppl._inference.build` in
this version. The CPU check uses JAX to execute and differentiate the compiled
query. No Python process is needed to write the files.

## Translation boundary

[RKPPLFlatPPL.jl](RKPPLFlatPPL.jl) uses RKPPL's binding check and the expanded
draw statements in `plan.draw_source.model`. For BRM these already include
the sampling parameterization, such as standardized group effects. The
binding supplies design matrices and level indices. The sampler layout
supplies dimensions, transforms and names. The exporter translates arithmetic,
broadcasts, matrix products, row scaling, vector concatenation, indexing,
draws and observations. It leaves optimization to FlatPPL.

For example, RKPPL's restricted zero-centered normal has half its original
mass. A FlatPPL draw requires a probability measure. The exporter generates
a normalized positive draw and subtracts `log(2)` per scalar from the final
log density to retain RK's constant. Exponential and Gamma use a scale in
RKPPL and a rate in FlatPPL. The coordinate map keeps Julia's column-major
order explicit.

The prototype targets finite, numeric data, scalar through matrix parameters,
identity and positive transforms, and two- or three-dimensional LKJ correlation
factors. Tested responses include Gaussian, Bernoulli, binomial, Poisson,
Student t, lognormal and Gamma. Broadcasting is limited to scalars and equal
shapes, with an explicit rule for row scaling. There is no general Julia call
translator, scan or ragged plate support. This code uses internal RKPPL
structures. Validate new models and dependency upgrades against native RK.
Agreement at the tested points says nothing about extreme tails. In
particular, mapping a logit to a probability can round to zero or one.

## Reproduce the checks

The numerical runs used Julia 1.10.12 with BRM `684a6211`, RK `8f616d07134c`,
RKPPL `8ca4519cdfc7` (0.2.118) and Enzyme 0.13.228. The test resolver in this
checkout uses the same RK and RKPPL pins. The FlatPPL builds used Rust 1.100.1
and Python 3.12 on Linux x86-64, with JAX and jaxlib 0.12.0.1 and enzyme-ad
0.0.15+flatppl.23. The following commands start in the BRM repository root.

```sh
julia --startup-file=no --project=test test/setup_env.jl
scratch=$(mktemp -d)
git clone https://github.com/flatppl/flatppl-rust "$scratch/rust"
git -C "$scratch/rust" checkout --detach b612d635e3f959e597957533e6338197ae93cf57
(cd "$scratch/rust" && cargo build --locked -p flatppl-cli --no-default-features --features infer --bin flatppl)
export FLATPPL="$scratch/rust/target/debug/flatppl"

git clone https://github.com/flatppl/flatppl-python "$scratch/python"
git -C "$scratch/python" checkout --detach 548ace310ad1384c7b98f30c8f2d0b861ec7c308
uv venv --python 3.12 "$scratch/venv"
uv pip install --python "$scratch/venv/bin/python" "$scratch/python" 'jax==0.12.0.1' 'jaxlib==0.12.0.1'

export JULIA_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 JAX_PLATFORMS=cpu
study=research/flatppl
julia --project=test "$study/checks.jl" "$FLATPPL"
julia --project=test "$study/export.jl" "$scratch/bundles" "$FLATPPL"
julia --project=test "$study/coverage.jl" "$scratch/corpus" "$FLATPPL"
julia --project=test "$study/references.jl" "$scratch/refs"
julia --project=test "$study/references.jl" "$scratch/refs" --corpus basic_fused_gaussian transformed_grouped shared_id_distributional multi_membership frozen_replay
for group in bundles corpus; do
    "$scratch/venv/bin/python" "$study/verify.py" "$scratch/$group" "$scratch/refs"
done
```

## Results and coverage

The [per-case results](results.tsv) cover 19 saved programs, including 18
BRM cases and one direct RKPPL model. At three unconstrained positions per
case the largest absolute differences from native RK were 2.28e-13 in log
density and 5.69e-14 over 1,134 gradient components (rounded up). The native
references use Enzyme. Four sets of reference vectors from the earlier
experiment were reused with identical declarations, data, positions and
package pins. Each comparison loads a relocated copy and checks that editing
any one of the source, data and map files is detected.

The first 14 programs are the 13 BRM fixtures in [examples.jl](examples.jl)
and the direct RKPPL model. These cases include a row permutation, two
observed responses, predicted residual scale and a varying slope in two
different likelihood families.

For a separate coverage check we used every declaration in the existing
[14-case corpus](../../test/stanblocks_preservation_corpus.jl). Only its BRM
declarations and data are used. Two failed at RK binding. Of the 12 that
bound, five exported and passed all numerical checks. The corpus deliberately
exercises difficult constructs, so this ratio cannot estimate the fraction of
all BRM models that work.

| Stage | Cases | Outcome |
| --- | ---: | --- |
| RK binding | 2 | The backend refused categorical random slopes and a standalone horseshoe prior. |
| Translation | 7 | The first gaps were a bounded transform for R2D2, a captured Hilbert-space Gaussian process helper, weights, interval censoring, a joint multivariate response, ordered thresholds and indexed observations in a ragged plate. |
| Numerical comparison | 5 | Basic Gaussian, transformed predictors with a varying slope, shared group effects across two responses, multiple group membership and frozen preprocessing on new data all passed. |

The last case uses `reprocess` on new rows, reusing the original preprocessing
without fitting again. These checks cover model emission and evaluation.
They do not measure sampler speed or provide a native FlatPPL runtime.

# Documentation

The site is built from the current package with Documenter and VitePress. Model
views and AlgebraOfVega specifications execute during the build; posterior
summaries come from deliberate, cached research runs. CI never samples.
The hosted build runs current stable Julia: every official 1.10.x miscompiles the prior
constructor binding of the RK backend (JuliaLang/julia#52644), which the fleet
hosts avoid with a patched build. The workflow develops the public package/test
pins together, with any docs-specific overrides in `[docs_pins]`. It removes
the active docs project's URL sources before developing their exact local
checkouts, as required by Pkg 1.11 and later.

`make.jl` copies the theme files our documentation sites share from the pinned
packages on each build: the figure script from DocsFits, the tabs that compare the
back ends from HTMXObjects, and the plotting runtime from AlgebraOfVega. Git ignores
the copies. DocumenterVitepress supplies the version picker itself.

Generated downloads enter `build/public/` after
Documenter's examples expand and before VitePress renders. Normal rendering
then builds each version base and its `siteinfo.js`; a separate call to
`DocumenterVitepress.build_docs` would bypass that version setup.
DocumenterVitepress owns version metadata: standalone output uses its generated
`siteinfo.js` and omits the version catalogue; deployment writes the real
`versions.js` at the deployment root. Do not add local metadata stubs.
The built-in math plugin's exact Git backend is also declared in
`package.json`, so the paired npm 12 runtime can install it with
[`allow-git=root`](https://docs.npmjs.com/cli/using-npm/config/#allow-git).

| Part | Page | Purpose |
|:--|:--|:--|
| Start | `index.md` | Install the environment, inspect a hierarchical regression and read its fit. |
| Guides | `model-syntax.md` | Declare responses, predictors, groups and reusable components. |
| Guides | `terms-and-priors.md` | Set term structure and priors. |
| Guides | `response-families.md` | Choose families and express truncation, censoring and weights. |
| Guides | `space-time-fields.md` | Choose Gaussian-process and structured spatial or temporal terms. |
| Guides | `backends.md` | Select Julia, Stan or JAX execution and inspect generated models. |
| Guides | `adaptive-centering.md` | Choose and interpret hierarchical parameterizations. |
| Examples | `warfarin.md` | Fit sequential and joint pharmacokinetic/pharmacodynamic models. |
| Examples | `wastewater.md` | Infer transmission from wastewater with a renewal model. |
| Examples | `renewal.md` | Combine infection renewal and reporting delays. |
| Examples | `state-space.md` | Connect continuous latent dynamics with discrete observations. |
| Examples | `seal-ipm.md` | Connect eight observation streams to a population process and inspect a fitted synthetic example with convergence diagnostics. |
| Examples | `monster.md` | Fit a whole-body pharmacokinetic model and inspect convergence and predictive checks. |
| Examples | `jax.md` | Export a hierarchical regression and compare Julia and NumPyro fits. |
| Examples | `variational-inference.md` | Fit streaming and batch variational approximations. |
| Examples | `filtering.md` | Compare sequential posterior updates and full-data sampling. |
| Examples | `spatial-fields.md` | Map a space-time field from station measurements. |
| Reference | `api.md` | Find public functions and types by task. |
| Reference | `terms-reference.md` | Look up formula terms and their arguments. |

Research history, fit settings and reproduction commands live in `research/` or
`bench/`, linked from each example's Reproduce footer. Fit directories contain
small TSV summaries and a receipt; raw draws and rendered figures stay outside
git. The build reads missing results as errors.

The figure runtime is copied from the pinned AlgebraOfVega package to the build
output. No compiled JavaScript, Vega runtime or rendered plot is committed.
Light and dark desktop renders are part of documentation review.

The table and figure helpers live in `docs/backend_comparisons.jl`. Quantity
tables use `quantity, unit, description, median, q025, q975, rhat, ess_bulk,
ess_tail`, with one fit per directory.

Every model comparison has the same five tabs: BRM authoring, StanBlocks model,
RKPPL model, Stan source and JAX module. The comparison dialog initially selects
BRM, StanBlocks and RKPPL. The build emits each backend view from the displayed
model; unavailable backends keep their tab and show the emission diagnostic.

After changing the theme or comparison layout, run
`python docs/check_heading_links.py <URL-of-model-syntax.html>` with Playwright
and Chromium against a served build. It checks direct links and outline clicks
after the tabs appear at both desktop widths in light and dark mode.

## Landing notes

The Warfarin page draws its five figures at build time from the committed
fit tables (`research/warfarin/figures.jl`). The Monster page also includes
its cached fit, convergence diagnostics and posterior predictive figure
(`research/monster/figures.jl`). Its run kept three of four chains, with no
divergences; eight population parameters have R-hat above 1.1. The page states
that limitation alongside the predictive checks.

The grey-seal example follows the corrected density-dependence equations of
Vanko et al. (2026). It includes a deterministic response curve and posterior predictive aerial
counts from four admitted chains. The 6,000-draw run has one divergence;
maximum R-hat is 1.009 and minimum bulk/tail ESS is 814/995. The page keeps
these diagnostics visible and identifies the data as synthetic. The earlier
rejected tables remain archived. No sampling runs during the build.

The rework removes the feature atlas, slide deck and live gallery, with their
compiled deck files and the deck renderer that depended on the retired atlas.
Their subjects are taught in the task guides and worked
examples. Rendered plot files and serialized posterior draws are removed from
the documentation and research trees; scripts retain the regeneration path.

`research/irregular_read_gmrf` is removed because its acceptance experiments
required a private uploaded dataset and were not reproducible from public or
synthetic inputs. The historical material remains in the private archive; this
public repository no longer carries its pointer or dependent scripts.
Research scripts use repository-relative output directories in place of local
worktree and scratch paths. Public receipts describe the machine generically.

Historical receipts retain their numeric results and source hashes; machine-local
paths are normalized and raw render logs are omitted from the public tree.

Large generated inventory tables and compressed draw tables are also untracked;
small summary tables remain for fitted examples and research reference.
Obsolete case-study page generators and the `research/automatic_total_docs`
render fixture are removed, so research commands cannot recreate retired site
pages or copy rendered PNGs back into the documentation.

The paired-field and station-series test fixtures retain the author's own
model structures and synthetic data at the package owner's direction.

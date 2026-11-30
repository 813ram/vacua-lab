# Conjecture search for de Sitter compactifications

A runnable research pipeline for proposing a mathematical condition, constructing an example selected by that condition, and testing the prediction at successive orders. The bundle includes real compactification data, a numerical flux solver, a symbolic rule search, and an optional local language-model agent. Python 3.10 or later runs the study using the standard library. All numerical results below come from included runs.

## Start with the inverse search

From the directory containing this README, run

```sh
python3 -m ds_search inverse --out my-inverse.json
python3 -m ds_search study --out my-study.json
python3 -m unittest discover -s tests -v
```

The first command takes a target interval for `w0_abs` and a tolerance for an extra correction from [the research specification](models/inverse_quintic.json). It returns the chosen geometry and phase, every checked integer flux assignment, predictions recorded before the solve, the potential and mass checks, counterexamples, and the IDs eligible for the next calculation. The second command also runs the data audits, prediction baselines and reduced-EFT experiment. [Completed inverse search](results/inverse_search.json) · [Completed study](results/study.json)

### A worked construction

On the mirror quintic with \((h^{1,1},h^{2,1})=(101,1)\), the search found an imaginary complex-structure coordinate \(z_*\) where the NS flux period vanishes in a first-degree instanton approximation. At a common RR/NS period zero the F-terms give \(S_*=(F\cdot\Pi')/(H\cdot\Pi')\). Nearby, stationarity cancels the linear displacement of the superpotential, motivating the predictor \(|W_0|\simeq |F\cdot\Pi(z_*)|\). Here the dot denotes the specified electric/magnetic contraction and the period gauge is \(X^0=1\).

For \(F=(-68,33,0,-6)\) and \(H=(0,3,-2,0)\), the predictor gave **0.0827594**. Solving both complex F-term equations through degree three yielded **0.0828017**, with \(g_s=0.195876\) and covering-space flux charge 154. The solve starts at twelve prescribed points. It requires agreement in both \(z\) and \(S\) to identify the forecast branch. The period and coupling conventions are in the [model guide](models/README.md).

The radial calculation uses an actual triangulation and an interior Kähler ray of this same geometry. Its cubic intersection is 153,349,175. The selected divisor has \(\kappa_{Drr}=9\). These determine its action along the ray. The example assumes a nonperturbative prefactor of one, a condensing sector with dual Coxeter number six, and a prescribed uplift. Its absolute uplift coefficient is fixed before the higher-accuracy flux solve. These source inputs still need a microscopic realization. [Ray, intersection tensor and cone data](data/mirror_quintic_ray.json)

The default search enumerated **126 integer pairs**, constructed **12**, and retained **6**. Each retained pair met the specified \(0.04\le |W_0|\le0.12\) and \(g_s\le0.5\) cuts. An interval calculation enclosed a positive radial/axionic minimum throughout the interpolation from the tree potential to the first-order BBHL potential. It also checked the chosen extra \(C/\tau^5\) stress amplitude against a sufficient coefficient bound. Turning on the known fourth-degree period term and recalculating the radial theory preserved all six conditional results.

The 12 pairs were selected for verification, so six out of twelve is a search yield for this batch. The flux-charge ceiling of 600 is a computational choice. A global orientifold tadpole, microscopic gauge and uplift sectors, the remaining 100 Kähler directions, and the ten-dimensional warp profile remain open. The shortest listed toric curve areas for the six cases span approximately 0.77–1.18 in string frame. Kähler-sector worldsheet corrections require particular attention here. Advancing the complex-structure period expansion addresses a different approximation. [Per-model records and open checks](results/inverse_search.json)

## Compactification data and conjectures

| Evidence | Included observations | Question the pipeline can test |
|---|---:|---|
| Kreuzer–Skarke catalog | All 1,561 five-vertex polytopes in the original shard | Which geometry-level conditions hold, and where are periods, phases or source inputs still needed? |
| EKS / JAXVacua flux solutions | 1,280 published solutions, 64 from each of 20 geometries | How accurately do flux summaries predict a computed tree-level observable on unseen geometries? |
| Published candidate dS compactifications | Five main MMNS examples on three base polytopes | Do the charge, intersection and PFV equations reproduce? Which nearby fluxes fail which conditions? |
| Numerically constructed models | Local mirror-quintic flux solutions, torus fluxes and explicitly truncated EFTs | Does a prospective prediction survive a fresh construction and a specified change of order? |

Records carry a family ID, evidence tier, source, measured scalars and structured physical inputs. The published candidate payloads include flux vectors, phase-specific triple intersections on both sides of the mirror, divisor and orientifold data, brane counts, Pfaffians and dual Coxeter numbers. Missing physical measurements are explicit through field coverage. Checksums, source commits, imported conventions and the upstream licenses are in the [data guide](data/README.md).

**Predictive baselines.** A feedforward neural network, ridge regression and a training-median predictor use the same pre-solve inputs and the same held-out geometries. The table gives mean absolute error, averaged equally across six held-out EKS geometries. The EKS \(W_{\rm GI}\) includes the flux-sector Kähler normalization. Coordinate flux norms retain the archived basis convention.

| EKS target | Neural network | Ridge | Median |
|---|---:|---:|---:|
| Normalized superpotential magnitude \(W_{\rm GI}\) | 1.352 | 1.322 | 1.454 |
| Flux-sector \(K_{\rm CS,S}\) | 1.237 | 1.414 | 1.759 |

The five geometries with verified \(g_s\) fall below the six-geometry regression protocol. This flux dataset supplies no comparable full \(V_{\rm tree}\) target. The torus and mirror-quintic solvers independently compute the no-scale flux-sector contribution per unit \(e^{K_{\rm Kähler}}\). [Training and holdout details](results/study.json)

**Conjecture generation.** The discrete search fits thresholds, intervals, products, ratios and conjunctions to a declared endpoint. Sums or differences require commensurate inputs. The selectable local agent revises proposed predicates using training counterexamples. The checker evaluates the frozen rule on separate geometry groups and records uncertainty, baseline performance and false positives and negatives. Known Euler/Hodge combinations, exact label encodings and redundant rank proxies are filtered in supervised discovery. Domain-specific downstream measurements can also be excluded explicitly.

Two contrasting empirical results are worth inspecting. On 761 oriented representatives of coarse mirror-paired simplex signatures, the held-out Spearman association between \(h^{1,1}\) and the lattice index of the vertices was −0.784 across 253 signatures. Its scope is this orientation and shard; known toric Hodge formulas and selection effects remain possible explanations. On the flux sample, an apparent training association between flux-vector sparsity and median \(W_{\rm GI}\) fell to zero on six held-out geometries. The local agent's separate test of \(W_{\rm GI}\le2\) also failed to improve on the flux-charge baseline. All five published dS records share a positive publication label, so the pipeline abstains from learning a physical dS success rate. [Empirical study](results/study.json) · [Local agent's flux conjectures and counterexamples](results/flux_agent.json) · [Batyrev’s toric Hodge construction](https://arxiv.org/abs/alg-geom/9310003)

**A counterexample on a published geometry.** On MMNS Example 4, replacing the reduced K vector with `[-5, 1, -1, 1, -1]` preserves charge 102 and solves the algebraic flatness conditions. An archived effective curve has pairing −1/8 with the reconstructed flat direction, which excludes this proposal in that phase. The original five examples pass the implemented checks. For the original Example 4, the archive and Eq. (4.13) yield K′ = 17/6, while the journal prints 17/5. Both values and their provenance are retained. [Exact checks and source comparison](data/README.md) · [Journal article](https://doi.org/10.1103/PhysRevD.111.086015)

## From corrections to bounds

The order checker calculates a geometry-dependent correction. It uses \(\hat\xi=-\chi\zeta(3)/(2(2\pi)^3g_s^{3/2})\), the actual cubic volume on the chosen ray, the frozen flux-sector normalization and the nonperturbative superpotential. It expands the F-term potential to first order in \(\hat\xi/(2\mathcal V)\), reoptimizes the radial field and axion, checks their masses and the outer radial barrier, and reports how the energy and curvatures shift. For a positive minimum it looks for an interval on which an unknown even, twice-differentiable correction must preserve a local well, given uniform bounds on its size, radial slope and both curvatures. The reported \(C/\tau^q\) bound specializes this result. The microscopic value of \(C\) needs independent calculation. [Derivation and source conventions](models/corrections.md)

The singular-bulk module relates the normalized volume of the putative E3 divisor to the required drop in the warp factor. For the nef and big class \(D=H_1+H_2\) on the bicubic it obtains a lower bound of \(\sqrt[3]{81}\) on every Kähler ray. For \(D=H_1\) it constructs an anisotropic family with divisor volume approaching zero after volume normalization. A physical sign verdict requires independent matching and localized warp-profile bounds. The twelve bundled scenarios supply neither a physical negative witness nor a verification of the instanton's zero modes. [Class inequality, assumptions and counterexample](models/bulk_classes.md)

A second experiment learns corrections phenomenologically. With uplift power 3 and correction power 4.5, symbolic search selected \(1.05\le r_{\rm uplift}+r_{\rm corr}\le3.0\), with both contributions measured in units of the reference AdS energy magnitude. On 120 continuous draws within the declared parameter box, it found all 26 positive wells and flagged six additional points. Balanced accuracy was **0.968**, compared with **0.537** for the fitted small-\(|W_0|\) baseline and **0.590** for positivity at the original AdS radius. The 1,440 nominal grid points give 360 distinct normalized profiles. Validation holds out entire \(|W_0|/A\) groups. This finite-order, one-modulus test supplies a falsifiable EFT conjecture. Its transfer to full compactifications is open. [Recorded agent and symbolic search](results/local_agent.json)

![A held-out test of the learned correction window, showing measured wells and counterexamples](results/reduced_wells.png)

## Run another experiment

These commands use the included datasets and models. The optional agent commands use an installed model served by Ollama on the local machine. The agent returns a restricted numerical predicate. The independent Python checker evaluates it.

```sh
python3 -m ds_search neural --source eks2023 --target w0_abs --features h21 n_flux flux_l1 flux_max_abs flux_nonzero_fraction
python3 -m ds_search agent-discover --source eks2023 --target w0_abs --at-most 2 --features h21 n_flux flux_l1 flux_max_abs flux_nonzero_fraction --baseline n_flux --ollama gemma3:4b --out my-flux-agent.json
python3 -m ds_search experiment --ollama gemma3:4b --out my-eft-agent.json
python3 -m ds_search inverse --ollama gemma3:4b --out my-inverse-agent.json
python3 -m ds_search model models/correction_orders.json --out my-order-checks.json
python3 -m ds_search model models/bulk_classes.json --out my-bulk-checks.json
python3 -m ds_search construct queries/ks_simplex.json --out my-flux-grid.json
python3 -m ds_search project queries/correction_followup.json --out my-followups.json
```

The inverse agent can use earlier verified flux cases to prioritize a new batch. The report records its proposed predicates and their support in the remaining pool. In the saved inverse run, the local model selected the supported cut `f_e0 <= -68`, which covered 84 of the 120 remaining pairs. The independent physics priorities already favored the same second batch. This run therefore gives no measured gain from the agent for flux selection. Every accepted or rejected flux assignment retains its physical inputs. The saved runs used local Gemma 3 4B. Deterministic search runs without a language model. [Agent-guided construction log](results/inverse_agent.json)

For more KS data, use `screen --input v06.gz --palp queries/ks_simplex.json` with your local shard or adapt the query to its vertex count. Screening and conversion read one polytope at a time. Statistical fitting uses the selected cohort in memory. A sparse tensor or period model applies only in its declared phase and basis. The projector preserves missing measurements as follow-up work. In the example one-modulus search, five geometries need geometry-specific EFT inputs to test the requested bound. A caller can attach a sourced `payload.one_modulus_eft` with a matching `geometry_id`, `source` and an EFT `parameters` object to compute that conditional diagnostic.

To use a new X, supply canonical JSONL or convert a tabular export with `convert input.csv --mapping mapping.json --out cohort.jsonl.gz`. Declare an explicit endpoint, a source convention and a family ID shared by related models. Use `discover` for a binary outcome, `relations` for exploratory rank associations, and `neural` or `surrogate` for continuous quantities. The Python proposer/checker accepts scalar observables and a group key, so the rule search can be reused for other mathematical model classes. [Import schema and mappings](data/README.md)

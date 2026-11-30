# Evidence and data formats

The bundled sample contains 2,846 records. Each ID refers to one catalog entry, one computed flux solution, or one published candidate. Every record carries a source ID and geometry family. The source selection and checksums are in [manifest.json](manifest.json).

| Source | Tier | Scope | Measurements |
|---|---|---|---|
| `ks4d` | geometry | All 1,561 entries of the five-vertex KS shard | Lattice vertices, lattice point and vertex counts, Hodge pair and Euler characteristic |
| `eks2023` | flux | 64 flux solutions on each of 20 EKS geometries | Integer flux vector, flux charge, normalized superpotential, flux-sector Kähler potential and reported F-term residual components. String coupling provided for 320 two-modulus records |
| `mmns2024` | candidate | The five main examples on three base polytopes from MMNS §5 | Conifold PFV flux data, EFT observables, stabilized phases and orientifold data |

## Kreuzer–Skarke polytopes

`v05.gz` is the original compressed PALP ASCII file. Each record contains one reflexive 4-polytope in the M lattice. The column vectors in the PALP block become lists of four integers in `payload.vertices`. `m_points`, `m_vertices`, `n_points` and `n_vertices` refer to the printed M/N-lattice counts. `h11` and `h21` use the source orientation. The identity χ = 2(h¹¹ − h²¹) is checked on import. Only 716 distinct ordered Hodge pairs occur in this slice. Each unlabelled polytope can admit many triangulations, orientifolds, and flux choices. The archive contains 473,800,776 4-polytopes across 30 shards. [KS archive](https://hep.itp.tuwien.ac.at/~kreuzer/CY/CYcy.html) · [ASCII shards](https://quark.itp.tuwien.ac.at/~kreuzer/V/)

### A Kähler ray on the mirror quintic

`mirror_quintic_ray.json` is derived geometry for catalog row `ks4d:v05:3`, with (h¹¹,h²¹) = (101,1). We took the polar of the printed Newton polytope, built a fine, regular, star triangulation using CYTools 1.4.12, and computed a primitive integral interior vector t of its toric Kähler cone. All stored Mori-generator pairings are strictly positive. At unit scale they range from 2 to 1,058. Contraction gives κ(t,t,t) = 153,349,175 and hence the classical volume along J = s t is 153,349,175 s³/6 for real s > 0. This construction specifies a toric phase and one radial trajectory. It supplies no orientifold or stabilization of the transverse Kähler directions.

The record preserves all ordered polar lattice points, triangulation point labels, 520 maximal simplices, divisor basis, sparse intersection numbers, integral coefficients of t and sparse toric cone inequalities. Rebuild the polytope with point labels equal to its zero-based row positions. Call `triangulate(points=triangulation_point_labels, simplices=maximal_simplices)`, then `get_cy()` and `set_divisor_basis(divisor_basis)`. This fixes the phase even if a triangulation backend chooses a different default in a later release. [CYTools triangulations](https://cy.tools/documentation/triangulation/) · [Hypersurface geometry](https://cy.tools/documentation/calabiyau/)

## EKS flux vacua

`jax_flux.jsonl.gz` contains solutions from Ebelt, Krippendorf and Schachner’s ISD-biased scan of large-complex-structure patches. Each geometry contributes equal weight in this extract. We used `file_0.p` except for two geometries where it contained fewer than 64 entries. All source paths, selected shard sizes, checksums and the deterministic hash selection rule appear in the manifest. Sampling from a single shard per geometry can retain shard-level selection effects. See §2 of the original study for priors and tadpole cutoffs. The sample inherits the authors’ solver and conventions. [Paper](https://arxiv.org/abs/2307.15749) · [Pinned data release and notebook](https://github.com/ml4physics/JAXvacua/tree/7caa31fc44e0c6fd81370ece1212944eec461202/2307.15749_W0)

- `w0_abs` is the stored `WGI`. On every included row, it agrees with √(2/π) exp(KP/2) |Re(W) + i Im(W)|. `k_flux_sector` is the stored `KP` from the axiodilaton/complex-structure sector. Both depend on the solved moduli. The raw complex superpotential is a [real, imaginary] pair in `payload.w_flux`.
- In the source ordering, partition the integer `payload.flux_vector` into four equal blocks A,B,C,D of length h²¹+1. The stored `NFlux` equals A·D − B·C for each exported row. `flux_l1`, `flux_max_abs`, and `flux_nonzero_fraction` describe coefficients in the authors’ chosen basis. These features can change under a symplectic change of basis. `payload.flux_basis` identifies the model convention.
- The selected shards store only columns for z1, z2 and tau, including shards with more than two moduli. Two higher-dimensional shards have negative entries throughout their column labelled Im(tau). We retain the higher-dimensional column pair as `payload.source_tau_columns` for auditing. The fractional coupling `g_s = 1/Im(tau)` is supplied for the two-modulus cohort, where all included imaginary parts are positive. `z_prefix` contains the two complex coordinate pairs exactly as labelled in the export. Its coordinate values alone do not measure distance to the boundary of the mirror Kähler cone.
- The integer coordinates and flux charge can be used before solving for the moduli. Superpotential, coupling, Kähler potential, moduli and residuals are post-solve measurements. The dataset supplies no uplift or dS outcome on these rows. The arXiv source reports N-flux dependence of the distribution width of W₀, which matters when interpreting exploratory patterns.

## MMNS published candidates

`published_candidates.jsonl` contains the five representative uplifted minima from Table 2 of McAllister, Moritz, Nally and Schachner. Numerical scalars use the authors’ pinned data release. Each record carries `published_candidate=1`, meaning that the authors reported a positive-energy local minimum of their leading-order EFT. Higher corrections and orientifold flux quantization remain open. The three examples on the (150,8) geometry share a polytope. The two examples with (93,5) use different polytopes. No matched failed-uplift cohort is included. [Paper §5](https://arxiv.org/html/2406.13751v2#S5) · [Pinned data and original validation notebooks](https://github.com/AndreasSchachner/kklt_de_sitter_vacua/tree/83c2eb2e24fddad696424cf851fb130c67321ffa)

The candidate payload preserves the authors’ reduced `m_flux`, `k_flux` and exact p as `p_numerators` divided by `p_denominator`. All obey −M·K = 4+h¹¹+h²¹ and K·p = 0 in this specific one-antibrane class. Example 3 uses M₆ = −10 from the machine-readable authors’ data. The full symplectic F and H vectors require the construction in §3.2. The Hodge numbers refer to compactification X. `vertices` are the vertices of its Newton polytope Δ (the fan polytope of the mirror). `fan_points` and `fan_dual_points` retain the authors’ ordered point configurations. The triangulation uses their heights on the supported triangulation points, whose enumeration follows the companion notebook. The heights of the dS phase can differ from its AdS precursor. Match phases and bases when attaching intersection tensors. Labels such as `poly_id` are local to this publication.

`v_ds_planck4` and `v_ads_planck4` are potential energies in Mₚₗ⁴, at the uplifted and precursor points respectively. `volume_einstein_ds` is the authors’ corrected Einstein-frame CY volume at the uplifted point. `m_lightest_over_h` takes the minimum reported mass/H across both sets of masses in the archive. Values use full archived numerical precision, which can differ slightly from rounded values printed in the main text. The dS `w0_abs` is the absolute value reported in the authors’ normalization at the uplifted point. `smallest_potent_curve_volume` is the authors’ reported diagnostic for the shortest potent curve. Each O7 divisor hosts four D7-branes in this class. The `o3_intersections`, `o7_divisors`, `dual_coxeter_numbers` and `pfaffians` arrays retain divisor conventions. §5 excludes the listed conifold-intersecting divisor when evaluating the nonperturbative superpotential. The archive’s PFVs and Kähler data include Euclidean D3-instanton and SO(8) gaugino-condensate contributions. [EFT definitions and conventions](https://arxiv.org/html/2406.13751v2#S2)

### Triple intersections on the published phases

`payload.triple_intersections_ds` holds the nonzero κᵢⱼₖ on the uplifted CY phase as sorted [i,j,k,value] entries with i ≤ j ≤ k, in the **zero-based positions** of the released `divisor_basis`. The divisor labels stored in that basis retain the authors’ indexing. Symmetry supplies all permutations. `classical_volume_einstein_ds` is the tree-level cubic volume on the published uplifted Kähler parameters. This is a geometric evaluation on the reported point, independent of the corrected volume also supplied.

We recomputed the tensors with CYTools 1.4.12 using the released full point order and dS heights. For each example we checked that the first N points are exactly the non-facet-interior triangulation configuration, with N the number of heights, verified fine star triangulation and set the authors’ divisor basis. The following shows the extraction for one canonical candidate row. The five tensors contain 1,260, 1,261, 1,273, 842 and 834 nonzero sorted triples, respectively. Contracting with the released Kähler parameters gives the first example’s string-frame tree-level volume 614.8339985, compared to 614.834 in Eq. 5.14. [MMNS Eq. 5.14](https://arxiv.org/html/2406.13751v2#S5.SS1) · [CYTools intersection-number conventions](https://cy.tools/documentation/calabiyau/)

```python
from cytools import Polytope

data = row["payload"]
points = data["fan_points"]
heights = data["heights_ds"]
poly = Polytope(points, labels=list(range(len(points))))
cy = poly.triangulate(points=list(range(len(heights))), heights=heights).get_cy()
cy.set_divisor_basis(data["divisor_basis"])
kappa = cy.intersection_numbers(in_basis=True, format="dok")
```

The separate `mirror_triple_intersections_pfv` tensor refers to the mirror phase and its conifold-adapted flux basis. Start with the `fan_dual_points` and the archived `mirror_heights`, use `mirror_divisor_basis_before_transform`, and apply the supplied `basis_transformation` to **each** tensor index as in the authors’ validation code. For all five examples the resulting integer tensor obeys the bulk relation Kα = κₐᵦα Mᵃ pᵝ exactly. `k_prime_rational` stores the paper’s Table 2 value. `k_prime_from_mirror` stores the independently contracted conifold component κ₀ᵦγ Mᵝpᵞ − K₀. These agree for Examples 1, 2, 3 and 5. For Example 4, Table II and Eq. (5.50) of the journal article both report 17/5. Eqs. (5.47–49) and the pinned archive agree on M, K and p. The authors’ basis transformation maps the archived conifold curve (0,0,0,1,−1) to q = (1,0,0,0,0), with q·M = 20. Direct integer contraction gives 48κMp = (−104,−48,0,48,−48), so κMp − K = (17/6,0,0,0,0). Independently, 48p is integral, so Eq. (4.13) in this integral basis requires 48K′ to be integral. The value 17/5 fails this check. This comparison uses the classical projected flux relation in Eq. (4.13). The instanton-dependent throat charge in Eq. (3.10) is a different quantity. The numerical discrepancy alone cannot determine stability of the reported uplifted minimum. [Journal article, Eqs. (4.13), (5.47–51) and Table II](https://cds.cern.ch/record/2901819/files/Publication.pdf) The bulk-component equalities and the source values are independently testable in the supplied records. [MMNS, Eqs. 3.13–3.17 and 4.13](https://arxiv.org/html/2406.13751v2#S4.SS4) · [Authors’ tensor transformation](https://github.com/AndreasSchachner/kklt_de_sitter_vacua/blob/83c2eb2e24fddad696424cf851fb130c67321ffa/code/validation.py)

### Checking a proposed NS flux vector on a published mirror

`ds_search.mmns.check_pfv(candidate, k_flux=K)` fixes the MMNS geometry and M, reconstructs the bulk matrix Nαβ from the mirror triple intersections, and solves Np = Kbulk in exact rational arithmetic with p¹ = 0. It checks invertibility, nonzero direction, K·p = 0, the orientifold charge equation the evenness condition on Aαb Mᵇ, and the shifted Chern-class congruence M·(c₂ + ncf qcf) = 0 modulo 24. It tests positivity on the finite list of nonconifold effective curves represented in the source mirror GV data. It returns the solved direction, the signed K′, the determinant, and the failed conditions. Omit the optional K to replay the archived flux vector. With the first candidate, the move ΔK = (5,−8,0,0,0,0,0,0) preserves charge 162 but yields K·p = 3232/165. The routine retains that value and rejects the proposal. For Example 4, the proposed K=(−5,1,−1,1,−1) passes charge and flatness but the archived effective class (0,2,2,0,0) gives q·p=−1/8. This directly excludes the move in the specified phase. `mirror_gv_pfv` stores the source mirror GV records as [adapted charges…, integer GV invariant], and `mirror_c2_pfv` is the transformed mirror second Chern class from CYTools. An algebraic pass leaves full cone membership, orientifold flux quantization, instanton-corrected stabilization and uplift to subsequent checks. [MMNS §3.2](https://arxiv.org/html/2406.13751v2#S3.SS2)

## Cross-source normalization and rights

EKS uses the Kähler-invariant magnitude √(2/π) exp(KP/2) |Wflux| at a flux solution. MMNS uses |Wflux| in its period and superpotential convention, evaluated at the uplifted point for its candidate table. The field name `w0_abs` has source-specific meaning. Fit and interpret it within a single source unless both records have been converted to an explicitly matched normalization and solution stage. [EKS, Eq. 1](https://arxiv.org/html/2307.15749v1#S1) · [MMNS, §§2–3](https://arxiv.org/html/2406.13751v2#S3)

The numerical excerpts have been reformatted, sampled and annotated here. Ebelt, Krippendorf and Schachner’s release and McAllister, Moritz, Nally and Schachner’s release each carry the Apache License 2.0. The upstream license texts are included alongside the data. The v05 ASCII shard from the archive maintained by Harald Skarke is unmodified. The archive links its full four-dimensional catalog to the Calabi-Yau Data distribution, which identifies the dataset license as CC BY-SA 4.0 and requests citation of Maximilian Kreuzer and Harald Skarke’s classification. [EKS license](LICENSE-EKS.txt) · [MMNS license](LICENSE-MMNS.txt) · [KS classification](https://arxiv.org/abs/hep-th/0002240) · [KS dataset licensing](https://huggingface.co/datasets/calabi-yau-data/polytopes-4d#dataset-details) · [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/)

## Adding data

`ds_search.data.iter_records(path)` streams JSON Lines with optional gzip. Each canonical row requires `id`, `tier`, `family`, `source` and `observables`. Use globally unique IDs, family IDs shared by related observations, and a stable source ID for a publication or simulation with common conventions. Observables use lowercase snake_case names and finite real scalars. Omit missing values. `payload` accepts JSON arrays and objects for integer vectors, basis definitions, divisor data, tensors, uncertainties and units. Confirm the provenance and conventions before pooling data from multiple sources.

`ds_search.data.iter_ks(path, shard="v06")` streams another local PALP ASCII shard, including its vertices. Shard names plus one-based ordinal IDs retain traceability. Consuming only the first N records validates those records. Finishing the iterator also checks the source count footer when supplied.

`ds_search.data.iter_mapped_csv(path, mapping)` reads scalar export columns and JSON-encoded arrays using an explicit mapping. The example below assumes you have exported a numerical solver’s records with these column names. Use a tab delimiter for TSV. Canonical JSONL can be written as each row arrives.

```python
import json
from ds_search.data import iter_mapped_csv

mapping = {
    "source": "run_april_v2",
    "tier": "flux",
    "id_column": "vacuum_id",
    "family_column": "geometry_id",
    "observables": {"h11": "h11", "h21": "h21", "n_flux": "NFlux", "w0_abs": "WGI"},
    "payload_json": {"flux_vector": "fluxes", "flux_basis": "basis_as_json"},
}
with open("run_april_v2.jsonl", "w", encoding="utf-8") as out:
    for row in iter_mapped_csv("solver_export.csv", mapping):
        out.write(json.dumps(row, allow_nan=False) + "\n")
```

Specify a fixed `family` if the entire export belongs to one geometry. Empty cells become missing keys. A complex number should be a JSON pair of real numbers. For additional geometry data, record the triangulation, orientifold and divisor or period basis alongside triple intersections, flux vectors and wrapped-brane configurations. The native readers use the Python standard library. They accept inert JSON, text and gzip data. The bundled records were converted from pinned author files and can be read without loading pickles.

# Model calculations

The model files supply Cartesian parameter grids or explicit Kähler points. The standard-library function `ds_search.physics.run_model$spec$` returns every attempted assignment, including unsuccessful searches. Use `eft_proposals$spec$` to obtain features before checking an outcome. The fields `reduced_ds` and `flux_sector_pass` describe different experiments. Counts refer to grid assignments in the chosen measure.

## Integral flux on the mirror quintic

`mirror_quintic.json` loads record 3 of the bundled Kreuzer–Skarke shard `v05` and verifies its Newton polytope in the M lattice. Its vertices are the four standard basis vectors and $(-1,-1,-1,-1)$. Its Hodge pair is $(101,1)$. This identifies the resolved mirror-quintic family used by the period model. The calculation takes place in its one-dimensional complex-structure moduli space. A choice of Kähler triangulation, a particular brane configuration and a Kähler minimum are further data. The solver accepts a geometry row through `ds_search.quintic.check_quintic$proposal, geometry$`. It rejects an unrelated polytope even if its Hodge numbers match. [Kreuzer–Skarke database](https://hep.itp.tuwien.ac.at/~kreuzer/CY/CYcy.html) · [mirror-quintic family and orientifold, §2](https://arxiv.org/abs/1605.03974)

With $t$ the special coordinate, use $X=(1,t)$, $F=(2f-tf',f')$ and the cubic polynomial

    f_poly = -5t³/6 - 11t²/4 + 25t/12 - 25i ζ(3)/(2π³).

The instanton term is $-\sum n_k \,\mathrm{Li}_3(e^{2πikt})/(2πi)^3$, expanded through $q^3$, $q=e^{2πit}$. The first three quintic curve counts are 2875, 609250 and 317206375. Multicovers at each retained degree are included. The sign convention gives $-f'''=5+2875q+O(q^2)$. The period basis follows §4.3 of the entropic-principle paper, and the instanton sign follows the negative-cubic prepotential in equations 2.49–2.51 of McAllister et al. [Integral basis](https://arxiv.org/abs/hep-th/0509109) · [prepotential conventions](https://arxiv.org/abs/2406.13751) · [quintic instanton numbers](https://doi.org/10.1016/0550-3213(91)90292-6)

Flux entries have the order $(e_0,e_1,m^0,m^1)$. Write $P_f=e_f X-m_f F$, $W=P_f-SP_h$ and $I=i(\bar X F-X\bar F)>0$. With $K_{S,t}=-\log(2\operatorname{Im} S)-\log I$, solve $D_S W=0$ using $S=\overline{P_f/P_h}$, then solve the remaining complex equation $D_t W=0$ by damped two-real-variable Newton iteration. This branch requires nonzero $P_h$. Each result records $S,t,g_s,W,K_{S,t}$, the residual, the no-scale potential per unit Kähler factor, and the residual when periods are shortened to degree two. That last number measures sensitivity to the last retained term. The instanton tail at higher degree has no certified bound here. The search window is $|\mathrm{Re}\,t|\le1.25$, $1.7\le\mathrm{Im}\,t\le15$. The 12 initial guesses follow the grid ${0,-0.35,0.35}+i{2,3,5,9}$. Convergence to all roots in this window is unverified.

The computed symplectic charge in these conventions is $N=e_f m_h-m_f e_h$. Global tadpole cancellation requires the orientifold contribution, induced seven-brane charge and mobile D3 charge, so each record leaves `tadpole_closes` unknown. The sample includes roots with $g_s>1$, so even a numerically converged root can lie outside weak coupling. Flux equivalences under moduli-space monodromy and dilaton duality have not been removed. Magnitudes of $W$ are specific to the period gauge $X^0=1$.

## Analytic toroidal flux branch

`flux.json` uses the isotropic diagonal sector of the Kachru–Schulz–Trivedi $T^6/\mathbb{Z}_2$ orientifold. In their integral basis the nonzero entries are $a^{ii}=a$, $b_0=b$, $c^0=c$ and $d_{ii}=-d$. The superpotential and partial Kähler potential are

    W = -b - 3a U² - S(c U³ + 3d U)
    K_SU = -log(2 Im S) - 3 log(2 Im U).

For positive $a,b,c,d$, the branch $U=iu, S=is$ solves both F-terms at $u=(bd/ac)^{1/4}, s=au/d$. The code substitutes the solution into both complex F-terms. With 64 ordinary O3-minus planes, the covering-space flux charge is $N=bc+3ad$, and the remaining D3-brane count must satisfy $N/2+N_{D3}=16$. `flux_sector_pass` requires even fluxes, a nonnegative integer $N_{D3}$ and a dimensionless F-term residual below $10^{-11}$. The Kähler sector stays unstabilized. The flux vectors use a diagonal shorthand with each middle entry repeated three times. [Kachru–Schulz–Trivedi, equations 2.6, 3.21 and §8](https://arxiv.org/abs/hep-th/0201028)

## Kähler-modulus experiment

`kklt_reference.json` reproduces the plotted leading four-dimensional example with $W_0=-10^{-4}, A=1, a=0.1, D=3\times10^{-9}$, and includes its $D=0$ counterpart. Use $T=\tau+i\theta$, $K=-3\log(2\tau)$, $W=-|W_0|+A e^{-aT}$ and reduced Planck units. The uplift and additional correction in this implementation are $D/\tau^p+C/\tau^q$. The reference uses $p=3,C=0$. The test substitutes the numerical minimum back into the unexpanded supergravity potential. [KKLT, §III and Figure 2](https://arxiv.org/abs/hep-th/0301240)

`eft.json` varies the positive parameters $a,A,|W_0|$ and two coefficient ratios. The normalization uses the analytic supersymmetric AdS reference $x_0=a\tau_0$ given by $(1+2x_0/3)e^{-x_0}=|W_0|/A$. Let $E=|V_{AdS}|$, $y=\tau/\tau_0$, $u=e^{-x_0(y-1)}$. The scan evaluates the stable axion branch of

    V/E = 3u²/(x₀ y²) + u²/y − (2 + 3/x₀)u cos(aθ)/y² + r/yᵖ + c/yᑫ
    r = D/(E τ₀ᵖ),   c = C/(E τ₀ᑫ).

`uplift_d` can specify $D$ directly in place of `uplift_ratio`. `correction_ratio` supplies $c$. Its power and amplitude are assumed inputs for sensitivity analysis. They have no inferred microscopic coefficient. A change in coefficient triggers a fresh search over $\tau$. The group `shape_block` tracks the exact decimal ratio $|W_0|/A$, which fixes $x_0$. Holding out these groups avoids rescaling copies of the normalized potential appearing in training and testing.

The radial search brackets sign changes of the analytic first derivative using 160 intervals on $0.55\le y\le3$, plus $y=1$, followed by bisection. At the axion minimum $\theta=0$ the mixed derivative vanishes. The kinetic metric yields canonical mass squares $2\tau^2 V_{ii}/3$. A positive result requires a positive-energy radial minimum, positive radial and axion masses, and a resolved larger-$\tau$ maximum above the minimum. The single-modulus example has no other scalar directions. A zero means the numerical scan found no such well. Finite resolution can miss a narrow minimum–maximum pair close to annihilation, and roots outside the window remain untested. Marginal roots have an unknown result. The example grid represents one EFT ansatz across related parameters.

### Sufficient bound for an additional correction

At every positive well the code bounds another displacement $\delta c/y^q$ for the same assumed power $q$. It chooses a small interval $[l,r]$ around the well, checks that the negative gradient points inward at both endpoints, and lower-bounds the unperturbed $V/E$ and its curvature throughout the interval. Each term has the form $s e^{-k(y-1)}y^{-p}$. Its magnitude and the magnitude of its second derivative decrease on the interval. Summing the appropriate endpoint bounds on each of 16 subintervals gives conservative lower bounds for the full signed sums. For each subinterval beginning at $l_i$, the constraints on $|\delta c|$ are

    |δc| < min(V/E) lᵢᑫ
    |δc| < min((V/E)'') lᵢ^(q+2) / [q(q+1)].

At the two exterior endpoints require in addition that $q|\delta c|y^{-q-1}<|(V/E)'|$. The smallest positive bound ensures a positive, radially convex interior minimum under this particular correction. The axion curvature stays positive. The reported numerical bound uses ordinary floating-point arithmetic and is sufficient, often conservative. A zero gives no lower bound on the admissible displacement. Untested functional forms, extra fields and microscopic coefficients may change the result.

## Conditional singular-bulk diagnostic

`bulk.json` evaluates the Gao–Hebecker–Junghans scaling for a single positive Kähler generator, a Euclidean D3 instanton and one Klebanov–Strassler throat. Fix the auxiliary unwarped volume to one. For intersection number $\kappa$ and divisor $nD$, the area of the divisor in the auxiliary metric is $\widetilde V_\Sigma=n\kappa(6/\kappa)^{2/3}/2$. Their uplift matching gives $\langle h\rangle_\Sigma\simeq2N/(3\widetilde V_\Sigma M^2)$, with $N=MK$. Comparing the estimated bulk variation $g_s N$ to this mean gives a ratio $3g_sM^2\widetilde V_\Sigma/2$. The ratio therefore grows as $\kappa^{1/3}$ with the other assumptions fixed. This is the published scaling specialized to the supplied class. The sign and extent of a singular region require localized sources and a warped solution. All diagnostic records leave that conclusion undetermined. [Gao, Hebecker and Junghans, §3.1, equations 3.2–3.7](https://arxiv.org/abs/2009.03914)

## Classical CY geometry and branes

`quintic_tree.json` evaluates the ordinary smooth quintic in projective four-space, KS entry `ks4d:v05:4`, in the hyperplane basis H. Intersecting the degree-five hypersurface with three hyperplanes gives H³ = 5. The document supplies the actual M-lattice vertices for the geometry join. Its sign involution fixes a hyperplane surface of Euler number 55 and an O3 point. Four D7-branes on the O7 divisor and their images give a quotient D3 budget of (55 + 1)/4 = 14 in the local configuration. The example assigns zero bulk three-form flux, 14 mobile D3s and zero anti-D3s against that budget. Its two Kähler points are illustrative inputs. The mirror-quintic flux example uses the polar geometry in the preceding catalog record. [Carta, Moritz and Westphal, quintic example in §3.6.1](https://arxiv.org/abs/2003.04902)

Use `ds_search.tree.tree_point(geometry, point, branes)` to supply a different phase. Supply a basis and the complete sparse symmetric tensor of intersection numbers. Each row is `[i,j,k,value]` with one-based indices, each unordered triple listed once and absent entries set to zero. The code uses Einstein-frame periods t in that basis to contract κ(t,t,t)/6 for the volume and κᵢ(t,t)/2 for each basis divisor. Mori generators are vectors pairing with t to give curve areas. An area at or below zero rules out the open Kähler cone. Positive areas establish membership when the input declares that the generators describe the full Mori cone of the phase. Extra inputs `g_s` and `k_cs` give the combined classical Kähler potential.

    K_tree = K_cs − log(2/g_s) − 2 log(volume_E).

The D7 charge test uses each stack's divisor, image and multiplicity and compares their total class with eight times the O7 class. The D3 check compares mobile branes minus antibranes plus half the covering flux charge to the supplied net quotient budget. Curvature and worldvolume-flux charges need to be reflected in that budget. Optional E3 probes evaluate the real action 2π τ_D, and gaugino probes use 2π τ_D / h∨ for the specified dual Coxeter number. The quintic surface has deformation modes, and these action probes establish neither an isolated O(1) instanton nor pure gauge dynamics. The record keeps existence of a nonperturbative term unknown. [Classical and nonperturbative terms, §§2–3](https://arxiv.org/abs/2406.13751)

### Degree-four challenge for promoted flux assignments

The mirror-quintic flux solver accepts `order: 4` to add the next known Fourier term in the periods. The quartic curve count is 242467530000. Including the lower-degree multicovers gives the Yukawa coefficient d₄ = n₁ + 8 n₂ + 64 n₄. [Candelas, de la Ossa, Green and Parkes, Table 1](https://doi.org/10.1016/0550-3213(91)90292-6) · [Givental's mirror-formula verification](https://math.berkeley.edu/~giventh/papers/arn.pdf)

`compare_period_order(proposal, geom, reference_solution)` checks the cubic-truncation residual for the supplied flux and refines the cubic root. It then continues that root while turning on one quarter of the fourth Fourier term per step. Every step requires residual below 4 × 10⁻¹⁴ in the flux-scaled norm, total displacement |Δz| ≤ 0.01 and |ΔS|/Im(S₀) ≤ 0.01 from the supplied reference. A failed step yields an unresolved result. A matched result includes Δ|W₀|, Δgₛ and ΔK_CS,S, the refined cubic root and the quartic root. Comparable displacements below numerical resolution can round to zero. The continuation is a local numerical branch check. Terms beyond fourth order and Kähler-side worldsheet instantons remain separate outstanding calculations.

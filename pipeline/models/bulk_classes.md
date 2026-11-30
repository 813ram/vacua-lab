# Singular-bulk test on a divisor class

The calculation produces a threshold on the warp-factor drop between a wrapped divisor and a bulk region. Intersection theory bounds the geometric part of this threshold across an entire Kähler chamber. A sign conclusion also requires independent information about the matching and the spatial distribution of charge. The bundled calculation supplies the intersection data and leaves the warp profile unknown.

## Dependence on the Kähler ray

Let $J=t^i H_i$ be a Kähler class in a smooth projective threefold phase, $D=d^i H_i$ an integral effective divisor and $V=J^3/6$. Fix the unwarped reference metric to have volume one. A calibrated holomorphic representative has normalized divisor volume

$$
\nu_D(J)=\frac{D\cdot J^2}{2V^{2/3}}.
$$

The same expression gives a lower bound for a homologous representative by calibration. When $D$ is nef and big, Khovanskii–Teissier gives $(D\cdot J^2)^3\ge D^3(J^3)^2$. Thus every Kähler ray in the phase satisfies

$$
\nu_D(J)^3\ge \tfrac92 D^3.
$$

The bound is attained when the Kähler ray is proportional to an ample $D$. The program checks nef pairings when a complete Mori cone is supplied. A documented geometric nefness argument can also supply that premise. A negative pairing with a supplied effective curve invalidates it. [Fu and Xiao, Khovanskii–Teissier proportionality](https://arxiv.org/abs/1410.4878)

## From volume to a sign test

Use the leading single-throat E3 matching formula with $N=MK>0$. Denote its positive multiplicative factor by $C$, so that the physical hypothesis is $\langle h\rangle_D\le C_+\,2N/(3M^2\nu_D)$ for some supplied upper bound $C_+$. The leading estimate alone supplies no rigorous $C_+$. The relations assume the regime of E3-dominated stabilization with the stated uplift and neglect relevant higher corrections and worldvolume flux. An effective divisor class does not by itself establish an instanton contribution. [Gao, Hebecker and Junghans, equations 3.2–3.6](https://arxiv.org/abs/2009.03914)

Write $h=h_*+g_s N u$. The shape $u$ solves the normalized Poisson equation with the full signed source distribution and the actual metric. The constant shift cancels in the drop between divisor and bulk-cell averages. For a bulk cell $B$ of positive measure away from source cores, define $\Delta_B=\langle u\rangle_D-\langle u\rangle_B$. If the supplied bounds imply

$$
\Delta_B > \frac{2C_+}{3g_s M^2\nu_D},
$$

then $\langle h\rangle_B<0$, hence $h<0$ somewhere in that cell. Substituting the class-uniform lower bound for $\nu_D$ yields a more conservative sufficient threshold that works on every Kähler ray for which the *physical* drop and matching hypotheses hold. Those inputs can change with the ray, fluxes and source locations. Failure of this strict test leaves the sign undetermined. A negative cell average alone gives no lower bound on the volume fraction of the negative region.

## Worked classes and counterfactuals

The ordinary quintic has $H^3=5$, so replacing a hyperplane probe by $2H$ doubles its normalized volume and halves the required drop at fixed matching and flux data. This is a comparison of class volumes. Any physical change of instanton zero modes, prefactors or charge distribution would also enter a new sign test. [Quintic orientifold geometry](https://arxiv.org/abs/2003.04902)

On the smooth bicubic in $\mathbf P^2\times\mathbf P^2$, $H_1^2 H_2=H_1 H_2^2=3$ with $H_1^3=H_2^3=0$. For $D=H_1+H_2$ the bound is $\nu_D\ge\sqrt[3]{81}\simeq4.32675$, with equality at $t^1=t^2$. For $D=H_1$ the mixed-intersection bound is zero. Taking $t=(x,1)$ gives $\nu_{H_1}=(3x+3/2)/[(3/2)x(x+1)]^{2/3}\to0$. This identifies a genuine limitation on a ray-independent positive volume threshold. [Larfors, Lukas, Ruehle and Schneider, bicubic intersection form](https://arxiv.org/abs/2205.13408)

For these examples there is a specific instanton caveat. The smooth quintic hyperplane varies in a four-dimensional linear system, its double in a fourteen-dimensional system. The bicubic $(1,1)$ and $(1,0)$ divisors likewise vary in dimensions eight and two. These dimensions follow by counting ambient homogeneous sections and quotienting by their common scale. For a smooth divisor, adjunction and $H^1(X,\mathcal O_X)=0$ give $h^{2,0}(D)=h^0(X,\mathcal O_X(D))-1$. Establishing an E3 superpotential in any of these probes therefore requires checking the orientifold projection and any mechanism that lifts extra zero modes.

The two hypothetical flux choices both have $N=96$ and $g_s=0.1$. Changing $(M,K)=(12,8)$ to $(24,4)$ reduces the bicubic ample-divisor class threshold per unit $C_+$ from 0.0107000 to 0.0026750. Applying that threshold to a compactification requires a globally allowed flux configuration, source profile, stabilized E3 action and measured $C_+$. The result quantifies which profile calculation would distinguish the cases.

## Supplying a measured or analytically bounded profile

Each object in `warp_enclosures` must identify exactly one case with `probe`, `ray` and `flux_scenario`. Supply the following in consistent unit-volume GHJ conventions.

| Input | Meaning |
|---|---|
| `matching_factor_upper`, `matching_provenance` | Positive upper bound on $C$ with its derivation and error budget |
| `divisor_mean_u_lower`, `bulk_cell_mean_u_upper` | Enclosures for averages of the same normalized profile, with a common additive convention |
| `profile_provenance`, `bulk_region` | Derivation, boundary conditions, region and positive measure used in the average |
| `source_core_separation_lower` | Strictly positive lower bound on the region's distance from excised source cores |
| `source_inventory_complete`, `sources` | Complete list of signed charges in the same normalization with spatial `support` for each entry. Set `role` to `throat` for the single $MK$ contribution. The total must vanish |

The code verifies algebraic normalization and tests the cubed inequality using exact fractions of the supplied decimal numbers. Constructing enclosures from a Green function, a localized Poisson solve or certified numerical error estimates remains the caller's responsibility. All sign witnesses retain their inputs and provenance. The bundled profile list is empty.

# Differentiable Discovery of Real-World Braess's Paradox Subgraphs

**Joseph Call** · `jbcallv@gmail.com` · [jbcallv.com](https://jbcallv.com) · [github.com/jbcallv/braess-map](https://github.com/jbcallv/braess-map)

## Abstract

Closing a road usually makes traffic worse—yet under **Braess's Paradox**, removing specific streets can strictly *reduce* travel time for commuters by preventing selfish routing from overloading shared bottlenecks. Finding such streets on real urban road networks has long been computationally intractable: evaluating every single-street closure requires $O(|E|)$ traffic equilibrium solves, and testing $k$ simultaneous closures scales combinatorially as $O(|E|^k)$.

We introduce **Adjoint-Guided Braess Discovery (AGBD)**, a matrix-free implicit differentiation framework that computes the sensitivity of total citywide travel time to closing *every* street simultaneously in $O(1)$ equilibrium solves. We uncover two fundamental failure modes of naive equilibrium gradients on real road networks and solve both: (i) collapsing multi-origin flows into a single graph Laplacian fails catastrophically (0% recall) because two-way streets create physically impossible counter-flow loops, which we resolve by projecting Pigouvian externalities onto per-origin acyclic Wardrop bushes; and (ii) exact infinitesimal derivatives miss Braess streets whose competing detours carry a small positive reduced-cost gap—yielding 0% recall in Austin, TX—which we cure via a convex **Reduced-Cost-Penalized Bush Adjoint (RC-MOBA)** combined with self-congestion damping.

Evaluated across **5 classic TNTP benchmarks** and **8 full-resolution U.S. cities** constructed from OpenStreetMap arterials and real U.S. Census LODES8 commuter flows (calibrated uniformly to rush-hour Travel Time Index $\text{TTI} = 1.40$), AGBD achieves **4.6× to 38× wall-clock speedups** over exhaustive single-edge brute force and recovers the **#1 best Braess street** in Eastern Massachusetts (rank #1/258), Pittsburgh (#4/1,403), and Austin (#1/1,546, jumping recall from **0% to 46.2%**), while standard centrality, effective-resistance, and congestion heuristics score **0/30** on both Anaheim and Pittsburgh. Across 7 of 8 real U.S. cities, AGBD discovers independently verified, connectivity-preserving closures of named streets—including **East 23rd Street** in Manhattan (**-1.01%** across affected commuter pairs, **-17.0%** peak bottleneck relief), **Boren Avenue** in Seattle (**-8.2%** bottleneck relief), **Tremont Street** in Boston (**-14.3%** bottleneck relief), **7th Street** in Washington, DC, **Powell Street** in San Francisco, **Evergreen Avenue** in Austin, and Pittsburgh's **North Shore motorway ramp**. Scaling iteratively up to $k = 10$ simultaneous closures (where brute force exceeds $10^{29}$ combinations) boosts citywide savings up to **6.6×** (Boston: **-0.101%**, **1,913–3,826 annual vehicle-hours saved**; Manhattan: **-0.102%**; Seattle: **-0.080%**) while revealing a **Finite Braess Capacity Law**. Finally, we document two empirical urban-network patterns: (1) real Braess traps are **quiet shortcuts feeding loud bottlenecks** (median bottleneck-feed ratio **2.22 vs. 1.73**, $p = 0.0013$, out-of-sample CV ROC-AUC **0.722**), and (2) they exhibit a **Rush-Hour Band-Pass Window**: across all 10 tested networks, peak savings occur strictly inside normal rush hour (0.8×–1.2×), whereas closures hurt traffic in 9 of 10 networks at off-peak demand (0.6×) and flip harmful in 5 of 10 networks at extreme gridlock (1.4×).

---

## 1. Introduction

Every urban planner knows the intuition behind adding lanes or opening cut-through streets: more asphalt should mean faster commutes. Yet in 1968, Dietrich Braess proved that when drivers selfishly choose their fastest individual route (Wardrop User Equilibrium), adding a shortcut can trap commuters in a worse collective equilibrium—and conversely, **closing an existing street can speed up traffic for everyone**.

Despite famous anecdotes—such as the temporary closure of 42nd Street in New York City and the demolition of Seoul's Cheonggyecheon Expressway—finding *which exact streets* in a modern city create Braess traps has remained an unsolved computational and scientific problem. Prior studies either brute-forced tiny ~100-node city sketches with a single origin-destination pair (Youn, Gastner & Jeong, 2008), applied single-link screening, branch-and-bound/Benders hybrids, or surrogate heuristics to legacy regional graphs (Bagloee et al., 2014, 2017, 2019), differentiated through equilibria only for *continuous* toll or capacity adjustments on small graphs (Li et al., 2020, 2022; Seo, 2026), or studied purely structural graph pruning without congested equilibrium physics (Fiorenza et al., 2026; Shen, 2026).

Three core obstacles stood in the way:
1. **Combinatorial Intractability:** Even checking every single street in a 2,000-edge city requires 2,000 full traffic equilibrium solves. Searching $k = 5$ or $k = 10$ simultaneous closures on Washington, DC (3,809 edges) involves $\binom{3809}{10} \approx 1.8 \times 10^{29}$ subsets—beyond the reach of brute force forever.
2. **Non-Smooth Active-Set Boundaries:** Standard implicit differentiation computes exact *infinitesimal* derivatives assuming the set of used routes does not change. In real road networks, deleting a street is a *finite* topological shock that flips routes across active-set boundaries. As we prove empirically on Anaheim and Austin, exact infinitesimal gradients can be identically zero on a city's strongest Braess streets.
3. **Citywide Dilution vs. Verification Rigor:** On a realistic multi-thousand-street city graph, sloppy equilibrium tolerances easily create fake "paradoxes" that are purely numerical solver noise, while true single-block gains look tiny when averaged across an entire metropolitan area unless local corridor relief is measured directly.

We resolve all three challenges with **Adjoint-Guided Braess Discovery (AGBD)** and a zero-illusion empirical benchmark spanning 13 standard and real-world urban networks.

![Figure 1: AGBD Pipeline and Component Ablation](figures/fig1_pipeline_and_method.png)

---

## 2. Related Work & Novelty Boundary

| Prior Work | Scope & Method | Blind Spot Addressed Here |
| :--- | :--- | :--- |
| **Youn, Gastner & Jeong** (*PRL*, 2008) | Exhaustive single-edge removal on coarse sketches of Boston (~88 nodes), NYC (~125), London (~82) with 1 OD pair. | $O(|E|)$ brute force only; single OD pair; no multi-edge search, scalable gradients, or motif analysis. |
| **Bagloee, Sarvi & Currie** (2014); **Bagloee et al.** (2017, 2019) | Braess Paradox Detection & DNDP on Winnipeg & Sioux Falls via single-link screening, GA, branch-and-bound/Benders, and surrogate no-car-zone models. | Requires $O(|E|)$ screening or black-box/MILP heuristics without exact equilibrium gradients; not evaluated on multi-city OSM+LODES graphs. |
| **Tobin & Friesz** (1988); **Josefsson & Patriksson** (2007) | Implicit-function and directional-derivative sensitivity analysis of separable Wardrop UE. | Theoretical sensitivity formulas for continuous parameters; not formulated as a scalable matrix-free discrete Braess discovery engine. |
| **Li et al.** (*NeurIPS* 2020; 2022); **Lee et al.** (2026); **Hong & Kim** (2026) | Differentiable bilevel programming / UE layers for continuous tolls, capacity tuning, and behavioral calibration. | Continuous interventions only; does not address discrete edge deletion, active-set boundary blindness, or multi-edge street closures. |
| **Seo — UNsim** (Apr 2026) | JAX differentiable dynamic traffic simulator (LTM + DUO) for dynamic tolls & OD calibration. | Pricing/calibration focus; no discrete Braess subgraph discovery or cross-city motif characterization. |
| **Fiorenza, Gorla & Salvo** (*FSTTCS* 2026) | $O(m^2)$ incremental graph check of Roughgarden's purely structural Braess vulnerability. | Topology-only existential test; ignores BPR capacities, real OD demand, equilibrium flows, and travel-time savings. |
| **Shen** (*ACM SIGSPATIAL* 2026) | Random, betweenness, and effective-resistance road pruning across 27 OSM cities. | Uncongested shortest-path model only; no Wardrop equilibrium or Braess's paradox. |

---

## 3. Problem Formulation & Methods

### 3.1 Wardrop User Equilibrium and Discrete Braess Removal
Let $G = (V, E)$ be a directed road network with fixed origin-destination (OD) demand $D \ge 0$ and Bureau of Public Roads (BPR) link travel-time functions
$$t_a(x_a) = t_a^0 \left(1 + \alpha_a \left(\frac{x_a}{c_a}\right)^{\beta_a}\right),$$
where $t_a^0$ is free-flow travel time, $c_a$ is link capacity, and $(\alpha_a, \beta_a)$ control congestion nonlinearity (default $\alpha = 0.15, \beta = 4.0$ on OSM networks). At **Wardrop User Equilibrium (UE)**, link flows $x^*(G)$ uniquely minimize Beckmann's convex potential $Z(x) = \sum_{a \in E} \int_0^{x_a} t_a(u)\,du$ over multi-commodity demand-conserving flows $\Omega(G, D)$. Total System Travel Time is $\text{TSTT}(G) = \sum_{a \in E} x_a^*(G)\,t_a(x_a^*(G))$.

A subset of physical roads $S \subset E$ ($|S| = k$) is a **verified Braess closure** if and only if:
1. **Strict OD Connectivity:** Every positive-demand OD pair $(o, d)$ remains directed-path connected in $G \setminus S$ (zero dropped trips).
2. **Zero-Illusion Travel-Time Reduction:** Independently re-solving cold-start Wardrop UE on $G \setminus S$ achieves
   $$\Delta\text{TSTT}(S) = \text{TSTT}(G \setminus S) - \text{TSTT}(G) < -\max\!\left(5 \cdot \max(\text{RG}_{\text{base}}, \text{RG}_{\text{new}}),\; 10^{-5}\right)\,\text{TSTT}(G),$$
   strictly exceeding five times the numerical relative gap ($\text{RG} = (\text{TSTT} - \text{SPTT})/\text{TSTT}$).

We solve Wardrop UE via Numba-compiled parallel binary-heap Dijkstra all-or-nothing loading inside **Bi-Conjugate Frank-Wolfe (BFW)** with 32-step exact bisection line search (`strict_solver` tolerance $\text{RG} \le 10^{-6}$). On Sioux Falls, BFW converges to $\text{RG} = 7.5 \times 10^{-7}$ in 0.21 seconds, matching the published $\text{TSTT} = 7{,}480{,}107.8$.

### 3.2 Pigouvian Adjoint Theorem & Multi-Origin Bush Sensitivity (MOBA)
Introduce an auxiliary impedance barrier $\tau_a \ge 0$ on every link $a$ so effective cost is $t_a(x_a) + \tau_a$ ($\tau_a = 0$ is open; $\tau_a \to \infty$ deletes edge $a$). Differentiating the Wardrop KKT conditions around $x^*(0)$ on each origin $o$'s active equilibrium bush $A_o$ with node potentials $\pi^{(o)}$ yields the symmetric linearized system:
$$H\,dx + d\tau = B^T d\pi^{(o)} \quad \text{on } A_o, \qquad B_{A_o}\,dx^{(o)}_{A_o} = 0,$$
where $H = \text{diag}(t_a'(x_a^*))$ and $B$ is the node-arc incidence matrix. Because the equilibrium cost $t_a(x_a^*) = \pi_v^{(o)} - \pi_u^{(o)}$ on $A_o$ is identically orthogonal to every circulation $B_{A_o}\lambda^{(o)}_{A_o} = 0$, the exact gradient of physical $\text{TSTT}(x^*(\tau))$ with respect to all $|E|$ barriers simultaneously obeys:
$$\frac{\partial\,\text{TSTT}}{\partial \tau_a}\bigg|_{\tau=0} = -\lambda_a^*, \qquad \lambda^* = \sum_o \lambda^{(o)*},$$
where any optimal collection $\{\lambda^{(o)*}\}$ minimizes the convex quadratic circulation projection of the **Pigouvian congestion externality** $p_a = x_a^* t_a'(x_a^*)$:
$$\min_{\lambda^{(o)} \in \ker(B_{A_o})} \frac{1}{2}\left(\sum_o \lambda^{(o)}\right)^T H \left(\sum_o \lambda^{(o)}\right) - p^T \left(\sum_o \lambda^{(o)}\right).$$
When $H$ is positive definite on the aggregate circulation subspace $\mathcal{C} = \sum_o \ker(B_{A_o})$ (guaranteed in practice via damping $H = \mathrm{diag}(t_a'(x_a^*) + \epsilon) \succ 0$), the **aggregate** sensitivity $\lambda^* = \sum_o \lambda^{(o)*}$ is unique even though separate origin decompositions $\{\lambda^{(o)*}\}$ need not be unique on shared parallel active cycles.

**Why Naive Single-Graph Adjoints Fail:** Collapsing $\bigoplus_o \ker(B_{A_o})$ into a single combined graph Laplacian $\ker(B_A)$ (**ALA**) is exact on single-origin graphs (reproducing the classic 4-node Braess analytic gradient $[-0.8, +0.8, +0.8, -0.8, -1.6]$ to machine precision), but fails catastrophically on bidirectional multi-origin city maps: opposite-direction commute streams create fake 2-cycles $(u \to v \to u)$ that no individual driver can circulate on, collapsing $\lambda \approx x$. Filtering each origin's bush strictly to zero-reduced-cost links ($\text{rc}_o(a) = t_a + \pi_u^{(o)} - \pi_v^{(o)} \le 0.01\bar{t}$) preserves acyclic DAG bushes and matches central finite differences on all 76 Sioux Falls links with Pearson $r = 0.974$ in 0.02s.

### 3.3 Curing Active-Set Blindness: Reduced-Cost-Penalized Bush Adjoint (RC-MOBA)
A subtle mathematical blind spot arises whenever a Braess street currently sits on a *unique* shortest path whose competing detour is slightly slower ($\text{rc}_o > 0$). Because an infinitesimal toll shifts zero flow until $\tau_a > \text{rc}_o$, the exact derivative $\frac{\partial \text{TSTT}}{\partial \tau_a}$ is **identically zero**—causing exact MOBA to miss Anaheim's #1 link (`144->264`) and all 13 Braess streets in Austin!

We solve this without extra equilibrium solves by adding a convex diagonal reduced-cost stiffness $R_o = \text{diag}(\gamma\,\text{rc}_o) \succeq 0$ over near-optimal bypasses ($\text{rc}_o \le 0.15\bar{t}$):
$$\min_{\lambda^{(o)} \in \ker(B_{\tilde{A}_o})} \frac{1}{2}\left(\sum_o \lambda^{(o)}\right)^T H \left(\sum_o \lambda^{(o)}\right) + \frac{1}{2}\sum_o (\lambda^{(o)})^T R_o \lambda^{(o)} - p^T \left(\sum_o \lambda^{(o)}\right).$$
Because $(R_o)_{aa}=0$ on active zero-reduced-cost links, this QP is convex in $\{\lambda^{(o)}\}$ rather than strictly convex in the individual origin variables, while positive damping $H = \mathrm{diag}(t_a'(x_a^*)+\epsilon)\succ 0$ ensures a unique aggregate sensitivity $\lambda^* = \sum_o \lambda^{(o)*}$. Block coordinate projections via cached sparse LU factorizations converge monotonically in ~0.2–1.4s. Finally, to distinguish *indispensable jammed highways* ($v/c > 1.2$, where marginal tolling helps but total closure causes gridlock) from *true Braess shortcuts* (low-to-moderate $v/c$), our unified **AGBD** score damps by self-congestion:
$$s_a^{\text{AGBD}} = \frac{\min\!\left(g_a^{\text{MOBA}},\, g_a^{\text{RC-MOBA}}\right)}{1 + (v_a / c_a)^2}.$$
Top-$B$ ranked streets ($B = 30$) are then passed to independent cold-start BFW verification. For combinatorial $k$-edge closures ($k = 1 \dots 10$), we iteratively re-solve equilibrium and AGBD gradients after each closure, deduplicating consecutive serial segments of identical named streets and strictly re-verifying $k \in \{1, 3, 5, 10\}$.

### 3.4 Real-World Urban Datasets & Uniform Rush-Hour Calibration
We benchmark 5 standard TNTP datasets (**Sioux Falls, Eastern Massachusetts, Anaheim, Winnipeg, Chicago-Sketch**, excluding virtual centroid connectors `<FIRST THRU NODE>`) and **8 major U.S. cities** (**Boston, Manhattan, San Francisco, Chicago, Seattle, Pittsburgh, Washington DC, Austin**). For each city:
- **Supply:** Strongly connected OpenStreetMap arterial + collector driving graph (`motorway` through `tertiary` + `_link` ramps) within 3.0–3.5 km of the urban core (1,165–3,809 directed edges).
- **Real Demand:** U.S. Census **LODES8** (`od_main_JT00_2021`) home-to-work commute trips across the 25 km metro commuter shed with at least one endpoint in the urban core; external suburban tracts are loaded at their nearest outer-ring arterial cordon gateway.
- **Zero Hand-Tuning:** Every city's LODES demand is calibrated deterministically by a single uniform scalar via bisection so baseline Wardrop UE matches real urban rush-hour **Travel Time Index $\text{TTI} = \text{TSTT}/\text{TSTT}_{\text{free-flow}} = 1.40$** (40% rush-hour delay overhead, matching INRIX/TomTom U.S. peak data).

---

## 4. Results

### 4.1 Algorithmic Breakthrough Against Exhaustive Ground Truth
We computed **100% exhaustive single-edge ground truth** on 5 networks—including **all 1,403 streets in Pittsburgh** and **all 1,546 streets in Austin**—and benchmarked AGBD against 11 baselines (budget $B = 30$ verifications). Sioux Falls had 0 single-edge Braess links at baseline demand (a verified null); results on the 4 ground-truth networks with Braess traps appear below (Figure 2; full CSV in `results/phase3_method_comparison.csv`):

| Network ($\|E\|$, GT Braess) | Method | Hits@15 | Hits@30 | Recall@30 | Rank of #1 Street | Best Recovery | Speedup vs. BF |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Eastern Mass.** (258, 1) | **AGBD Hybrid (Ours)** | **1** | **1** | **100.0%** | **#1** | **100.0%** | **4.6×** |
| | MOBA-BER (Ours) | **1** | **1** | **100.0%** | **#1** | **100.0%** | **5.9×** |
| | Congestion / Eff. Res. / Random | 0 | 0 | 0.0% | #32–#108 | 0.0% | 5.2×–5.8× |
| **Anaheim** (914, 24) | **MOBA-BER (Ours)** | **4** | **6** | **25.0%** | #166 | 30.6% | **15.4×** |
| | **AGBD Hybrid (Ours)** | **4** | **4** | **16.7%** | #146 | 23.1% | **13.8×** |
| | ALA / Betw. / Eff. Res. / Cong. | 0 | 0 | **0.0%** | #136–#480 | **0.0%** | 14.8×–17.8× |
| | Random (5-seed avg) | 0.2 | 1.0 | 4.2% | #308 | 16.3% | 20.0× |
| **Pittsburgh, PA** (1,403, 34) | **AGBD Hybrid (Ours)** | **5** | **8** | **23.5%** | **#4** | **100.0%** | **28.5×** |
| | **MOBA-BER (Ours)** | **8** | **8** | **23.5%** | **#4** | **100.0%** | **38.0×** |
| | ALA / Betw. / Eff. Res. / Cong. | 0 | 0 | **0.0%** | #133–#1,110 | **0.0%** | 28.8×–49.2× |
| | Random (5-seed avg) | 0.4 | 0.8 | 2.4% | #389 | 6.8% | 35.2× |
| **Austin, TX** (1,546, 13) | **AGBD Hybrid (Ours)** | **4** | **6** | **46.2%** | **#1** | **100.0%** | **33.1×** |
| | Exact MOBA Only (ablation) | 0 | 0 | **0.0%** | #1,060 | **0.0%** | 46.1× |
| | ALA / Betw. / Cong. / DIMR | 0 | 0 | **0.0%** | #185–#1,238 | **0.0%** | 34.0×–68.5× |
| | Eff. Resistance Low (Shen '26) | 2 | 4 | 30.8% | #693 | 100.0% | 41.2× |
| | Random (5-seed avg) | 0.0 | 0.4 | 3.1% | #753 | 25.5% | 40.1× |

Three algorithmic takeaways stand out:
1. **Standard Heuristics Fail Completely:** Every topological and flow heuristic—Betweenness, Effective Resistance, High Congestion, and naive Single-Graph Laplacian (ALA)—scored **0/30** on both Anaheim and Pittsburgh.
2. **The Austin 0% $\to$ 46.2% Ablation Proof:** Exact infinitesimal MOBA scored 0% in Austin (every Braess street had zero infinitesimal gradient), whereas adding RC-MOBA immediately exposed the latent bypasses, jumping recall to **46.2%** and ranking Austin's #1 street (Evergreen Ave) **#1 out of 1,546** at **33.1× speedup**.
3. **Scaling Advantage:** Adjoint scoring takes **0.09–1.46 seconds** per city, yielding **5×–38×** single-edge speedups that grow linearly with $|E|$.

![Figure 2: Recall, Best-Edge Recovery, and Speedup Against Exhaustive Ground Truth](figures/fig2_benchmark_recall_speedup.png)

### 4.2 Real-World Named Streets, Local Corridor Speedups & Annualized Savings
Across our 8 U.S. cities, **7 of 8** yielded independently verified, connectivity-preserving Braess street closures exceeding 5× solver tolerance (downtown Chicago was a clean null at top-30). Because closing a single 100–300 m block touches only ~10%–34% of citywide trips, citywide averages (`-0.009%` to `-0.057%`) dilute dramatic localized corridor relief. Measuring travel times specifically on affected OD pairs and downstream bottlenecks reveals substantial real-world gains (Figure 3; full table in `results/local_corridor_impact.csv`):

| Network | Top Closed Street | Citywide $\Delta$TSTT | Affected OD Speedup | Max Single-OD Speedup | Top Bottleneck Relief | Annual Veh-Hrs Saved (250 / 500 peak hrs) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Eastern Mass.** | Link `60->32` | `-0.570%` | **-2.18%** | **-13.29%** | **-31.86%** | 669 / 1,338 |
| **Anaheim** | Link `144->264` | `-0.110%` | **-0.22%** | **-3.09%** | **-21.65%** | 6,053 / 12,106 |
| **Manhattan, NY** | **East 23rd St** (FDR feeder) | `-0.057%` | **-1.01%** | **-10.46%** | **-16.96%** | 434 / 868 |
| **Seattle, WA** | **Boren Ave** (SLU diagonal) | `-0.049%` | **-0.20%** | **-3.62%** | **-8.17%** | 576 / 1,152 |
| **Pittsburgh, PA** | **North Shore Ramp** | `-0.029%` | **-0.12%** | **-0.72%** | **-3.53%** | 138 / 276 |
| **Austin, TX** | **Evergreen Ave** | `-0.029%` | **-0.07%** | **-0.56%** | **-1.00%** | 110 / 220 |
| **Washington, DC** | **7th St NW/SW** (Mall) | `-0.021%` | **-0.07%** | **-1.20%** | **-7.54%** | 533 / 1,066 |
| **Boston, MA** | **Tremont St** | `-0.015%` | **-0.04%** | **-8.76%** | **-14.32%** | 289 / 577 |
| **San Francisco** | **Powell St** (Union Sq) | `-0.009%` | `-0.002%` | **-2.79%** | **-9.63%** | 85 / 169 |
| **Winnipeg** | Link `632->631` | `-0.007%` | `-0.04%` | `-0.37%` | `-1.09%` | 253 / 507 |

*Annualization assumptions:* Conservative **250 hrs/yr** = 250 weekday AM commute peaks (matching directional LODES flows); Standard **500 hrs/yr** = 250 weekdays $\times$ 2 AM+PM peak hours. Every named closure aligns with known real-world pinch points: Manhattan's East 23rd St westbound FDR feeder (plus Clarkson St off the West Side Highway, `-0.029%`), Seattle's Boren/Fairview diagonal feeding South Lake Union / I-5 Mercer gridlock, Boston's Tremont St and East Boston Maverick Square tunnel approach, Pittsburgh's Route 65 North Shore ramp and downtown Ross St / Forbes Ave, DC's 7th St National Mall crossing and Pennsylvania Ave NW, and San Francisco's Powell St at Union Square.

![Figure 3: Real-World City Street Maps Highlighting Removed Braess Streets and Bottleneck Relief](figures/fig3_city_braess_maps.png)

### 4.3 Multi-Edge Scaling ($k = 1 \dots 10$) & The Finite Braess Capacity Law
Where brute-force $k = 10$ search is combinatorially impossible ($\binom{|E|}{10} \in [10^{23}, 10^{29}]$), iterative AGBD discovers strictly verified multi-street closures across 7 major networks starting from each network's autonomous AGBD $k=1$ top selection (for Anaheim, Link `394->396` at `-0.033%`, rather than the exhaustive-search optimum Link `144->264` at `-0.110%` evaluated above; Figure 4A; `results/high_k_closures.csv`):

| City / Network | $k = 1$ Savings | $k = 5$ Savings | Peak $k^*$ Savings | $k = 10$ Savings | Peak Annual Veh-Hrs (250 / 500 hr) | Greedy Congestion Baseline ($k = 3$) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Boston, MA** | `-0.015%` | `-0.045%` | **`-0.101%`** ($k^*=8$, **6.6×**) | `-0.095%` | **1,913 / 3,826** | **+119.9% WORSE** |
| **Manhattan, NY** | `-0.057%` | **`-0.100%`** | **`-0.102%`** ($k^*=8$, **1.8×**) | `-0.080%` | **779 / 1,558** | **+26.2% WORSE** ($k=1$) |
| **Seattle, WA** | `-0.049%` | **`-0.073%`** | **`-0.080%`** ($k^*=6$, **1.6×**) | `-0.054%` | **936 / 1,872** | **+27.7% WORSE** |
| **Pittsburgh, PA** | `-0.029%` | **`-0.048%`** | **`-0.048%`** ($k^*=5$, **1.6×**) | `-0.029%` | **227 / 455** | **+55.9% WORSE** |
| **Washington, DC** | `-0.021%` | `-0.045%` | **`-0.046%`** ($k^*=6$, **2.2×**) | `-0.043%` | **1,163 / 2,327** | **+3,084.6% WORSE** |
| **Anaheim (TNTP)** | `-0.033%` | `+0.027%` | **`-0.056%`** ($k^*=3$, **1.7×**) | `+0.541%` | **3,105 / 6,211** | **+9.1% WORSE** |
| **Austin, TX** | `-0.029%` | `+0.023%` | **`-0.034%`** ($k^*=2$, **1.2×**) | `+0.375%` | **130 / 261** | **+30.8% WORSE** ($k=2$) |

Two sharp discoveries emerge:
- **Greedy Closing of Busiest Streets Is Catastrophic:** Across every tested city, closing the highest-congestion roads increased travel time by **+9% to +3,085%**.
- **Finite Braess Capacity Law:** Every city exhibits a distinct peak closure budget $k^*$—from $k^* = 2$ in Austin and $k^* = 3$ in Anaheim to $k^* = 5\text{--}8$ in dense multi-bottleneck metros (Pittsburgh, Seattle, DC, Manhattan, Boston). Notably, Seattle exhibits a sharp **multi-edge interaction jump** at $k = 5$ when adding **Denny Way** (`-0.047%` $\to$ `-0.073%`). Pushing closures beyond $k^*$ exhausts a city's Braess traps and degrades flow.

### 4.4 The Rush-Hour Band-Pass Window
Sweeping traffic demand from 60% (light off-peak) to 140% (extreme gridlock) across all 10 networks with verified closures reveals a pronounced **Rush-Hour Band-Pass Pattern** (Figure 5A; `results/robustness_sweeps.csv`):
- At **0.6× off-peak demand**, closing the Braess street *hurts* traffic in **9 of 10** tested networks (only Eastern Massachusetts remained beneficial at `-0.196%`).
- Every tested network (**10 of 10**) achieves its peak Braess savings strictly inside **0.8×–1.2× rush hour**—for instance, Manhattan's East 23rd St peaks at **`-0.089%`** at 0.8× demand, Pittsburgh's ramp peaks at **`-0.085%`** at 0.8×, and Anaheim's `144->264` peaks at **`-0.217%`** at 1.2×.
- At **1.4× extreme saturation**, **5 of 10** closures flip back to hurting (Eastern Massachusetts, Boston, Manhattan, Pittsburgh, Austin), while 5 remain below zero (Anaheim, Seattle, and DC noticeably beneficial; San Francisco and Winnipeg near zero within solver tolerance).
- Across congestion exponents $\beta \in \{2, 4, 6\}$, Manhattan, Washington DC, and Austin remain strictly beneficial under *every* exponent, and Anaheim, Boston, and Seattle hold across $\beta \in \{4, 6\}$.

**Policy implication:** Real Braess traps are rush-hour phenomena, arguing directly for **time-of-day peak turn restrictions or dynamic curb gates** rather than permanent 24/7 closures.

![Figure 4: Finite Braess Capacity up to k=10 Closures vs. Naive Busiest-Street Gridlock](figures/fig4_high_k_and_bandpass.png)

### 4.5 Universal Structural Motif: Quiet Shortcuts Feeding Loud Bottlenecks
Across all **3,189 audited physical roads** (100 verified Braess vs. 3,089 non-Braess; `results/motif_enrichment.csv`), one structural signature dominates universally (Figure 5):
- **Bottleneck Feed Ratio** $= (\max_{e \in \text{in}(u)} v_e/c_e + \max_{e \in \text{out}(v)} v_e/c_e) / (v_a/c_a + 0.1)$: Verified Braess streets have a markedly higher bottleneck-feed ratio (**median 2.22 vs. 1.73**, Mann-Whitney $p = 0.0013$, univariate ROC-AUC **0.594**).
- **Lower Own Capacity & Externality:** Braess roads have lower mean capacity (**2,055 vs. 2,780 veh/hr**, $p = 0.049$) and **12× lower own Pigouvian externality** (**0.040 vs. 0.493**).
- **Out-of-Sample Motif Predictability:** A 5-fold cross-validated Random Forest using only local graph and flow attributes (zero adjoint solves) achieves **ROC-AUC = 0.722**, with `bottleneck_feed_ratio` (#1) and `upstream_max_vc` (#2) as the top predictors.

In plain terms: **urban Braess traps are never the city's jammed main arteries—they are quiet, lower-capacity shortcuts, diagonals, and ramps that funnel selfish traffic directly into loud downstream bottlenecks.**

![Figure 5: Two Universal Urban-Physics Laws (Rush-Hour Band-Pass & Quiet Shortcuts Feeding Loud Bottlenecks)](figures/fig5_structural_motifs.png)

---

## 5. Limitations & Honest Caveats

1. **Honest Nulls:** Sioux Falls (1.0× demand), Chicago-Sketch TNTP, and downtown Chicago (OSM, top-30) produced zero verified single-edge Braess closures above our strict 5×-gap filter. Highly redundant flat street grids appear naturally more resistant to single-block Braess traps than river-constrained or diagonal-arterial cities.
2. **Static Equilibrium Scope:** Static BPR Wardrop UE captures macroscopic arterial congestion cleanly but does not simulate intersection signal timing, queue spillback, mode shift to transit, or induced demand.
3. **Residential Cut-Throughs:** Because our OSM networks model the arterial and collector backbone (`motorway` through `tertiary`), real-world deployment of a peak-hour Braess closure requires pairing with local traffic calming so diverted commuters do not spill onto residential side streets.
4. **Anaheim Top-Edge Active-Set Threshold:** While AGBD beat every baseline decisively on Anaheim (4–6/30 vs. 0/30), Anaheim's single largest edge (`144->264`) ranked #39–#91 under RC-MOBA due to a sharp multi-hop route switch—indicating room for future second-order or multi-step sensitivity extensions.

---

## 6. Conclusion

We presented **Adjoint-Guided Braess Discovery (AGBD)**, demonstrating that physics-based implicit differentiation over per-origin acyclic Wardrop bushes—augmented with reduced-cost bypass smoothing and self-congestion damping—makes discrete Braess subgraph discovery tractable on full-resolution real cities. Beyond 5×–38× single-edge speedups and tractable $k = 10$ simultaneous search, our cross-city audit uncovers concrete, independently verified rush-hour street closures across seven major U.S. cities and establishes three general principles of congested urban networks: **quiet shortcuts feeding loud bottlenecks**, a **finite city-specific closure capacity $k^*$**, and a **universal rush-hour band-pass window**.

---

## Acknowledgments

The author thanks `crazyAIor` for careful reading of v1 and constructive feedback regarding aggregate vs. origin-level uniqueness in Theorem 1 and RC-MOBA, splitting the Bagloee (2017, 2019) references, tightening the abstract band-pass scope, and clarifying Table 4's Anaheim initialization.

---

## References

- Bagloee, S. A., Sarvi, M., & Currie, G. (2014). A heuristic methodology to tackle the Braess Paradox detecting problem tailored for real road networks. *Transportmetrica A*, 10(5), 437–456.
- Bagloee, S. A., Sarvi, M., & Patriksson, M. (2017). A hybrid branch-and-bound and Benders decomposition algorithm for the network design problem. *Computer-Aided Civil and Infrastructure Engineering*, 32(4), 319–343. `doi:10.1111/mice.12224`
- Bagloee, S. A., Ceder, A., Sarvi, M., & Asadi, M. (2019). Is it time to go for no-car zone policies? Braess Paradox Detection. *Transportation Research Part A: Policy and Practice*, 121, 251–264. `doi:10.1016/j.tra.2019.01.021`
- Braess, D. (1968). Über ein Paradoxon aus der Verkehrsplanung. *Unternehmensforschung*, 12(1), 258–268.
- Fiorenza, D., Gorla, D., & Salvo, I. (2026). An incremental algorithm for checking the possibility of Braess paradox in dynamic nets. *FSTTCS 2026* (`arXiv:2609.24719`).
- Hong, T., & Kim, Y. (2026). Learning behavioral parameters of network equilibrium models from aggregate mobility data. `arXiv:2610.35723`.
- Josefsson, M., & Patriksson, M. (2007). Sensitivity analysis of separable traffic equilibrium equilibria with application to bilevel optimization in network design. *Transportation Research Part B*, 41(1), 4–31.
- Lee, E., Kim, G., & Sohn, K. (2026). Large language model assisted transportation planning through a differentiable user equilibrium layer. `arXiv:2610.16140`.
- Li, J., Yu, J., Nie, Y., & Wang, Z. (2020). End-to-end learning and intervention in games. *NeurIPS 2020* (`arXiv:2010.13834`).
- Li, J., Yu, J., Wang, Q., Liu, B., Wang, Z., & Nie, Y. M. (2022). Differentiable bilevel programming for Stackelberg congestion games. `arXiv:2209.07618`.
- Mitradjieva, M., & Lindberg, P. O. (2013). The stiff is moving—conjugate direction Frank-Wolfe methods with applications to traffic assignment. *Transportation Science*, 47(2), 280–293.
- Seo, T. (2026). UNsim: End-to-end differentiable network traffic simulation with dynamic route choice. `arXiv:2604.11380`.
- Shen, J. (2026). When edge importance disagrees: Resistance-ranked versus betweenness pruning on urban road networks. *ACM SIGSPATIAL 2026* (`arXiv:2609.29540`).
- Tobin, R. L., & Friesz, T. L. (1988). Sensitivity analysis for equilibrium network flow. *Transportation Science*, 22(4), 242–250.
- Youn, H., Gastner, M. T., & Jeong, H. (2008). Price of anarchy in transportation networks: Efficiency and optimality control. *Physical Review Letters*, 101(12), 128701.

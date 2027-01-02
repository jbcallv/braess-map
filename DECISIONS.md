# Braess-Map: Central Research Decision Log

This file is the single source of truth for all literature verification, design choices, data sources, algorithm selections, ablations, and empirical audits for **Differentiable Discovery of Real-World Braess's Paradox Subgraphs**.

---

## Phase 1 — Related Work Audit & Novelty Verification

### 1.1 Novelty Verdict
**NOVEL (Verified, with refined positioning against prior bilevel/BPDP work).**

No prior published paper or arXiv preprint combines:
1. **Physics-based adjoint / implicit differentiation through congested Wardrop User Equilibrium** specifically formulated and benchmarked for **discrete single-edge and combinatorial $k$-edge Braess edge-removal discovery** (bridging infinitesimal marginal Braess gradients to finite discrete link deletions with exact active-set verification),
2. **Head-to-head recall, precision, and runtime benchmarking against exact brute-force ground truth** on classic TNTP networks (Sioux Falls, Eastern Massachusetts, Anaheim, Chicago-Sketch, Winnipeg) AND **full-resolution OpenStreetMap (OSM) street networks** across multiple major U.S. cities paired with **U.S. Census LODES** real commute demand, and
3. **Cross-city structural motif discovery and demand-robustness auditing** characterizing universal urban topological traps where closing real named streets strictly reduces system travel time at Wardrop equilibrium.

### 1.2 Literature Audit Matrix (2008–2026)

| Prior Work | Venue / Year | Scope & Method | Exact Blind Spot |
| :--- | :--- | :--- | :--- |
| **Youn, Gastner & Jeong** (*The Price of Anarchy in Transportation Networks*) | *PRL* 2008 | Coarse city sketches of Boston (~88 nodes), NYC (~125 nodes), London (~82 nodes) with a single OD pair; exhaustive $O(\|E\|)$ single-edge deletion. | Tiny hand-abstracted graphs, single OD pair, $O(\|E\|)$ brute force only, no multi-edge ($k > 1$) search, no scalable gradient method, no systematic motif classifier. |
| **Bagloee, Sarvi & Currie** (2014); **Bagloee et al.** (2019) (*Braess Paradox Detection Problem / No-Car Zones*) | *Transportmetrica A* 2014; *TR-A* 2019 | Two-stage BPDP on Winnipeg (1,052 nodes, 2,836 links) & Sioux Falls: one-by-one single-link screening + Genetic Algorithm / black-box ML surrogate for multi-link subsets. | Requires $O(\|E\|)$ exhaustive UE solves for Stage 1 and black-box GA/surrogate search without exact equilibrium gradients; evaluated on 1–2 legacy TNTP graphs, not modern OSM street networks or cross-city urban motifs. |
| **Tobin & Friesz** (1988); **Josefsson & Patriksson** (2007) | *Transportation Science* / *TR-B* | Implicit-function and directional-derivative sensitivity analysis of separable Wardrop UE with respect to continuous link parameters. | Theoretical sensitivity analysis for continuous network design; never turned into a scalable matrix-free adjoint screening & combinatorial $k$-edge discrete Braess-removal discovery algorithm benchmarked on city-scale OSM networks. |
| **Li, Yu, Wang, Liu, Wang & Nie** (`2010.13834`, `2209.07618`) | *NeurIPS* 2020; *arXiv* 2022 | Implicit differentiation & differentiable bilevel programming for Stackelberg congestion games (continuous tolls / capacity expansion) on 4-node Braess & Sioux Falls (24 nodes). | Continuous interventions only on tiny graphs (up to 76 links); never addresses discrete edge deletion, finite-perturbation active-set flips, multi-edge closure synergies, or full-resolution city road graphs. |
| **Schäfer et al.** (*Understanding Braess' Paradox in Power Grids*) | *Nature Communications* 2022 | Topological & spectral theory of Braess's paradox in AC power grids. | Power-grid Kirchhoff/AC physics, not non-atomic Wardrop selfish routing or urban street networks. |
| **Seo — UNsim** (`2604.11380`) | *arXiv* Apr 2026 | JAX end-to-end differentiable dynamic traffic simulator (LTM + DUO) for dynamic tolling and OD calibration on Chicago-Sketch. | Dynamic pricing/calibration focus; does not investigate discrete Braess edge-removal discovery, multi-edge closure synergies, or real-city street-closure motifs. |
| **Shen** (`2609.29540`) | *ACM SIGSPATIAL* 2026 | Road-network sparsification on 27 OSM cities comparing random, betweenness, and effective-resistance pruning on shortest-path utility & algebraic connectivity. | Uncongested shortest-path model only — no Wardrop equilibrium, no congestion latency, no Braess's paradox. |
| **Fiorenza, Gorla & Salvo** (`2609.24719`) | *FSTTCS* 2026 | $O(m^2)$ incremental graph algorithm checking Roughgarden's purely structural *Braess vulnerability* (existence of *some* latency function). | Topology-only existential check; ignores BPR capacities, real OD demand, equilibrium flow, and actual travel-time savings. |
| **Lee, Kim & Sohn** (`2610.16140`); **Hong & Kim** (`2610.35723`) | *arXiv* Oct 2026 | Differentiable UE layer for LLM-assisted continuous planning (`2610.16140`) and implicit differentiation for behavioral parameter calibration (`2610.35723`). | Continuous parameter calibration / LLM planning interface; neither studies discrete Braess closure discovery, combinatorial $k$-edge synergies, nor urban Braess motifs. |
| **Leon Zhao** (`leonzhao.dev`) | Web Demo | Interactive browser demo pulling a local OSM neighborhood, solving CFW, and testing single-edge closures of busy streets one by one. | Non-academic interactive toy; brute-force single-edge screening only, no adjoint/differentiable discovery, no multi-edge search, no TNTP benchmarks, no demand robustness or motif analysis. |

### 1.3 Refined Novelty Claim
We introduce **Adjoint-Guided Braess Discovery (AGBD)** — a scalable, matrix-free differentiable framework that computes the exact first-order sensitivity of total system travel time (TSTT) at Wardrop User Equilibrium with respect to every road's impedance/capacity simultaneously in $O(1)$ equilibrium solves, paired with **exact independent Wardrop re-solve verification** and **iterative/relaxed combinatorial $k$-edge search**. Across standard TNTP benchmarks (including Sioux Falls, Eastern Massachusetts, Anaheim, Chicago-Sketch, and Winnipeg) and multiple real U.S. city street networks from OpenStreetMap coupled with U.S. Census LODES commute demand, we:
1. Quantify when marginal equilibrium gradients accurately predict discrete finite edge deletions (and characterize exact failure modes at active-set phase boundaries), achieving orders-of-magnitude speedups over $O(|E|)$ and $O(|E|^k)$ brute force while maintaining high recall of top Braess closures.
2. Uncover verified, connectivity-preserving single-edge and synergistic multi-edge named street closures in real U.S. cities that strictly reduce equilibrium travel time across realistic demand sweeps.
3. Identify universal topological and flow-regime motifs that distinguish genuine Braess traps from benign high-flow arteries across urban morphologies.

### 1.4 Dataset Access Plan (To Be Verified in Step 2)
- **TNTP Standard Benchmarks:** Public GitHub repository `bstabler/TransportationNetworks` (Sioux Falls, Eastern Massachusetts, Anaheim, Chicago-Sketch, Winnipeg).
- **Real-World City Networks:** Public OpenStreetMap drivable road graphs via `osmnx` (Overpass API) for diverse U.S. metro cores (Boston, Manhattan/NYC, San Francisco, Chicago, Seattle, Pittsburgh, Austin, Washington DC — final list logged after clean download & connectivity check).
- **Real-World Commute Demand:** Public U.S. Census Bureau **LODES8** (LEHD Origin-Destination Employment Statistics, `od_main_JT00`) matched to Census tract/block-group coordinates via public Census TIGER/Gazetteer files (with fallback/comparison to gravity-calibrated OD logged explicitly if any metro has coverage gaps).

---

## Phase 2 — Research Study Design

### 2.1 Formal Problem Formulation
Let $G = (V, E)$ be a directed road network with BPR link latency functions
$$t_a(x_a) = t_a^0 \left(1 + \alpha_a \left(\frac{x_a}{c_a}\right)^{\beta_a}\right),$$
and fixed origin-destination demand matrix $D \ge 0$. Under **Wardrop User Equilibrium (UE)**, equilibrium link flows $x^*(G)$ uniquely minimize Beckmann's strictly convex potential
$$Z(x; G) = \sum_{a \in E} \int_0^{x_a} t_a(u)\,du \quad \text{s.t. } x \in \Omega(G, D).$$
The **Total System Travel Time** is $\text{TSTT}(G) = \sum_{a \in E} x_a^*(G)\, t_a(x_a^*(G))$.

- **Single-Edge Braess Removal:** Find an edge $e \in E$ such that (i) every positive-demand OD pair $(o, d)$ remains directed-path connected in $G \setminus \{e\}$, and (ii) $\Delta\text{TSTT}(e) = \text{TSTT}(G \setminus \{e\}) - \text{TSTT}(G) < 0$.
- **$k$-Edge Braess Subgraph Removal:** Find a subset $S \subset E$ with $|S| \le k$ preserving full OD connectivity in $G \setminus S$ that minimizes $\text{TSTT}(G \setminus S)$, explicitly measuring **super-additive synergy**:
  $$\text{Synergy}(S) = \left[\text{TSTT}(G) - \text{TSTT}(G \setminus S)\right] - \sum_{e \in S} \max\!\left(0,\, \text{TSTT}(G) - \text{TSTT}(G \setminus \{e\})\right).$$

### 2.2 Research Questions (RQs)
- **RQ1 (Algorithmic Efficiency & Accuracy):** How accurately (Top-$B$ Recall, Precision@K, Spearman correlation, best-closure recovery ratio) and how fast (wall-clock speedup and UE-solve reduction) does differentiable adjoint sensitivity discover single-edge and $k$-edge Braess closures compared to exhaustive brute force and graph-centrality baselines?
- **RQ2 (Real-World Prevalence & Magnitude):** How prevalent are genuine, connectivity-preserving Braess streets across classic TNTP benchmarks and real U.S. OSM+LODES urban road networks, and how much total travel time can closing 1 to $k$ streets save?
- **RQ3 (Robustness Under Demand & Parameter Shift):** Do discovered Braess closures remain strictly beneficial across realistic demand multipliers ($0.6\times$ to $1.4\times$) and congestion nonlinearity exponents ($\beta \in \{2, 4, 6\}$) under tight independent Wardrop re-solves ($\text{RG} \le 10^{-6}$)?
- **RQ4 (Universal Structural Motifs):** What graph-topological and flow-regime features (parallel corridor shortcuts, triangle/bridge bypasses, downstream bottleneck feeds, utilization contrast, marginal-to-free-flow ratio) reliably distinguish Braess-inducing edges from benign busy streets across cities?

### 2.3 Mandatory Baselines & Evaluation Protocol
1. **Exact Exhaustive Brute Force (Ground Truth):** Re-solve exact Wardrop UE ($\text{RG} \le 10^{-6}$) for every connectivity-preserving single-edge deletion on tractable benchmarks (Sioux Falls, Eastern Massachusetts, Anaheim, plus tractable OSM city networks).
2. **Graph-Topology & Flow Baselines:**
   - Uniform Random edge sampling (averaged over fixed seeds),
   - Shortest-path Edge Betweenness Centrality (high and low),
   - Effective Resistance (high and low, matching Shen 2026),
   - Equilibrium Flow / Congestion ($v/c$) ranking (mirrors Leon Zhao's busy-road screening).
3. **Combinatorial $k$-Edge Baselines:**
   - Greedy Sequential Exhaustive / Busy-Road Deletion vs.
   - Iterative Adjoint-Guided Beam Search vs.
   - Differentiable Impedance-Mask Relaxation (DIMR) with exact rounding.
4. **Zero-Illusion Verification Rule:** Every candidate closure proposed by any method is verified by an independent cold-start Conjugate Frank-Wolfe Wardrop UE solve to $\text{RG} \le 10^{-6}$ with strict 100% OD connectivity check. A closure is counted as a verified Braess edge only if $\Delta\text{TSTT} < -10^{-5} \cdot \text{TSTT}_{\text{base}}$ (exceeding solver tolerance by $>10\times$).

---

## Phase 3 — Method Exploration, Verification & Design Selection

### 3.1 Equilibrium Solver Verification
- **Solver:** Numba-compiled parallel binary-heap Dijkstra all-or-nothing loader coupled with **Bi-Conjugate Frank-Wolfe (BFW)** and 32-step exact bisection line search (`src/braess_map/solver/wardrop.py`).
- **Sanity Checks (Unit Tested in `tests/test_equilibrium_and_adjoint.py`):**
  1. **Classic 4-node Braess Diamond ($t_1=x, t_2=1, t_3=1, t_4=x, t_5=0.2, D=1$):** Exact equilibrium flows $x^* = (0.8, 0.2, 0.2, 0.8, 0.6)$, $\text{TSTT} = 1.800$, deleting edge 5 yields $\text{TSTT} = 1.500$ ($-16.67\%$).
  2. **TNTP Sioux Falls:** Converges to relative gap $\le 7.5 \times 10^{-7}$ in `0.26s`, reproducing published $\text{TSTT} = 7{,}480{,}107.8$.
  3. **Zero-Illusion Connectivity Rejection:** Disconnecting any positive-demand OD pair immediately returns `connected = False` and rejects the closure.
  4. **TNTP Centroid Connector Filtering:** Parsed `<FIRST THRU NODE>` metadata (and zero-congestion `b == 0` links) in `tntp.py` so virtual zone centroid connectors (e.g., nodes 1–147 in Winnipeg) are never treated as deletable physical roads.

### 3.2 Real-City Demand Calibration Decision (OSM + LODES8)
- **Raw Core-Only Failure Mode Identified:** Restricting LODES8 trips to *both* home and work inside a 3.2 km downtown radius left `p90(v/c) = 0.10–0.23` (99.9% empty midnight free-flow where BPR congestion is zero).
- **Principled Fix Implemented (`src/braess_map/data/lodes.py` & `osm.py`):**
  1. **Real Metro-to-Core Cordon Loading:** Retained all real U.S. Census LODES8 (`od_main_JT00_2021`) trips within the 25 km metro commuter shed having at least one endpoint in the urban core, snapping external metro tracts to their nearest arterial/highway cordon gateway node (outer 18% ring).
  2. **Uniform Rush-Hour Physical Calibration:** Deterministically calibrated each city's uniform peak-hour auto mode/hour factor via 1D bisection so baseline Wardrop UE matches real urban rush-hour **Travel Time Index $\text{TTI} = \text{TSTT} / \text{TSTT}_{\text{free-flow}} = 1.40$** (matching published INRIX/TTI U.S. metro rush-hour congestion overhead), eliminating arbitrary per-city hand-tuning.

### 3.3 Discovery Methods Explored & Selection Rationale
We implemented, verified, and compared four differentiable Braess discovery methods:

1. **Aggregated Laplacian Adjoint (ALA) — *Rejected as standalone*:**
   - Solves a single sparse $n \times n$ graph Laplacian over the union of active edges $A = \bigcup_o A_o$.
   - **Exact Failure Mode Discovered:** Exact on single-origin graphs (matches analytic 4-node Braess gradient `[-0.8, +0.8, +0.8, -0.8, -1.6]`), but **fails catastrophically on bidirectional multi-origin street networks** (e.g., Sioux Falls) because opposite-direction origin streams create fake 2-cycles $(u \to v \to u)$ that no individual origin can circulate on, collapsing $\lambda \approx x$.
2. **Exact Multi-Origin Bush Adjoint (MOBA) — *Core Engine*:**
   - Solves the strictly convex Pigouvian circulation projection QP over per-origin **Wardrop zero-reduced-cost DAG bushes** $A_o = \{a : x_a^{(o)*} > 0 \land \text{rc}_o(a) \le 0.01 \bar{t}\}$ via cached sparse LU block projections.
   - **Mathematical Verification:** Matches central finite-difference $\frac{\partial \text{TSTT}}{\partial \tau_a}$ across all 76 Sioux Falls links with Pearson $r = 0.974$ in `0.02s`. Ranks Eastern Massachusetts's single needle-in-a-haystack Braess link (`60->32`, $-0.57\%$) **#1 out of 258 links** in `0.01s`.
   - **Subtle Blind Spot Discovered on Anaheim:** Any Braess link whose competing detour currently has a small positive reduced cost ($\text{rc}_o > 0$, e.g., Anaheim's #1 Braess link `144->264` saving $-0.11\%$) lies on a tree branch of $A_o$, yielding zero exact infinitesimal gradient ($\frac{\partial \text{TSTT}}{\partial \tau_a} = 0$).
3. **Reduced-Cost-Penalized Bush Adjoint + Self-Congestion Damping (`AGBD_Hybrid_Net`) — *SELECTED PRIMARY METHOD*:**
   - Solves a second strictly convex multi-origin QP including near-optimal bypasses ($\text{rc}_o \le 0.15\bar{t}$) penalized by diagonal reduced-cost stiffness $R_o = \text{diag}(\gamma\,\text{rc}_o)$, exposing latent active-set flips (lifting Anaheim `144->264` gradient from `0.0` to `-1314`, matching its true `-1453` deletion gain).
   - Combines `min(MOBA, RC-MOBA)` divided by self-congestion penalty $(1 + (v_a/c_a)^2)$ so indispensable overloaded highway trunks ($v/c > 1.2$) are separated from true low-to-moderate-utilization Braess shortcuts feeding downstream bottlenecks.
4. **Differentiable Impedance-Mask Relaxation (DIMR) — *Included for Multi-Edge Comparison*:**
   - Runs projected gradient ascent on continuous edge impedance barriers $\tau \in [0, \tau_{\max}]^{|E|}$ using exact MOBA gradients, followed by discrete top-$k$ rounding and exact verification. Compared head-to-head against **Iterative Adjoint-Guided Beam Search (`AGBD_Beam`)** and **Greedy Congestion Deletion** for $k = 1, 2, 3$.

### 3.4 Zero-Illusion Verification Rule
Every candidate single- or multi-edge closure reported in Phase 4 is independently verified via cold-start BFW Wardrop UE (`strict_solver`, $\text{RG} \le 10^{-6}$ where converged) with 100% OD connectivity preserved and accepted **only** if
$$\Delta\text{TSTT} < -\max\!\left(5 \cdot \max(\text{RG}_{\text{base}}, \text{RG}_{\text{new}}),\; 10^{-5}\right) \cdot \text{TSTT}_{\text{base}}.$$

---

## Phase 4 — Empirical Results, Audit & Honest Caveats

All results below are 100% deterministically reproduced by `uv run python run_all.py` (or `make reproduce`) and saved in `results/`.

### 4.1 Algorithmic Benchmark vs. Exact Exhaustive Ground Truth (`results/phase3_method_comparison.csv`)
We ran 100% exhaustive single-edge ground truth across **5 networks** (3 TNTP benchmarks + 2 full real OSM+LODES U.S. cities: **Sioux Falls**, **Eastern Massachusetts**, **Anaheim**, **Pittsburgh**, **Austin**) and compared `AGBD_Hybrid_Net` against 11 baselines (budget `top_k = 30` verifications):

- **Sioux Falls (`|E|=76`):** `0` single-edge Braess links at baseline `1.0x` demand (clean null).
- **Eastern Massachusetts (`|E|=258`, `1` true Braess link `60->32` saving `-0.5697%`):**
  - `AGBD_Hybrid_Net`, `MOBA_Net`, `MOBA_BER`, `DIMR_Relaxation`: **Rank #1 / 258** (`100%` recall, `100%` best recovery, **4.6×–5.9×** speedup).
  - `Congestion_High`, `EffResistance_Low`, `EffResistance_High`, `Betweenness_Low`, `Random`: **0% recall**.
- **Anaheim (`|E|=914`, `24` true Braess links, best `144->264` saving `-0.1098%`):**
  - `MOBA_BER`: **6/24 hits@30** (`25.0%` recall, `20.0%` precision, **15.4×** speedup).
  - `AGBD_Hybrid_Net` / `MOBA_Net`: **4/24 hits@30** (`16.7%` recall, **13.8×–14.6×** speedup).
  - `ALA_Laplacian`, `Betweenness_High/Low`, `EffResistance_High/Low`, `Congestion_High`: **0/24 hits@30 (0.0% recall)**.
  - `Random (5 seeds)`: `1.0/24` hits@30 (`4.2%` recall).
- **Pittsburgh, PA (`|E|=1,403`, `34` true Braess streets, best ramp saving `-0.0291%`):**
  - `AGBD_Hybrid_Net` / `MOBA_Net` / `MOBA_BER`: **8/34 hits@30** (`23.5%` recall, `26.7%` precision, **Rank #4 / 1,403**, **100% best-edge recovery**, **28.5×–38.0×** speedup).
  - `ALA_Laplacian`, `Betweenness_High/Low`, `EffResistance_High/Low`, `Congestion_High`: **0/34 hits@30 (0.0% recall)**.
  - `Random (5 seeds)`: `0.8/34` hits@30 (`2.4%` recall, `6.8%` best recovery).
- **Austin, TX (`|E|=1,546`, `13` true Braess streets, best Evergreen Ave saving `-0.0287%`):**
  - **Key Ablation Proof for Reduced-Cost Smoothing:** Exact infinitesimal `MOBA_Net` / `MOBA_Raw` / `MOBA_BER` alone got **0/13 hits** (`rank #1,060`) because every Braess street in Austin sits on a unique shortest path with a small positive reduced-cost gap to its competing bypass!
  - **`AGBD_Hybrid_Net` & `RC_MOBA_Net`:** **6/13 hits@30** (`46.2%` recall, **Rank #1 / 1,546**, **100% best-edge recovery**, **33.1×–33.3×** speedup).
  - `ALA_Laplacian`, `Betweenness_High/Low`, `Congestion_High`, `DIMR_Relaxation`: **0/13 hits@30**.
  - `EffResistance_Low`: `4/13` hits@30 (though ranking best edge #693), `Random`: `0.4/13` hits@30.

### 4.2 Real-World Named Street Discoveries (`results/single_edge_discoveries.csv` & `multi_edge_discoveries.csv`)
Across 8 major U.S. cities calibrated to rush-hour $\text{TTI} = 1.40$ with real LODES8 metro-to-core demand, **7 of 8 cities** yielded verified, connectivity-preserving Braess streets strictly exceeding `5×` solver gap (Chicago was a clean null at `top_k = 30`):
- **Manhattan, NY:** East 23rd St (westbound FDR feeder, `-0.0568%` at `1.0x`, peaking at **`-0.0886%`** at `0.8x`, `SNR = 665×`); Clarkson St (`-0.0289%`, `SNR = 338×`).
- **Seattle, WA:** Boren Ave / Fairview Ave diagonal into South Lake Union (`-0.0492%`, `SNR = 101×–139×`); closing Boren Ave + South Massachusetts St together improves savings to **`-0.0553%`**.
- **Pittsburgh, PA:** Route 65 / North Shore motorway ramp (`-0.0291%` at `1.0x`, **`-0.0847%`** at `0.8x`, `SNR = 412×`), Forbes Ave (`-0.0121%`), Ross St (`-0.0097%`); 3-edge closure (`ramp + Ross St + Forbes Ave`) saves **`-0.0443%`** (+52% over single edge).
- **Austin, TX:** Evergreen Ave (`-0.0287%`, `SNR = 3,832×`) & West Mary St (`-0.0159%`, `SNR = 2,116×`).
- **Washington, DC:** 7th St NW/SW crossing the National Mall (`-0.0211%`, `SNR = 19.7×`), Pennsylvania Ave NW (`-0.0083%`); 3-edge closure (`7th St SW + Whitehurst Fwy + K St NW`) saves **`-0.0254%`**.
- **Boston, MA:** Tremont St (`-0.0153%`, `SNR = 39×`) & Maverick Square / Sumner St / Meridian St East Boston tunnel corridor (`-0.0089%`, `SNR = 32×`); 2-edge closure (`Tremont St + Maverick Sq`) saves **`-0.0239%`** (+57% over single edge).
- **San Francisco, CA:** Powell St at Union Square (`-0.0087%`, `SNR = 8.5×`).
- **Multi-Edge Baseline Contrast:** Greedy closure of the busiest/most congested streets (`Greedy_Congestion`) catastrophically increased travel time in **100% of networks** (`+9%` to `+3,085%` worse!).

### 4.3 Demand & BPR-$\beta$ Robustness Audit (`results/robustness_sweeps.csv`)
- **Universal Band-Pass Rush-Hour Window:** Real-world Braess savings follow an inverted-U across demand (`0.6x` to `1.4x`). At light off-peak demand (`0.6x`), closing the street hurts in 8 of 9 tested networks (only Eastern Mass remained beneficial at `0.6x`). Benefits peak squarely in realistic rush-hour windows (`0.8x–1.2x`, e.g., Manhattan `-0.0886%` at `0.8x`, Anaheim `-0.2168%` at `1.2x`, Pittsburgh `-0.0847%` at `0.8x`). At extreme saturation (`1.4x`), 5 of 9 flip back to hurting while Anaheim, Seattle, and Washington DC remain beneficial.
- **BPR Nonlinearity Robustness:** Manhattan (`East 23rd St`), Washington DC (`7th St SW`), and Austin (`Evergreen Ave`) remain strictly Braess-beneficial across **all three** exponents $\beta \in \{2, 4, 6\}$; Anaheim, Boston, and Seattle hold across $\beta \in \{4, 6\}$.

### 4.4 Structural Motifs (`results/motif_enrichment.csv` & `results/motif_classifier.json`)
Across `3,189` evaluated physical road edges (`100` verified Braess vs. `3,089` non-Braess):
- **Primary Universal Motif:** **`bottleneck_feed_ratio = (upstream_max_vc + downstream_max_vc) / (vc + 0.1)`** is significantly higher for Braess edges (median `2.22` vs. `1.73`, Mann-Whitney $p = 0.0013$, univariate ROC-AUC `0.594`, #1 Random Forest importance `0.136`).
- **Secondary Motif:** Lower own capacity (mean `2,055` vs. `2,780`, $p = 0.049$) and much lower own Pigouvian externality (mean `0.040` vs. `0.493`).
- **Out-of-Sample Motif Predictability:** A 5-fold cross-validated Random Forest trained purely on local topological + flow features achieves **ROC-AUC = `0.722`**.

### 4.5 Honest Audit Caveats & Limitations
1. **OSM Intersection Segmentation:** OSM splits corridors into consecutive serial blocks and short 7–30 m angled-intersection segments (e.g., Seattle Boren Ave 13 m stub adjacent to its 119 m block; Austin Evergreen/Mary 7–10 m stubs). All headline street findings were audited to confirm full-length (70–547 m) physical corridor segments carry identical flow and savings.
2. **Citywide Percentage Dilution:** Single-block closures save `0.01%–0.09%` of *total metro-wide* travel time (representing tens to hundreds of vehicle-minutes per peak hour concentrated along the affected corridor), far smaller than toy 4-node examples because a single block touches only a small fraction of a 2,000-street city.
3. **Additive Rather Than Super-Additive Multi-Edge Gains:** Closing 2–3 distinct Braess streets yielded strictly larger total savings (`+14%` to `+69%` more than 1 street) in 6 networks, but interactions were additive to mildly sub-additive (`synergy_pct` near `0` to `-0.0025%`) rather than strongly super-additive.
4. **Honest Nulls:** Sioux Falls (`1.0x`), Chicago-Sketch TNTP (`1.0x`), and Chicago OSM (`1.0x`, `top_k=30`) produced zero verified single-edge Braess closures above our strict `5×` gap threshold.
5. **Model Scope:** Static BPR Wardrop UE on arterial+collector graphs with LODES8 commute demand does not capture traffic-signal timing, intersection turn delays, queue spillback, residential alley cut-throughs, or mode shift.

### 4.6 Pre-Phase-5 Additions: Local Corridor Impact, Annualized Savings & High-$k$ ($k = 1 \dots 10$) Closures

#### Addition 1 — Local Corridor / Affected-OD Speedup & Annualized Vehicle-Hours Saved (`results/local_corridor_impact.csv`)
To quantify localized corridor impact without citywide denominator dilution, we compared exact cold-start Wardrop shortest-path OD travel times ($\text{RG} \le 10^{-6}$) before and after deleting each network's top Braess edge, flagging affected OD pairs ($|\Delta \pi_{od}| / \pi_{od} > \max(10\,\text{RG}, 5\times 10^{-4})$). Peak-hour vehicle-hours saved are annualized under two explicit, transparent assumptions:
- **Conservative AM-Peak Only (250 hrs/yr):** 250 weekday mornings/yr $\times$ 1 AM commute peak hour/day (directly matching directional LODES home-to-work flows).
- **Standard AM+PM Rush Hour (500 hrs/yr):** 250 weekdays/yr $\times$ 2 peak hours/day (FHWA/INRIX standard).

| Network | Top Closed Link | Citywide $\Delta$TSTT | Affected OD Speedup | Max Single-OD Speedup | Top Bottleneck Relief | Annual Veh-Hrs Saved (250 / 500 hr) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Eastern Mass.** | `60->32` | `-0.570%` | **`-2.18%`** | **`-13.29%`** | **`-31.86%`** | `669 / 1,338` |
| **Anaheim** | `144->264` | `-0.110%` | **`-0.22%`** | **`-3.09%`** | **`-21.65%`** | `6,053 / 12,106` |
| **Manhattan, NY** | East 23rd St | `-0.057%` | **`-1.01%`** | **`-10.46%`** | **`-16.96%`** | `434 / 868` |
| **Seattle, WA** | Boren Ave | `-0.049%` | **`-0.20%`** | **`-3.62%`** | **`-8.17%`** | `576 / 1,152` |
| **Pittsburgh, PA** | North Shore Ramp | `-0.029%` | **`-0.12%`** | **`-0.72%`** | **`-3.53%`** | `138 / 276` |
| **Austin, TX** | Evergreen Ave | `-0.029%` | **`-0.07%`** | **`-0.56%`** | **`-1.00%`** | `110 / 220` |
| **Washington, DC** | 7th St NW/SW | `-0.021%` | **`-0.07%`** | **`-1.20%`** | **`-7.54%`** | `533 / 1,066` |
| **Boston, MA** | Tremont St | `-0.015%` | **`-0.04%`** | **`-8.76%`** | **`-14.32%`** | `289 / 577` |
| **San Francisco** | Powell St | `-0.009%` | `-0.002%` | **`-2.79%`** | **`-9.63%`** | `85 / 169` |
| **Winnipeg** | `632->631` | `-0.007%` | `-0.04%` | `-0.37%` | `-1.09%` | `253 / 507` |

#### Addition 2 — Combinatorial High-$k$ Simultaneous Closures up to $k = 5$ and $k = 10$ (`results/high_k_closures.csv`)
Where exhaustive $k = 10$ search would require $\binom{|E|}{10} \in [10^{23}, 10^{29}]$ equilibrium solves, iterative AGBD (`select_best_next_closure`, deduplicating serial blocks of identical named streets and verifying $k \in \{1, 3, 5, 10\}$ with `strict_solver`) reveals a universal **Finite Braess Capacity Law** — every city exhibits an optimal closure budget $k^*$ where cumulative savings peak before diminishing returns or saturation set in:
- **Boston, MA ($k^* = 8$):** `-0.0153%` ($k=1$) $\to$ `-0.0451%` ($k=5$) $\to$ **`-0.1011%`** ($k=8$, **6.6× single-edge gain**, **1,913 / 3,826 annual veh-hrs saved**), remaining **`-0.0951%`** at $k=10$ ($\text{RG} = 1.5\times 10^{-6}$).
- **Manhattan, NY ($k^* = 8$):** `-0.0568%` ($k=1$) $\to$ **`-0.1003%`** ($k=5$, $\text{RG} = 7.6\times 10^{-7}$) $\to$ **`-0.1020%`** ($k=8$, **1.8× single-edge gain**, **779 / 1,558 annual veh-hrs saved**), remaining **`-0.0802%`** at $k=10$.
- **Seattle, WA ($k^* = 6$):** `-0.0486%` ($k=1$) $\to$ **`-0.0726%`** ($k=5$, with a super-additive jump when adding Denny Way: `-0.0467%` $\to$ `-0.0726%`!) $\to$ **`-0.0800%`** ($k=6$, **1.65× gain**, **936 / 1,872 annual veh-hrs saved**), remaining **`-0.0538%`** at $k=10$.
- **Pittsburgh, PA ($k^* = 5$):** `-0.0291%` ($k=1$) $\to$ **`-0.0480%`** ($k=5$, **1.65× gain**, $\text{RG} = 7.5\times 10^{-7}$), remaining **`-0.0293%`** at $k=10$.
- **Washington, DC ($k^* = 6$):** `-0.0211%` ($k=1$) $\to$ **`-0.0454%`** ($k=5$) $\to$ **`-0.0461%`** ($k=6$, **2.18× gain**, **1,163 / 2,327 annual veh-hrs saved**), remaining **`-0.0425%`** at $k=10$.
- **Finite-Capacity Saturation in Austin ($k^* = 2$) & Anaheim ($k^* = 3$):** Austin peaks at $k=2$ (`-0.0340%`), remains beneficial through $k=4$ (`-0.0206%`), and flips to penalties at $k=5 \dots 10$ (`+0.023%` to `+0.376%`). Anaheim peaks at $k=3$ (`-0.0564%`, **3,105 / 6,211 annual veh-hrs**), stays beneficial at $k=4$ (`-0.0099%`), and flips positive at $k=5 \dots 10$ (`+0.027%` to `+0.541%`).

---

## Post-v1 Errata & v2 Revision Log (arXiv:2612.48613v2)

Following helpful reader feedback from `crazyAIor` on `arXiv:2612.48613v1` (2027-01-01), we verified and applied four precision fixes (zero changes to code or experimental results):
1. **Theorem 1 & RC-MOBA Uniqueness:** Clarified that Eqs. (5)–(6) are convex (not strictly convex) in individual origin variables $\{\lambda^{(o)}\}$ whenever multiple origins share parallel active cycles, while the **aggregate sensitivity** $\lambda^* = \sum_o \lambda^{(o)*}$ is strictly unique whenever $H \succ 0$ on the aggregate circulation subspace (guaranteed in code via positive damping $H = \mathrm{diag}(t_a'(x_a^*) + \epsilon) \succ 0$).
2. **Bagloee Citation Split:** Split merged Reference `[4]` into Bagloee, Sarvi & Patriksson (2017, *CACAIE* 32(4):319–343, `doi:10.1111/mice.12224`) and Bagloee, Ceder, Sarvi & Asadi (2019, *Transportation Research Part A* 121:251–264, `doi:10.1016/j.tra.2019.01.021`).
3. **Exact Band-Pass Scope:** Aligned Abstract and Section 4.4 with `results/robustness_sweeps.csv`: across all 10 tested networks, peak savings occur strictly in $0.8\times\text{--}1.2\times$, closures hurt at $0.6\times$ in 9 of 10 networks (Eastern Mass. remains beneficial), and flip harmful at $1.4\times$ in 5 of 10 networks.
4. **Table 4 Initialization Caption:** Clarified that Table 4 begins from AGBD's autonomous $k=1$ top selection (Anaheim Link `394->396`, `-0.033%`), whereas Table 3 evaluates the exhaustive single-edge optimum (Link `144->264`, `-0.110%`). Added Acknowledgments thanking `crazyAIor`.

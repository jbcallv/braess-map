# Braess-Map: Differentiable Discovery of Real-World Braess's Paradox Subgraphs

Reproducible research codebase and manuscript artifact for **Adjoint-Guided Braess Discovery (AGBD)** ([arXiv:2612.48613](https://arxiv.org/abs/2612.48613) · [jbcallv.com](https://jbcallv.com) · [paper.pdf](paper.pdf)) — scalable implicit differentiation through Wardrop User Equilibrium to discover verified single-edge and multi-edge ($k = 1 \dots 10$) Braess street closures on classic TNTP benchmarks and real U.S. cities (OpenStreetMap + U.S. Census LODES8).

## Key Results at a Glance
- **Algorithmic Speedup & Recall:** Scores every road in a city in **0.09–1.46 seconds**, achieving **4.6×–38×** single-edge speedups over exhaustive brute force and recovering the **#1 Braess street** in Eastern Massachusetts (`#1/258`), Pittsburgh (`#4/1,403`), and Austin (`#1/1,546`, lifting recall from **0% to 46.2%** via reduced-cost bypass smoothing) while betweenness, effective-resistance, and congestion heuristics score **0/30** on Anaheim and Pittsburgh.
- **Verified Named Street Closures (7 of 8 U.S. Cities):** East 23rd St & Clarkson St (Manhattan: **-1.01%** affected-OD speedup, **-17.0%** peak bottleneck relief), Boren Ave & Fairview Ave (Seattle), North Shore Ramp / Ross St / Forbes Ave (Pittsburgh), Tremont St & Maverick Sq (Boston), 7th St NW/SW & Pennsylvania Ave NW (Washington, DC), Evergreen Ave & West Mary St (Austin), and Powell St (San Francisco).
- **High-$k$ Multi-Edge Scaling ($k = 1 \dots 10$):** Scales citywide savings up to **6.6×** in Boston (`-0.101%`, **1,913–3,826 annual vehicle-hours saved**), **1.8×** in Manhattan (`-0.102%`), and **2.2×** in Washington, DC (`-0.046%`), while revealing a finite optimal closure capacity $k^*$ per city (vs. `+9%` to `+3,085%` gridlock under greedy busiest-street closures).
- **Universal Urban Laws:** Braess traps are **quiet shortcuts feeding loud bottlenecks** (median bottleneck-feed ratio `2.22 vs. 1.73`, $p = 0.0013$, CV ROC-AUC `0.722`) and follow a **rush-hour band-pass window** (`0.8x–1.2x` demand).

---

## One-Command End-to-End Reproduction

### Prerequisites
- Python 3.12+ and [`uv`](https://docs.astral.sh/uv/)

### Install, Test, and Reproduce Everything
```bash
# 1. Install pinned environment (uv.lock)
make install

# 2. Download public TNTP, OpenStreetMap, and U.S. Census LODES8 datasets into data/raw/
uv run python -m braess_map.data.fetch_all

# 3. Verify equilibrium solver and exact adjoint unit tests
make test

# 4. Reproduce ALL experiments, CSVs, and publication PDF/PNG figures end-to-end
make reproduce
```

---

## Repository Structure & Claim Traceability

| Path | Purpose |
| :--- | :--- |
| `config.yaml` | Single source of truth for random seed (`42`), solver tolerances, TNTP specs, and 8 OSM+LODES city configs |
| `DECISIONS.md` | Complete Phase 1–4 research decision log, novelty matrix, method selection rationale, and honest empirical audit |
| `run_all.py` | Single entry point running the full benchmark, local-impact & $k=1\dots10$ additions, and all 5 figures |
| `src/braess_map/data/` | Reproducible ingestion for TNTP (`tntp.py`), OpenStreetMap arterials (`osm.py`), and U.S. Census LODES8 cordon OD demand (`lodes.py`) |
| `src/braess_map/solver/` | Numba-accelerated Bi-Conjugate Frank-Wolfe Wardrop UE solver (`wardrop.py`) and strict OD-connectivity guard (`connectivity.py`) |
| `src/braess_map/discovery/` | Multi-Origin Bush Adjoint & RC-MOBA (`adjoint.py`), continuous relaxation (`relaxation.py`), baselines (`baselines.py`), and verification (`search.py`) |
| `src/braess_map/analysis/` | Demand & BPR-$\beta$ robustness sweeps (`robustness.py`) and topological motif enrichment (`motifs.py`) |
| `src/braess_map/experiments/` | Benchmark runner (`benchmark.py`), $k=1\dots3$ multi-edge study (`multi_edge.py`), local-impact & $k=1\dots10$ (`additions.py`), master pipeline (`pipeline.py`) |
| `src/braess_map/plotting/figures.py` | Programmatic generation of all 5 vector PDF + PNG publication figures directly from `results/*.csv` |
| `results/*.csv` & `motif_classifier.json` | Deterministic raw output tables backing every number in the manuscript |
| `paper.pdf` | Complete compiled publication-ready PDF manuscript with all vector figures and tables |
| `paper/manuscript.md` & `paper/manuscript.tex` | Full publication-ready manuscript sources (Markdown + LaTeX; rebuild via `make paper`) |
| `paper/figures/fig1..fig5.{pdf,png}` | Reproducible publication-grade vector graphics and city street-map visualizations |
| `tests/test_equilibrium_and_adjoint.py` | Automated verification against analytic 4-node Braess, connectivity guard, and Sioux Falls finite differences |

# Multi-Objective Swarm Intelligence Feature Selection for Lightweight Phishing Website Detection

**Course:** JIE42903 — Evolutionary Computing (Group Project)  
**Dataset:** UCI Phishing Websites Dataset (`phishing.csv`, 11,055 rows, 30 integer features in `{-1, 0, 1}`, binary target `result`)  
**Live Dashboard:** *(Add your Streamlit Community Cloud URL here after deploying `app.py`)*

---

## Project Architecture (4 Swarm Algorithms, 1 Shared Pipeline)

All four group algorithms share the exact same stratified 80/20 split (`random_state=42`), deterministic wrapper classifier (`DecisionTreeClassifier(random_state=42)`), cached objective evaluator, and Pareto front extractor in `core.py`.

| Algorithm | Module File | Entry Function | Saved Benchmark Summary | Status |
| :--- | :--- | :--- | :--- | :--- |
| **ABC** — Artificial Bee Colony | `abc.py` | `run_abc(...)` | `results/abc_summary.json` | Completed |
| **PSO** — Particle Swarm Optimization | `pso.py` | `run_pso(...)` | `results/pso_summary.json` | Ready for teammate |
| **ACO** — Ant Colony Optimization | `aco.py` | `run_aco(...)` | `results/aco_summary.json` | Ready for teammate |
| **FA** — Firefly Algorithm | `fa.py` | `run_fa(...)` | `results/fa_summary.json` | Ready for teammate |

---

## Repository Structure

```text
├── core.py                   # Shared data loader, cached fitness evaluator, Pareto extractor, plugin registry
├── abc.py                    # Binary Artificial Bee Colony (implemented from scratch with NumPy)
├── pso.py                    # Teammate template for Binary PSO
├── aco.py                    # Teammate template for ACO
├── fa.py                     # Teammate template for Firefly Algorithm
├── run_abc_experiments.py    # 5-seed x 5-alpha benchmark & 300-DPI figure runner (--algo abc|pso|aco|fa|all)
├── app.py                    # Interactive 4-algorithm Streamlit dashboard
├── phishing.csv              # UCI Phishing Websites Dataset (11,055 x 31)
├── results/                  # Saved CSV tables & standardized <algo>_summary.json files
├── figures/                  # High-resolution (300 DPI) convergence, Pareto & feature frequency figures
├── .streamlit/config.toml    # Custom light research dashboard theme
├── TEAMMATE_GUIDE.md         # Step-by-step plug-in instructions for PSO, ACO & FA teammates
└── requirements.txt          # Python dependencies
```

---

## Quickstart (Local)

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Run the full 11,055-row 5-seed benchmark (defaults to ABC; teammates pass --algo pso|aco|fa)
python run_abc_experiments.py --algo abc

# 3. Launch the interactive Streamlit dashboard
streamlit run app.py
```

---

## Teammate Plug-In Workflow (PSO / ACO / FA)

See **[TEAMMATE_GUIDE.md](TEAMMATE_GUIDE.md)** for full details. In short:
1. Implement `run_pso`, `run_aco`, or `run_fa` in your assigned file (`pso.py`, `aco.py`, or `fa.py`).
2. Set `IS_IMPLEMENTED = True` at the top of your file (no edits to `app.py` needed).
3. Generate your 5-seed Lab Report tables, figures, and summary JSON with one command:
   ```bash
   python run_abc_experiments.py --algo pso   # or aco / fa
   ```
4. Commit and push your `.py` file and `results/<algo>_summary.json` — the live Streamlit dashboard will automatically unlock your algorithm across every tab.

---

## Deploying to Streamlit Community Cloud

1. Push this repository to GitHub (keep `phishing.csv`, `.streamlit/config.toml`, and `results/` committed).
2. Open [share.streamlit.io](https://share.streamlit.io) → **Create app** → select your repository and branch.
3. Set **Main file path** to `app.py` and click **Deploy**.

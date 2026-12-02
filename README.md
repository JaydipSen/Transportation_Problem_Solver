# Transportation Problem Solver

An interactive Streamlit application for solving classical transportation-cost minimization problems. Users can dynamically change the number of sources and destinations, edit every unit transportation cost, and enter supply and demand values.

## Features

- **Balanced and unbalanced problems:** detects unequal total supply and demand and automatically adds a zero-cost dummy source or destination.
- **Initial feasible-solution methods:**
  - North-West Corner Rule
  - Least Cost Method
  - Vogel's Approximation Method (VAM)
- **Optimality improvement:** MODI (u–v) method with reduced-cost calculations and iterative closed-loop allocation adjustments.
- **Degeneracy handling:** builds a spanning-tree basis with zero-valued basic cells when required.
- **Interactive analytics:** allocation and unit-cost heatmaps, stacked shipment and route-cost charts, and an iteration cost chart.
- **Transparency:** route-level shipment/cost breakdown, MODI potentials, reduced-cost matrix, basis cells, and iteration log.
- **Exports:** downloadable Excel workbook and allocation CSV.

## Run locally

Python 3.10 or newer is recommended.

```bash
# 1. Create and activate a virtual environment (optional but recommended)
python -m venv .venv

# Windows PowerShell
.venv\Scripts\Activate.ps1

# macOS / Linux
source .venv/bin/activate

# 2. Install dependencies
pip install -r requirements.txt

# 3. Launch the app
streamlit run app.py
```

Streamlit will print a local URL (usually http://localhost:8501) to open in your browser.

## How to use

1. Set the number of sources and destinations in the sidebar.
2. Edit the cost matrix, source supplies, and destination demands.
3. Choose an initial-solution method.
4. Keep **Optimize initial solution using MODI** enabled to improve the starting solution.
5. Click **Solve transportation problem**.
6. Explore the allocation, charts, MODI details, and export tabs.

The **Load a classic 3 × 4 example** button loads a sample instance when the dimensions are 3 sources and 4 destinations. If other dimensions are selected, it loads the available leading portion of the example; adjust the remaining values as desired.

## Mathematical model

For `m` sources and `n` destinations, let `c[i,j]` be the unit shipping cost and `x[i,j]` the quantity shipped.

Minimize:

\[
Z = \sum_{i=1}^{m}\sum_{j=1}^{n} c_{ij}x_{ij}
\]

Subject to each source's supply and each destination's demand being met:

\[
\sum_{j=1}^{n}x_{ij}=s_i,\qquad
\sum_{i=1}^{m}x_{ij}=d_j,\qquad
x_{ij}\geq 0.
\]

For an unbalanced problem, the app adds a dummy row or column with zero costs to make total supply equal total demand.

## Important assumptions and limitations

- This implementation solves the standard **continuous, single-commodity transportation problem**.
- Costs, supplies, and demands must be finite and non-negative.
- Dummy-route costs are assumed to be zero. If unmet demand or unused supply has a penalty, model that explicitly by changing the relevant dummy costs in a future extension.
- Prohibited routes, capacity bounds on individual routes, multiple commodities, fixed charges, and integer-only shipment requirements are not currently modeled.
- MODI uses floating-point arithmetic and a 500-iteration safety limit. For unusually ill-conditioned or very large instances, independently validate the result with a dedicated optimization solver.
- When multiple optimal solutions exist, the app may return one of them.

## Suggested GitHub repository description

**Interactive Streamlit app for transportation-cost optimization using North-West Corner, Least Cost, Vogel's Approximation (VAM), and MODI methods. Supports dynamic balanced/unbalanced problems, automatic dummy rows/columns, visual analytics, and Excel/CSV exports.**

## Suggested GitHub topics

`streamlit` `operations-research` `transportation-problem` `linear-programming` `optimization` `vogel-approximation` `modi-method` `python` `plotly`

## Deploy on Streamlit Community Cloud

1. Push `app.py`, `requirements.txt`, and `README.md` to a GitHub repository.
2. Sign in to Streamlit Community Cloud and connect your GitHub account.
3. Create an app, select the repository and branch, and set the main file path to `app.py`.
4. Deploy. The dependencies are installed from `requirements.txt`.

## License

Choose a license before publishing (for example, MIT) and add a `LICENSE` file if you want others to reuse the project under explicit terms.

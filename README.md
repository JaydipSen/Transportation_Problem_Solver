# Transportation Problem Solver

An interactive Streamlit application for solving classical transportation problems in Operations Research. It supports balanced and unbalanced transportation models, dynamically editable source/destination dimensions, initial feasible solution methods, MODI optimization, rich visual analytics, and CSV exports.

## Features

- **Dynamic model size:** configure 1–12 sources and 1–12 destinations.
- **Editable cost matrix:** set the unit transportation cost for every source–destination route.
- **Editable constraints:** change each source's supply and each destination's demand.
- **Balanced and unbalanced models:** automatically adds a zero-cost dummy destination when supply exceeds demand, or a zero-cost dummy source when demand exceeds supply.
- **Initial feasible solutions:**
  - North-West Corner Rule (NWCR)
  - Vogel's Approximation Method (VAM)
- **Optimization:** MODI (u-v) method improves the selected initial solution while negative reduced costs remain.
- **Visual analytics:** allocation heatmap, unit-cost heatmap, source/destination shipment comparison, supply utilization, demand fulfilment, route cost contribution, and optimization cost history.
- **Result tables:** initial allocation, final allocation, and route-by-route shipment plan.
- **Downloads:** export the final allocation, route plan, and optimization history as CSV files.
- **Input validation:** checks finite, non-negative costs, supply and demand.

## Mathematical model

For `m` sources and `n` destinations, let:

- `c[i,j]` be the unit cost of shipping from source `i` to destination `j`.
- `x[i,j]` be the quantity shipped on that route.
- `s[i]` be the supply available at source `i`.
- `d[j]` be the demand required at destination `j`.

The objective is to minimize total transportation cost:

\[
\min Z = \sum_{i=1}^{m}\sum_{j=1}^{n} c_{ij}x_{ij}
\]

Subject to source supply constraints:

\[
\sum_{j=1}^{n}x_{ij}=s_i \quad \forall i
\]

Destination demand constraints:

\[
\sum_{i=1}^{m}x_{ij}=d_j \quad \forall j
\]

and non-negativity:

\[
x_{ij}\geq 0
\]

When total supply and total demand differ, the application balances the tableau with a dummy row or column whose unit costs are zero. The dummy allocation represents unused supply or unmet demand in the original formulation.

## Methods

### North-West Corner Rule

Begins at the top-left cell and allocates the minimum of the remaining row supply and column demand. It proceeds across the tableau as supply or demand is exhausted. It is straightforward but does not use route costs when constructing the initial solution.

### Vogel's Approximation Method

Computes a penalty for each active row and column as the difference between its two smallest remaining costs. It selects the largest penalty and allocates as much as possible to the least-cost cell in that row or column. VAM often gives a better starting solution than NWCR, but it is still an initial-solution heuristic.

### MODI (u-v) method

Uses row and column potentials for basic cells and evaluates the reduced cost of non-basic cells:

\[
\Delta_{ij}=c_{ij}-u_i-v_j
\]

If all non-basic reduced costs are non-negative, the current feasible solution is optimal for the balanced transportation model. Otherwise, a negative reduced-cost cell enters the basis and a closed-loop pivot improves the solution. The implementation completes a spanning-tree basis with zero-valued basic cells when needed to accommodate degeneracy.

## Installation

Python 3.9 or later is recommended.

```bash
git clone https://github.com/<your-username>/<your-repository>.git
cd <your-repository>
python -m venv .venv
```

Activate the environment:

**Windows PowerShell**
```powershell
.venv\Scripts\Activate.ps1
```

**macOS / Linux**
```bash
source .venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

## Run locally

```bash
streamlit run app.py
```

Streamlit will print a local URL, usually `http://localhost:8501`.

## Deploy on Streamlit Community Cloud

1. Push `app.py`, `requirements.txt`, and `README.md` to a GitHub repository.
2. Sign in to Streamlit Community Cloud.
3. Create a new app and select the repository and branch.
4. Set the main file path to `app.py`.
5. Deploy.

## Repository structure

```text
transportation-problem-solver/
├── app.py
├── requirements.txt
└── README.md
```

## Assumptions and limitations

- One homogeneous commodity is transported.
- Shipments are divisible and route costs are linear and constant per unit.
- All supply and demand values are known and non-negative.
- Route capacities, fixed charges, multiple commodities, prohibited routes, and integer shipment constraints are not modeled.
- Dummy routes have zero unit cost by convention in this educational implementation. If a dummy route should carry a penalty, modify its cost in the balancing logic.
- MODI uses a finite iteration cap as a safeguard. For high-stakes or unusually degenerate instances, independently validate the result with a trusted linear-programming solver.

## Suggested GitHub topics

`operations-research` · `transportation-problem` · `linear-programming` · `optimization` · `streamlit` · `python` · `vogel-approximation-method` · `north-west-corner-rule` · `modi-method` · `decision-science`

## GitHub repository short description

Interactive Streamlit app to solve balanced and unbalanced transportation problems using the North-West Corner Rule, Vogel's Approximation Method, and MODI optimization, with dynamic inputs, visual analytics, and CSV exports.

## License

Add a license file that matches how you intend others to use, modify, and distribute this project.

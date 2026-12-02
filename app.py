import io
import math
from collections import deque

import numpy as np
import pandas as pd
import streamlit as st

# Plotly is an optional enhancement. The app falls back to Streamlit's
# native charts if Plotly is not installed in the deployment environment.
try:
    import plotly.express as px
    PLOTLY_AVAILABLE = True
except ImportError:
    px = None
    PLOTLY_AVAILABLE = False


st.set_page_config(page_title="Transportation Problem Solver", page_icon="🚚", layout="wide")

# ----------------------------- Core optimization -----------------------------
def balance_problem(cost, supply, demand):
    cost = np.asarray(cost, dtype=float)
    supply = np.asarray(supply, dtype=float).copy()
    demand = np.asarray(demand, dtype=float).copy()
    m, n = cost.shape
    total_s, total_d = supply.sum(), demand.sum()
    info = None
    if total_s > total_d + 1e-9:
        cost = np.column_stack([cost, np.zeros(m)])
        demand = np.append(demand, total_s - total_d)
        info = f"Added a dummy destination with demand {total_s-total_d:g} (zero transportation cost)."
    elif total_d > total_s + 1e-9:
        cost = np.vstack([cost, np.zeros((1, n))])
        supply = np.append(supply, total_d - total_s)
        info = f"Added a dummy source with supply {total_d-total_s:g} (zero transportation cost)."
    return cost, supply, demand, info


def initial_solution(cost, supply, demand, method):
    c = np.asarray(cost, dtype=float)
    s, d = supply.copy().astype(float), demand.copy().astype(float)
    m, n = c.shape
    x = np.zeros((m, n), dtype=float)
    active_r, active_c = set(range(m)), set(range(n))

    def allocate(i, j):
        q = min(s[i], d[j])
        x[i, j] += q
        s[i] -= q
        d[j] -= q
        if s[i] <= 1e-9:
            active_r.discard(i)
        if d[j] <= 1e-9:
            active_c.discard(j)

    if method == "North-West Corner":
        i = j = 0
        while i < m and j < n:
            q = min(s[i], d[j])
            x[i, j] += q
            s[i] -= q
            d[j] -= q
            row_done, col_done = s[i] <= 1e-9, d[j] <= 1e-9
            if row_done and col_done:
                i += 1
                j += 1
            elif row_done:
                i += 1
            else:
                j += 1

    elif method == "Least Cost":
        while active_r and active_c:
            i, j = min(
                ((i, j) for i in active_r for j in active_c),
                key=lambda z: (c[z], z[0], z[1])
            )
            allocate(i, j)

    elif method == "Vogel's Approximation":
        while active_r and active_c:
            candidates = []
            for i in active_r:
                vals = sorted(c[i, j] for j in active_c)
                penalty = vals[1] - vals[0] if len(vals) > 1 else vals[0]
                minj = min(active_c, key=lambda j: (c[i, j], j))
                candidates.append((penalty, -c[i, minj], "r", i, minj))
            for j in active_c:
                vals = sorted(c[i, j] for i in active_r)
                penalty = vals[1] - vals[0] if len(vals) > 1 else vals[0]
                mini = min(active_r, key=lambda i: (c[i, j], i))
                candidates.append((penalty, -c[mini, j], "c", j, mini))
            _, _, kind, idx, other = max(candidates)
            if kind == "r":
                allocate(idx, other)
            else:
                allocate(other, idx)
    else:
        raise ValueError("Unknown initial method")
    return x


def complete_basis(x, m, n):
    """Create a spanning-tree basis (m+n-1 cells), adding zero basic cells if needed."""
    parent = list(range(m + n))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra == rb:
            return False
        parent[ra] = rb
        return True

    basis = set()
    positive = [(i, j) for i in range(m) for j in range(n) if x[i, j] > 1e-9]
    for i, j in positive:
        if union(i, m + j):
            basis.add((i, j))
    # A feasible allocation's positive cells form a forest; connect its components.
    for i in range(m):
        for j in range(n):
            if len(basis) == m + n - 1:
                break
            if (i, j) not in basis and union(i, m + j):
                basis.add((i, j))
        if len(basis) == m + n - 1:
            break
    if len(basis) != m + n - 1:
        raise RuntimeError("Could not construct a valid MODI basis.")
    return basis


def potentials(cost, basis):
    m, n = cost.shape
    u, v = [None] * m, [None] * n
    u[0] = 0.0
    changed = True
    while changed:
        changed = False
        for i, j in basis:
            if u[i] is not None and v[j] is None:
                v[j] = cost[i, j] - u[i]
                changed = True
            elif v[j] is not None and u[i] is None:
                u[i] = cost[i, j] - v[j]
                changed = True
    # A valid tree basis should connect all row/column nodes.
    if any(z is None for z in u + v):
        raise RuntimeError("MODI basis is disconnected.")
    return np.array(u), np.array(v)


def tree_path(basis, start, target, m):
    """Find unique path in the basis tree between row node and column node."""
    adj = {}
    for i, j in basis:
        a, b = i, m + j
        adj.setdefault(a, []).append((b, (i, j)))
        adj.setdefault(b, []).append((a, (i, j)))
    q = deque([start])
    prev = {start: None}
    edge_to = {}
    while q:
        node = q.popleft()
        if node == target:
            break
        for nxt, edge in adj.get(node, []):
            if nxt not in prev:
                prev[nxt] = node
                edge_to[nxt] = edge
                q.append(nxt)
    if target not in prev:
        raise RuntimeError("No cycle path found in MODI basis.")
    path = []
    cur = target
    while cur != start:
        path.append(edge_to[cur])
        cur = prev[cur]
    path.reverse()
    return path


def modi_optimize(cost, allocation, max_iterations=500):
    c = np.asarray(cost, dtype=float)
    x = allocation.copy().astype(float)
    m, n = c.shape
    basis = complete_basis(x, m, n)
    history = []
    for iteration in range(max_iterations):
        u, v = potentials(c, basis)
        reduced = c - u[:, None] - v[None, :]
        candidates = [(reduced[i, j], i, j) for i in range(m) for j in range(n) if (i, j) not in basis]
        if not candidates:
            break
        delta, ei, ej = min(candidates, key=lambda z: (z[0], z[1], z[2]))
        total = float(np.sum(x * c))
        history.append({"Iteration": iteration, "Total cost": total, "Most negative reduced cost": float(delta)})
        if delta >= -1e-9:
            break

        path = tree_path(basis, ei, m + ej, m)
        # The entering cell is '+'; path edges alternate '-', '+', ... from the column end.
        minus_edges = path[0::2]
        theta = min(x[i, j] for i, j in minus_edges)
        x[ei, ej] += theta
        for k, (i, j) in enumerate(path):
            x[i, j] += -theta if k % 2 == 0 else theta

        # Remove one zero-valued minus edge to retain a tree basis; deterministic tie-break.
        leaving_candidates = [(i, j) for i, j in minus_edges if x[i, j] <= 1e-9]
        leaving = sorted(leaving_candidates)[0]
        x[np.abs(x) < 1e-9] = 0.0
        basis.add((ei, ej))
        basis.remove(leaving)
    else:
        raise RuntimeError(f"MODI stopped after reaching the {max_iterations}-iteration limit.")

    u, v = potentials(c, basis)
    reduced = c - u[:, None] - v[None, :]
    history.append({"Iteration": len(history), "Total cost": float(np.sum(x*c)),
                    "Most negative reduced cost": float(np.min(reduced[[[ (i,j) not in basis for j in range(n)] for i in range(m) ]])) if len(basis) < m*n else 0.0})
    return x, basis, u, v, reduced, pd.DataFrame(history)


def allocation_table(x, row_names, col_names):
    return pd.DataFrame(x, index=row_names, columns=col_names)


def money(v):
    return f"{v:,.2f}"


# ---------------------------------- Interface ---------------------------------
st.title("🚚 Transportation Problem Solver")
st.markdown(
    "Build and solve **balanced or unbalanced transportation models**. Generate an initial feasible plan "
    "with North-West Corner, Least Cost, or Vogel's Approximation, then improve it with the **MODI (u–v) method**."
)
st.caption("Supports editable problem dimensions, costs, supply and demand, dummy rows/columns, optimality checks, and interactive charts.")

with st.sidebar:
    st.header("Problem setup")
    m = st.number_input("Number of sources", min_value=1, max_value=12, value=3, step=1)
    n = st.number_input("Number of destinations", min_value=1, max_value=12, value=4, step=1)
    st.divider()
    st.subheader("Starting method")
    method = st.selectbox("Initial feasible solution", ["Vogel's Approximation", "North-West Corner", "Least Cost"])
    optimize = st.checkbox("Optimize initial solution using MODI", value=True)
    st.caption("MODI is a minimization method. All unit costs must be finite and non-negative.")
    st.divider()
    st.subheader("Example data")
    if st.button("Load a classic 3 × 4 example", use_container_width=True):
        st.session_state["load_example"] = True

default_cost = np.array([[19, 30, 50, 10], [70, 30, 40, 60], [40, 8, 70, 20]], dtype=float)
default_supply = [7, 9, 18]
default_demand = [5, 8, 7, 14]
if st.session_state.pop("load_example", False):
    example_cost = np.ones((m, n), dtype=float)
    example_supply = np.ones(m, dtype=float)
    example_demand = np.ones(n, dtype=float)
    example_cost[:min(m, 3), :min(n, 4)] = default_cost[:min(m, 3), :min(n, 4)]
    example_supply[:min(m, 3)] = default_supply[:min(m, 3)]
    example_demand[:min(n, 4)] = default_demand[:min(n, 4)]
    st.session_state["cost_df"] = pd.DataFrame(example_cost, columns=[f"Destination {j+1}" for j in range(n)], index=[f"Source {i+1}" for i in range(m)])
    st.session_state["supply_df"] = pd.DataFrame({"Supply": example_supply}, index=[f"Source {i+1}" for i in range(m)])
    st.session_state["demand_df"] = pd.DataFrame({"Demand": example_demand}, index=[f"Destination {j+1}" for j in range(n)])

rows = [f"Source {i+1}" for i in range(m)]
cols = [f"Destination {j+1}" for j in range(n)]
cost_default = pd.DataFrame(np.ones((m, n), dtype=float), index=rows, columns=cols)
supply_default = pd.DataFrame({"Supply": np.ones(m, dtype=float)}, index=rows)
demand_default = pd.DataFrame({"Demand": np.ones(n, dtype=float)}, index=cols)

# Reset editor state if dimensions changed.
shape_key = (m, n)
if st.session_state.get("shape_key") != shape_key:
    st.session_state["shape_key"] = shape_key
    st.session_state["cost_df"] = cost_default
    st.session_state["supply_df"] = supply_default
    st.session_state["demand_df"] = demand_default

st.subheader("1. Enter transportation data")
left, right = st.columns([1.7, 1])
with left:
    st.markdown("**Unit transportation costs**")
    cost_df = st.data_editor(st.session_state["cost_df"], key="cost_editor", num_rows="fixed", use_container_width=True)
    st.session_state["cost_df"] = cost_df
with right:
    st.markdown("**Supply at each source**")
    supply_df = st.data_editor(st.session_state["supply_df"], key="supply_editor", num_rows="fixed", use_container_width=True)
    st.session_state["supply_df"] = supply_df
    st.markdown("**Demand at each destination**")
    demand_df = st.data_editor(st.session_state["demand_df"], key="demand_editor", num_rows="fixed", use_container_width=True)
    st.session_state["demand_df"] = demand_df

try:
    cost = cost_df.to_numpy(dtype=float)
    supply = supply_df["Supply"].to_numpy(dtype=float)
    demand = demand_df["Demand"].to_numpy(dtype=float)
    valid = (np.isfinite(cost).all() and np.isfinite(supply).all() and np.isfinite(demand).all()
             and (cost >= 0).all() and (supply >= 0).all() and (demand >= 0).all())
except Exception:
    valid = False

if not valid:
    st.error("Please enter only finite, non-negative numeric costs, supplies, and demands.")
    st.stop()
if supply.sum() <= 0 or demand.sum() <= 0:
    st.error("Total supply and total demand must both be greater than zero.")
    st.stop()

total_supply, total_demand = float(supply.sum()), float(demand.sum())
k1, k2, k3 = st.columns(3)
k1.metric("Total supply", f"{total_supply:,.2f}")
k2.metric("Total demand", f"{total_demand:,.2f}")
k3.metric("Status", "Balanced" if math.isclose(total_supply, total_demand, abs_tol=1e-8) else "Unbalanced")
if not math.isclose(total_supply, total_demand, abs_tol=1e-8):
    st.info("The model is unbalanced. The solver will add a zero-cost dummy source or destination automatically.")

solve = st.button("⚙️ Solve transportation problem", type="primary", use_container_width=True)
if solve:
    try:
        balanced_cost, balanced_supply, balanced_demand, balance_note = balance_problem(cost, supply, demand)
        source_names = rows.copy()
        destination_names = cols.copy()
        if len(balanced_supply) > len(rows):
            source_names.append("Dummy source")
        if len(balanced_demand) > len(cols):
            destination_names.append("Dummy destination")

        initial = initial_solution(balanced_cost, balanced_supply, balanced_demand, method)
        initial_basis = complete_basis(initial, *initial.shape)
        final = initial.copy()
        basis, u, v, reduced = initial_basis, None, None, None
        history = pd.DataFrame([{"Iteration": 0, "Total cost": float(np.sum(initial*balanced_cost)),
                                 "Most negative reduced cost": np.nan}])
        if optimize:
            final, basis, u, v, reduced, history = modi_optimize(balanced_cost, initial)
        else:
            u, v = potentials(balanced_cost, basis)
            reduced = balanced_cost - u[:, None] - v[None, :]
        st.session_state["solution"] = {
            "cost": balanced_cost, "supply": balanced_supply, "demand": balanced_demand,
            "initial": initial, "final": final, "basis": basis, "u": u, "v": v,
            "reduced": reduced, "history": history, "source_names": source_names,
            "destination_names": destination_names, "balance_note": balance_note,
            "method": method, "optimized": optimize
        }
    except Exception as exc:
        st.error(f"Could not solve this instance: {exc}")
        st.stop()

if "solution" not in st.session_state:
    st.info("Edit the tables above and click **Solve transportation problem** to calculate a plan.")
    st.stop()

sol = st.session_state["solution"]
# Avoid showing an old solution after edits: explicit solve button reruns the calculation.
if sol["balance_note"]:
    st.warning(sol["balance_note"])

c = sol["cost"]
x0, x = sol["initial"], sol["final"]
sn, dn = sol["source_names"], sol["destination_names"]
cost_initial, cost_final = float(np.sum(x0*c)), float(np.sum(x*c))
st.subheader("2. Solution summary")
a, b, d, e = st.columns(4)
a.metric("Initial solution cost", money(cost_initial))
b.metric("Final transportation cost", money(cost_final), delta=f"{cost_initial-cost_final:,.2f} saved", delta_color="normal")
d.metric("Units shipped", f"{x.sum():,.2f}")
e.metric("Occupied routes", int(np.count_nonzero(x > 1e-9)))
if sol["optimized"]:
    st.success("MODI optimization completed. The final solution satisfies the MODI optimality condition (all non-basic reduced costs are non-negative within tolerance).")
else:
    st.info("MODI optimization was not requested. The displayed plan is an initial feasible solution, not necessarily optimal.")

tabs = st.tabs(["📦 Allocation plan", "📊 Visual analytics", "🧮 MODI details", "📄 Download & notes"])

with tabs[0]:
    st.markdown("**Final shipment quantities**")
    alloc_df = allocation_table(x, sn, dn)
    st.dataframe(alloc_df, use_container_width=True)
    st.markdown("**Route-by-route cost calculation**")
    detail = []
    for i in range(len(sn)):
        for j in range(len(dn)):
            if x[i, j] > 1e-9:
                detail.append({"From": sn[i], "To": dn[j], "Units": x[i,j], "Unit cost": c[i,j], "Route cost": x[i,j]*c[i,j]})
    detail_df = pd.DataFrame(detail)
    st.dataframe(detail_df, use_container_width=True)
    st.markdown(f"**Total minimum transportation cost: {money(cost_final)}**" if sol["optimized"] else f"**Current transportation cost: {money(cost_final)}**")

    with st.expander("Compare initial and final allocations"):
        compare = pd.DataFrame({
            "Initial units": x0.flatten(),
            "Final units": x.flatten(),
            "Unit cost": c.flatten(),
            "Initial route cost": (x0*c).flatten(),
            "Final route cost": (x*c).flatten()
        }, index=[f"{sn[i]} → {dn[j]}" for i in range(len(sn)) for j in range(len(dn))])
        st.dataframe(compare, use_container_width=True)

with tabs[1]:
    st.markdown("**Allocation heatmap**")
    route_df = detail_df.copy()
    if PLOTLY_AVAILABLE:
        fig = px.imshow(x, x=dn, y=sn, text_auto=".2f", aspect="auto", color_continuous_scale="Blues",
                        labels={"x":"Destination", "y":"Source", "color":"Units"})
        st.plotly_chart(fig, use_container_width=True)
        col_a, col_b = st.columns(2)
        with col_a:
            fig2 = px.bar(route_df, x="To", y="Units", color="From", barmode="stack", title="Shipments by destination")
            st.plotly_chart(fig2, use_container_width=True)
        with col_b:
            fig3 = px.bar(route_df, x="From", y="Route cost", color="To", barmode="stack", title="Transportation cost by source")
            st.plotly_chart(fig3, use_container_width=True)
        fig4 = px.imshow(c, x=dn, y=sn, text_auto=".2f", aspect="auto", color_continuous_scale="YlOrRd",
                         labels={"x":"Destination", "y":"Source", "color":"Unit cost"}, title="Unit-cost matrix")
        st.plotly_chart(fig4, use_container_width=True)
        if len(history := sol["history"]) > 1:
            fig5 = px.line(history, x="Iteration", y="Total cost", markers=True, title="Cost improvement across MODI iterations")
            st.plotly_chart(fig5, use_container_width=True)
        else:
            st.caption("The iteration-cost chart appears when MODI performs one or more improvement iterations.")
    else:
        st.info("Plotly is not installed in this deployment. Showing compatible Streamlit-native charts instead.")
        st.markdown("**Allocation matrix (heatmap data)**")
        st.dataframe(pd.DataFrame(x, index=sn, columns=dn).style.format("{:,.2f}"), use_container_width=True)
        st.markdown("**Unit-cost matrix**")
        st.dataframe(pd.DataFrame(c, index=sn, columns=dn).style.format("{:,.2f}"), use_container_width=True)
        col_a, col_b = st.columns(2)
        with col_a:
            st.markdown("**Shipments by destination**")
            shipment_chart = route_df.pivot_table(index="To", columns="From", values="Units", aggfunc="sum", fill_value=0)
            st.bar_chart(shipment_chart)
        with col_b:
            st.markdown("**Transportation cost by source**")
            cost_chart = route_df.pivot_table(index="From", columns="To", values="Route cost", aggfunc="sum", fill_value=0)
            st.bar_chart(cost_chart)
        if len(sol["history"]) > 1:
            st.markdown("**Cost improvement across MODI iterations**")
            st.line_chart(sol["history"].set_index("Iteration")[["Total cost"]])

with tabs[2]:
    st.markdown("**MODI potentials and reduced costs**")
    st.write("For each basic cell, MODI determines row and column potentials using `uᵢ + vⱼ = cᵢⱼ`. "
             "For every non-basic cell, the reduced cost is `Δᵢⱼ = cᵢⱼ − uᵢ − vⱼ`. "
             "For a minimization problem, all reduced costs must be non-negative at optimality.")
    pot_df = pd.DataFrame([sol["u"], sol["v"]], index=["Row potentials (u)", "Column potentials (v)"],
                          columns=sn if len(sn)==len(sol["u"]) else [f"u{i+1}" for i in range(len(sol["u"]))])
    st.write("Row potentials:", pd.DataFrame({"Source": sn, "u": sol["u"]}).set_index("Source"))
    st.write("Column potentials:", pd.DataFrame({"Destination": dn, "v": sol["v"]}).set_index("Destination"))
    red_df = pd.DataFrame(sol["reduced"], index=sn, columns=dn)
    st.markdown("**Reduced-cost matrix (Δ)**")
    st.dataframe(red_df, use_container_width=True)
    st.caption("Basic cells are part of the spanning-tree basis; zero allocations may be basic in degenerate cases.")
    st.markdown("**MODI iteration log**")
    st.dataframe(sol["history"], use_container_width=True)
    st.markdown("**Basis cells**")
    basis_rows = [{"Source": sn[i], "Destination": dn[j], "Allocation": x[i,j], "Unit cost": c[i,j]} for i,j in sorted(sol["basis"])]
    st.dataframe(pd.DataFrame(basis_rows), use_container_width=True)

with tabs[3]:
    st.markdown("**Export results**")
    # Excel export is optional at runtime: if openpyxl is missing, keep the app
    # usable and still provide the CSV export below.
    try:
        export = io.BytesIO()
        with pd.ExcelWriter(export, engine="openpyxl") as writer:
            pd.DataFrame(c, index=sn, columns=dn).to_excel(writer, sheet_name="Cost matrix")
            pd.DataFrame({"Supply": sol["supply"]}, index=sn).to_excel(writer, sheet_name="Supply")
            pd.DataFrame({"Demand": sol["demand"]}, index=dn).to_excel(writer, sheet_name="Demand")
            alloc_df.to_excel(writer, sheet_name="Final allocation")
            detail_df.to_excel(writer, sheet_name="Route costs", index=False)
            sol["history"].to_excel(writer, sheet_name="MODI iterations", index=False)
            red_df.to_excel(writer, sheet_name="Reduced costs")
        st.download_button("⬇️ Download complete solution (Excel)", data=export.getvalue(),
                           file_name="transportation_solution.xlsx",
                           mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")
    except (ImportError, ModuleNotFoundError) as exc:
        st.warning("Excel export is unavailable because openpyxl is not installed in this deployment. "
                   "Add `openpyxl>=3.1.5` to requirements.txt and redeploy. CSV export remains available.")
    csv = alloc_df.to_csv().encode("utf-8")
    st.download_button("⬇️ Download allocation matrix (CSV)", data=csv,
                       file_name="transportation_allocation.csv", mime="text/csv")
    st.markdown("**Method notes**")
    st.markdown("""
    - **North-West Corner Rule:** allocates as much as possible starting at the top-left cell, moving right or down as supply/demand is exhausted.
    - **Least Cost Method:** repeatedly selects the lowest-cost available route.
    - **Vogel's Approximation Method (VAM):** uses row/column penalties (difference between the two smallest available costs) to guide allocations.
    - **MODI / u–v method:** tests an initial basic feasible solution and improves it using closed-loop adjustments until no negative reduced costs remain.
    - **Unbalanced models:** a dummy source or destination is added automatically, with zero unit cost, to balance total supply and demand.
    - **Degeneracy:** zero-valued basic cells are included when needed so the MODI basis contains `m + n − 1` cells.
    """)

st.divider()
st.caption("Educational decision-support tool. Verify assumptions (especially dummy-route costs, prohibited routes, and any special constraints) before using a plan operationally.")

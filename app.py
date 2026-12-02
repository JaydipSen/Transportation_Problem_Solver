import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

st.set_page_config(page_title="Transportation Problem Solver", page_icon="🚚", layout="wide")

# ----------------------------- Optimization engine -----------------------------
def balance_problem(costs, supply, demand):
    costs = np.asarray(costs, dtype=float).copy()
    supply = np.asarray(supply, dtype=float).copy()
    demand = np.asarray(demand, dtype=float).copy()
    total_s, total_d = supply.sum(), demand.sum()
    added = None
    if np.isclose(total_s, total_d):
        return costs, supply, demand, added
    if total_s > total_d:
        costs = np.column_stack([costs, np.zeros(len(supply))])
        demand = np.append(demand, total_s - total_d)
        added = "Dummy destination"
    else:
        costs = np.vstack([costs, np.zeros(len(demand))])
        supply = np.append(supply, total_d - total_s)
        added = "Dummy source"
    return costs, supply, demand, added


def nw_corner(supply, demand):
    s, d = supply.copy().astype(float), demand.copy().astype(float)
    m, n = len(s), len(d)
    x = np.zeros((m, n))
    i = j = 0
    while i < m and j < n:
        q = min(s[i], d[j])
        x[i, j] = q
        s[i] -= q
        d[j] -= q
        row_done, col_done = np.isclose(s[i], 0), np.isclose(d[j], 0)
        if row_done and col_done:
            # Move diagonally; degeneracy is handled when a basis is constructed.
            i += 1
            j += 1
        elif row_done:
            i += 1
        else:
            j += 1
    return x


def vogel(costs, supply, demand):
    costs = np.asarray(costs, float)
    s, d = supply.copy().astype(float), demand.copy().astype(float)
    m, n = costs.shape
    x = np.zeros((m, n))
    active_r, active_c = set(range(m)), set(range(n))
    while active_r and active_c:
        candidates = []
        for i in active_r:
            vals = sorted(costs[i, j] for j in active_c)
            penalty = vals[1] - vals[0] if len(vals) >= 2 else vals[0]
            candidates.append((penalty, "r", i))
        for j in active_c:
            vals = sorted(costs[i, j] for i in active_r)
            penalty = vals[1] - vals[0] if len(vals) >= 2 else vals[0]
            candidates.append((penalty, "c", j))
        _, typ, idx = max(candidates, key=lambda z: (z[0], z[1] == "r"))
        if typ == "r":
            i = idx
            j = min(active_c, key=lambda jj: costs[i, jj])
        else:
            j = idx
            i = min(active_r, key=lambda ii: costs[ii, j])
        q = min(s[i], d[j])
        x[i, j] += q
        s[i] -= q
        d[j] -= q
        if np.isclose(s[i], 0):
            active_r.remove(i)
        if np.isclose(d[j], 0):
            active_c.remove(j)
    return x


def find_path(basis, start, end, m, n):
    # Bipartite graph: row nodes 0..m-1, column nodes m..m+n-1.
    adj = {k: [] for k in range(m+n)}
    for i, j in basis:
        a, b = i, m+j
        adj[a].append(b); adj[b].append(a)
    src, dst = start[0], m + start[1]
    parent = {src: None}
    stack = [src]
    while stack:
        u = stack.pop()
        if u == dst:
            break
        for v in adj[u]:
            if v not in parent:
                parent[v] = u
                stack.append(v)
    if dst not in parent:
        return None
    nodes, cur = [], dst
    while cur is not None:
        nodes.append(cur); cur = parent[cur]
    nodes.reverse()
    return [(nodes[k], nodes[k+1]) for k in range(len(nodes)-1)]


def complete_basis(x, costs):
    m, n = x.shape
    basis = {(i, j) for i in range(m) for j in range(n) if x[i, j] > 1e-9}
    # Add zero basic cells only when they connect two currently separate components.
    parent = list(range(m+n))
    def root(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a
    def union(a, b):
        ra, rb = root(a), root(b)
        if ra == rb: return False
        parent[ra] = rb
        return True
    for i, j in basis:
        union(i, m+j)
    for _, i, j in sorted((costs[i,j], i, j) for i in range(m) for j in range(n)):
        if len(basis) >= m+n-1: break
        if union(i, m+j):
            basis.add((i,j))
    return basis


def modi(costs, initial, max_iterations=500):
    """MODI (u-v) optimization for a feasible transportation allocation."""
    c = np.asarray(costs, float)
    x = np.asarray(initial, float).copy()
    m, n = x.shape
    history = [{"iteration": 0, "cost": float((x*c).sum()), "label": "Initial solution"}]
    for it in range(1, max_iterations+1):
        basis = complete_basis(x, c)
        u, v = [None]*m, [None]*n
        u[0] = 0.0
        changed = True
        while changed:
            changed = False
            for i, j in basis:
                if u[i] is not None and v[j] is None:
                    v[j] = c[i,j] - u[i]; changed = True
                elif v[j] is not None and u[i] is None:
                    u[i] = c[i,j] - v[j]; changed = True
        # Defensive completion for disconnected numerical edge cases.
        if any(z is None for z in u+v):
            for i in range(m):
                if u[i] is None: u[i] = 0.0
            for j in range(n):
                if v[j] is None: v[j] = 0.0
        reduced = c - np.array(u)[:,None] - np.array(v)[None,:]
        nonbasic = [(reduced[i,j], i, j) for i in range(m) for j in range(n)
                    if (i,j) not in basis]
        if not nonbasic:
            break
        delta, ei, ej = min(nonbasic, key=lambda z: z[0])
        if delta >= -1e-9:
            break
        path_edges = find_path(basis, (ei,ej), (ei,ej), m, n)
        # Find the unique tree path between row ei and column ej.
        if path_edges is None:
            break
        nodes = [ei]
        for a,b in path_edges:
            nodes.append(b if nodes[-1] == a else a)
        cycle = [(ei,ej)]
        for k in range(len(nodes)-1):
            a,b = nodes[k], nodes[k+1]
            if a < m and b >= m: cycle.append((a,b-m))
            elif b < m and a >= m: cycle.append((b,a-m))
        # Path alternates row/column edges. The entering cell is plus; path starts
        # at its row and ends at its column, so the first path edge is minus.
        minus_cells = cycle[1::2]
        if not minus_cells:
            break
        theta = min(x[i,j] for i,j in minus_cells)
        # Apply alternating signs: entering +, next -, next +, ...
        for k, (i,j) in enumerate(cycle):
            x[i,j] += theta if k % 2 == 0 else -theta
            if abs(x[i,j]) < 1e-9: x[i,j] = 0.0
        history.append({"iteration": it, "cost": float((x*c).sum()), "label": f"MODI pivot {it}"})
    return x, history


def transportation_cost(x, costs):
    return float(np.sum(np.asarray(x) * np.asarray(costs)))


def validate_inputs(cost_df, supply, demand):
    costs = cost_df.to_numpy(dtype=float)
    if costs.ndim != 2 or not np.isfinite(costs).all():
        raise ValueError("All unit costs must be finite numbers.")
    if (costs < 0).any():
        raise ValueError("Unit costs must be zero or positive.")
    if not np.isfinite(supply).all() or not np.isfinite(demand).all():
        raise ValueError("Supply and demand must be finite numbers.")
    if (np.asarray(supply) < 0).any() or (np.asarray(demand) < 0).any():
        raise ValueError("Supply and demand cannot be negative.")
    if np.isclose(sum(supply), 0) and np.isclose(sum(demand), 0):
        raise ValueError("Total supply and demand cannot both be zero.")
    return costs


# ----------------------------------- Interface -----------------------------------
st.title("🚚 Transportation Problem Solver")
st.caption("Interactive Operations Research workbench • Initial feasible solutions, MODI optimization, sensitivity views and downloadable results")

with st.sidebar:
    st.header("Problem dimensions")
    m = st.number_input("Number of sources", min_value=1, max_value=12, value=3, step=1)
    n = st.number_input("Number of destinations", min_value=1, max_value=12, value=4, step=1)
    st.divider()
    method = st.selectbox("Initial solution method", ["North-West Corner Rule", "Vogel's Approximation Method"])
    optimize = st.checkbox("Optimize initial solution using MODI", value=True)
    st.caption("MODI is applied after the selected initial allocation.")

# Preserve editable values when dimensions are changed.
if "problem_data" not in st.session_state or st.session_state.get("shape") != (m,n):
    old = st.session_state.get("problem_data")
    cost = pd.DataFrame(np.fromfunction(lambda i,j: 4 + 3*i + 2*j, (m,n), dtype=int),
                        index=[f"Source {i+1}" for i in range(m)],
                        columns=[f"Destination {j+1}" for j in range(n)])
    sup = pd.Series([20 + 5*i for i in range(m)], index=cost.index, name="Supply")
    dem = pd.Series([15 + 5*j for j in range(n)], index=cost.columns, name="Demand")
    if old:
        oldc, olds, oldd = old
        for i in range(min(m, oldc.shape[0])):
            for j in range(min(n, oldc.shape[1])): cost.iat[i,j] = oldc.iat[i,j]
        for i in range(min(m, len(olds))): sup.iat[i] = olds.iloc[i]
        for j in range(min(n, len(oldd))): dem.iat[j] = oldd.iloc[j]
    st.session_state.problem_data = (cost, sup, dem)
    st.session_state.shape = (m,n)

cost_df, supply_s, demand_s = st.session_state.problem_data
c1, c2 = st.columns([1.5, 1])
with c1:
    st.subheader("1. Unit transportation costs")
    st.caption("Edit any cell. Rows represent sources and columns represent destinations.")
    edited_cost = st.data_editor(cost_df, key=f"cost_editor_{m}_{n}", use_container_width=True,
                                 num_rows="fixed", column_config={col: st.column_config.NumberColumn(col, min_value=0, step=1) for col in cost_df.columns})
with c2:
    st.subheader("2. Supply and demand")
    edited_supply = st.data_editor(supply_s.to_frame(), key=f"supply_editor_{m}_{n}",
                                   use_container_width=True, num_rows="fixed")
    edited_demand = st.data_editor(demand_s.to_frame(), key=f"demand_editor_{m}_{n}",
                                   use_container_width=True, num_rows="fixed")

st.session_state.problem_data = (edited_cost, edited_supply["Supply"], edited_demand["Demand"])
total_supply = float(edited_supply["Supply"].sum())
total_demand = float(edited_demand["Demand"].sum())
gap1, gap2, gap3 = st.columns(3)
gap1.metric("Total supply", f"{total_supply:,.2f}")
gap2.metric("Total demand", f"{total_demand:,.2f}")
gap3.metric("Status", "Balanced" if np.isclose(total_supply,total_demand) else ("Supply surplus" if total_supply>total_demand else "Demand surplus"))

if not np.isclose(total_supply,total_demand):
    st.info(f"Unbalanced problem: a zero-cost {'dummy destination' if total_supply>total_demand else 'dummy source'} will be added automatically for a balanced transportation tableau.")

run = st.button("▶ Solve transportation problem", type="primary", use_container_width=True)
if run:
    try:
        raw_costs = validate_inputs(edited_cost, edited_supply.to_numpy(float), edited_demand.to_numpy(float))
        costs, supply, demand, dummy = balance_problem(raw_costs, edited_supply.to_numpy(float), edited_demand.to_numpy(float))
        initial = nw_corner(supply,demand) if method == "North-West Corner Rule" else vogel(costs,supply,demand)
        final = initial.copy()
        history = [{"iteration":0,"cost":transportation_cost(initial,costs),"label":method}]
        if optimize:
            final, modi_history = modi(costs, initial)
            history = [{"iteration":0,"cost":transportation_cost(initial,costs),"label":method}] + modi_history[1:]
        st.session_state.solution = {"costs":costs,"supply":supply,"demand":demand,"initial":initial,
                                     "final":final,"history":history,"dummy":dummy,"method":method,"optimized":optimize,
                                     "original_shape":(m,n)}
    except Exception as e:
        st.error(f"Could not solve the problem: {e}")

if "solution" in st.session_state:
    sol = st.session_state.solution
    costs, supply, demand = sol["costs"], sol["supply"], sol["demand"]
    initial, final = sol["initial"], sol["final"]
    rows = [f"Source {i+1}" for i in range(m)] + (["Dummy source"] if len(supply)>m else [])
    cols = [f"Destination {j+1}" for j in range(n)] + (["Dummy destination"] if len(demand)>n else [])
    init_cost, final_cost = transportation_cost(initial,costs), transportation_cost(final,costs)
    st.divider()
    st.header("3. Solution summary")
    a,b,c,d = st.columns(4)
    a.metric("Initial transportation cost", f"{init_cost:,.2f}")
    b.metric("Final transportation cost", f"{final_cost:,.2f}", delta=f"{final_cost-init_cost:,.2f}")
    c.metric("Cost reduction", f"{init_cost-final_cost:,.2f}")
    d.metric("Occupied routes", int(np.count_nonzero(final > 1e-9)))
    if sol["dummy"]: st.warning(f"{sol['dummy']} added with zero unit cost to balance the model.")
    if sol["optimized"]: st.success("MODI optimization completed. The final allocation is optimal when all non-basic reduced costs are non-negative.")
    else: st.info("Showing the initial feasible allocation. Enable MODI to seek an optimal solution.")

    tabs = st.tabs(["Allocation tables","Visual analytics","MODI & method details","Downloads"])
    with tabs[0]:
        st.subheader("Initial feasible allocation")
        init_df = pd.DataFrame(initial,index=rows,columns=cols)
        st.dataframe(init_df.style.format("{:,.2f}").background_gradient(cmap="Blues"),use_container_width=True)
        st.write(f"Initial cost = **{init_cost:,.2f}**")
        st.subheader("Final allocation")
        final_df = pd.DataFrame(final,index=rows,columns=cols)
        st.dataframe(final_df.style.format("{:,.2f}").background_gradient(cmap="Greens"),use_container_width=True)
        st.write(f"Final cost = **{final_cost:,.2f}**")
        st.subheader("Route-level shipment plan")
        records=[]
        for i in range(len(supply)):
            for j in range(len(demand)):
                if final[i,j] > 1e-9:
                    records.append({"Source":rows[i],"Destination":cols[j],"Units shipped":final[i,j],"Unit cost":costs[i,j],"Route cost":final[i,j]*costs[i,j]})
        routes=pd.DataFrame(records)
        st.dataframe(routes,use_container_width=True,hide_index=True)
    with tabs[1]:
        st.subheader("Allocation heatmap")
        fig=px.imshow(final,x=cols,y=rows,text_auto=".2f",aspect="auto",color_continuous_scale="Viridis",
                      labels={"x":"Destination","y":"Source","color":"Units"})
        st.plotly_chart(fig,use_container_width=True)
        left,right=st.columns(2)
        with left:
            fig2=px.bar(routes,x="Source",y="Units shipped",color="Destination",barmode="group",title="Shipments by source and destination")
            st.plotly_chart(fig2,use_container_width=True)
        with right:
            shipped=final.sum(axis=1)
            fig3=go.Figure()
            fig3.add_bar(name="Available supply",x=rows,y=supply)
            fig3.add_bar(name="Allocated supply",x=rows,y=shipped)
            fig3.update_layout(title="Supply utilization",barmode="group",yaxis_title="Units")
            st.plotly_chart(fig3,use_container_width=True)
        fig4=go.Figure()
        fig4.add_bar(name="Demand",x=cols,y=demand)
        fig4.add_bar(name="Received",x=cols,y=final.sum(axis=0))
        fig4.update_layout(title="Destination demand fulfilment",barmode="group",yaxis_title="Units")
        st.plotly_chart(fig4,use_container_width=True)
        st.subheader("Unit cost matrix")
        st.plotly_chart(px.imshow(costs,x=cols,y=rows,text_auto=".2f",aspect="auto",color_continuous_scale="RdYlGn_r",
                                  labels={"x":"Destination","y":"Source","color":"Unit cost"}),use_container_width=True)
        st.subheader("Cost contribution by route")
        st.plotly_chart(px.bar(routes,x="Destination",y="Route cost",color="Source",barmode="stack"),use_container_width=True)
    with tabs[2]:
        st.subheader("Method explanation")
        if sol["method"]=="North-West Corner Rule":
            st.markdown("**North-West Corner Rule:** starts at the top-left cell, allocates the minimum of remaining supply and demand, then moves right, down, or diagonally as constraints are exhausted. It does not consider transportation costs.")
        else:
            st.markdown("**Vogel's Approximation Method (VAM):** computes row and column penalties from the difference between the two smallest active costs, selects the largest penalty, and allocates as much as possible to its least-cost cell.")
        st.markdown("**MODI (u-v) method:** computes row and column potentials for basic cells, evaluates reduced costs `cᵢⱼ − uᵢ − vⱼ`, and pivots along a closed loop while a negative reduced cost remains.")
        hist=pd.DataFrame(sol["history"])
        st.plotly_chart(px.line(hist,x="iteration",y="cost",markers=True,title="Transportation cost by optimization iteration"),use_container_width=True)
        st.dataframe(hist,use_container_width=True,hide_index=True)
        st.caption("The MODI implementation uses a spanning-tree basis, including zero-valued basic cells where needed to handle degeneracy. A finite iteration limit protects against numerical cycling.")
    with tabs[3]:
        st.subheader("Export results")
        csv=final_df.to_csv().encode("utf-8")
        st.download_button("⬇ Download final allocation (CSV)",csv,"transportation_allocation.csv","text/csv")
        detail=routes.to_csv(index=False).encode("utf-8")
        st.download_button("⬇ Download route plan (CSV)",detail,"transportation_route_plan.csv","text/csv")
        hist_csv=pd.DataFrame(sol["history"]).to_csv(index=False).encode("utf-8")
        st.download_button("⬇ Download iteration history (CSV)",hist_csv,"optimization_history.csv","text/csv")

with st.expander("How to use this application"):
    st.markdown("""
    1. Set the number of sources and destinations in the sidebar (1–12 each).
    2. Edit the unit-cost matrix, supply quantities and destination demands.
    3. Choose North-West Corner or Vogel's Approximation Method for an initial feasible solution.
    4. Keep MODI enabled to improve the initial solution toward an optimum.
    5. Select **Solve transportation problem** and explore the allocation, analytics, method notes and CSV exports.

    **Model assumptions:** single commodity, linear per-unit shipping costs, divisible shipments, known supply and demand, and no route-capacity constraints. Dummy rows/columns use zero unit cost. The app validates non-negative costs, supply and demand.
    """)
st.caption("Educational decision-support tool • Verify unusual degenerate cases independently before using results in operational decisions.")

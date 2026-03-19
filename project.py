"""
Project NeuraLink - Supply-Chain & Risk Resilience Simulator
=============================================================
An interactive Streamlit app covering:
  Part 1 - MST (Kruskal / Prim)   -> CapEx Optimization
  Part 2 - Floyd-Warshall          -> Risk & Resilience Analysis
  Part 3 - Management Recommendation -> Hybrid Strategy
"""

import copy
import streamlit as st
import numpy as np
import pandas as pd
import networkx as nx
import folium
from streamlit_folium import st_folium
import plotly.graph_objects as go
import plotly.express as px

# ======================== PAGE CONFIG ========================
st.set_page_config(page_title="Project NeuraLink", layout="wide", page_icon="🌐")

# ======================== SESSION STATE DEFAULTS =============
if "hubs" not in st.session_state:
    st.session_state.hubs = {
        "Mumbai":      [19.0760, 72.8777],
        "Pune":        [18.5204, 73.8567],
        "Nashik":      [19.9975, 73.7898],
        "Surat":       [21.1702, 72.8311],
        "Ahmedabad":   [23.0225, 72.5714],
        "Vadodara":    [22.3072, 73.1812],
        "Nagpur":      [21.1458, 79.0882],
        "Indore":      [22.7196, 75.8577],
        "Bhopal":      [23.2599, 77.4126],
        "Jaipur":      [26.9124, 75.7873],
        "Delhi":       [28.7041, 77.1025],
        "Lucknow":     [26.8467, 80.9462],
    }

if "edges" not in st.session_state:
    st.session_state.edges = [
        ("Mumbai",    "Pune",       120), ("Mumbai",    "Nashik",     150),
        ("Pune",      "Nashik",      80), ("Nashik",    "Surat",     200),
        ("Surat",     "Ahmedabad",  110), ("Ahmedabad", "Vadodara",   90),
        ("Mumbai",    "Surat",      300), ("Pune",      "Vadodara",  250),
        ("Nagpur",    "Nashik",     220), ("Nagpur",    "Indore",    180),
        ("Indore",    "Bhopal",      95), ("Indore",    "Vadodara",  160),
        ("Bhopal",    "Jaipur",     280), ("Jaipur",    "Delhi",     270),
        ("Delhi",     "Lucknow",    210), ("Lucknow",   "Bhopal",    300),
        ("Ahmedabad", "Jaipur",     310), ("Nagpur",    "Bhopal",    170),
        ("Surat",     "Vadodara",    70), ("Pune",      "Nagpur",    260),
    ]

if "company_name" not in st.session_state:
    st.session_state.company_name = "NeuraLink Logistics"

# ======================== SIDEBAR - GLOBAL INPUTS ============
st.sidebar.title("🌐 Project NeuraLink")

company = st.sidebar.text_input("Company Name", st.session_state.company_name)
st.session_state.company_name = company

market_region = st.sidebar.selectbox(
    "Market Region",
    ["India (West-North Corridor)", "Southeast Asia", "Nordic", "Custom"],
)

st.sidebar.divider()
st.sidebar.subheader("🗺️ Network Configuration")

# -- Hub Editor --
with st.sidebar.expander("➕ Add / Remove Hubs", expanded=False):
    new_hub_name = st.text_input("Hub name")
    col_lat, col_lon = st.columns(2)
    new_hub_lat = col_lat.number_input("Latitude", value=20.0, format="%.4f")
    new_hub_lon = col_lon.number_input("Longitude", value=75.0, format="%.4f")
    if st.button("Add Hub") and new_hub_name:
        st.session_state.hubs[new_hub_name] = [new_hub_lat, new_hub_lon]
        st.rerun()
    hub_to_remove = st.selectbox("Remove a hub", ["(none)"] + list(st.session_state.hubs.keys()))
    if st.button("Remove Hub") and hub_to_remove != "(none)":
        del st.session_state.hubs[hub_to_remove]
        st.session_state.edges = [
            e for e in st.session_state.edges if hub_to_remove not in (e[0], e[1])
        ]
        st.rerun()

# -- Edge Editor --
hub_names = list(st.session_state.hubs.keys())
with st.sidebar.expander("➕ Add / Remove Roads (Edges)", expanded=False):
    e_u = st.selectbox("From", hub_names, key="eu")
    e_v = st.selectbox("To", [h for h in hub_names if h != e_u], key="ev")
    e_w = st.number_input("Cost ($M)", min_value=1, value=100, key="ew")
    if st.button("Add Road"):
        st.session_state.edges.append((e_u, e_v, int(e_w)))
        st.rerun()
    edge_labels = [f"{u} <-> {v} (${w}M)" for u, v, w in st.session_state.edges]
    edge_to_remove = st.selectbox("Remove a road", ["(none)"] + edge_labels)
    if st.button("Remove Road") and edge_to_remove != "(none)":
        idx = edge_labels.index(edge_to_remove)
        st.session_state.edges.pop(idx)
        st.rerun()

# ======================== GRAPH CONSTRUCTION =================
hubs  = st.session_state.hubs
edges = st.session_state.edges

G = nx.Graph()
for name, coords in hubs.items():
    G.add_node(name, pos=coords)
for u, v, w in edges:
    if u in hubs and v in hubs:
        G.add_edge(u, v, weight=w)

total_possible_cost = sum(w for _, _, w in edges)

# ======================== TITLE AREA =========================
st.markdown(
    f"<h1 style='text-align:center;'>🏗️ Project NeuraLink — <em>{company}</em></h1>"
    "<p style='text-align:center;color:gray;'>Supply-Chain Optimization & Risk Resilience Simulator</p>",
    unsafe_allow_html=True,
)

tab1, tab2, tab3 = st.tabs([
    "📐 Part 1 — MST  (CapEx Optimization)",
    "⚠️ Part 2 — Floyd-Warshall  (Risk & Resilience)",
    "📋 Part 3 — Management Recommendation",
])

# =============================================================
# PART 1 - MST  (Kruskal / Prim)
# =============================================================
with tab1:
    st.header("Part 1 · Minimum Spanning Tree — CapEx Optimization")
    st.markdown(
        "> **Business Question:** *What is the absolute minimum we need to spend "
        "to ensure every hub in our new market is connected?*"
    )

    c1, c2 = st.columns([1, 1])
    with c1:
        algo_choice = st.radio("Algorithm", ["Kruskal", "Prim"], horizontal=True)
    with c2:
        budget_cut = st.slider(
            "CFO Budget-Cut Simulation (%)", 0, 50, 0, step=5,
            help="Simulate what happens if the CFO slashes the infrastructure budget.",
        )

    # Compute MST
    mst_algo = "kruskal" if algo_choice == "Kruskal" else "prim"
    if nx.is_connected(G):
        mst_edges_raw = list(nx.minimum_spanning_edges(G, algorithm=mst_algo, data=True))
    else:
        mst_edges_raw = []
        for comp in nx.connected_components(G):
            sub = G.subgraph(comp).copy()
            if sub.number_of_edges() > 0:
                mst_edges_raw.extend(
                    nx.minimum_spanning_edges(sub, algorithm=mst_algo, data=True)
                )

    mst_edge_list = [(u, v, d["weight"]) for u, v, d in mst_edges_raw]
    mst_edge_list.sort(key=lambda x: x[2])
    mst_total_cost = sum(w for _, _, w in mst_edge_list)
    savings_pct = (
        (1 - mst_total_cost / total_possible_cost) * 100 if total_possible_cost else 0
    )

    # Budget cut analysis
    budget_limit = mst_total_cost * (1 - budget_cut / 100)
    affordable_edges = []
    running = 0
    for u, v, w in mst_edge_list:
        if running + w <= budget_limit:
            affordable_edges.append((u, v, w))
            running += w
    dropped = [e for e in mst_edge_list if e not in affordable_edges]

    # Simulation slider
    step = st.slider(
        "🔄 Simulation Step (watch the algorithm build the MST)",
        0, len(mst_edge_list), len(mst_edge_list),
    )

    # Map
    center_lat = np.mean([c[0] for c in hubs.values()])
    center_lon = np.mean([c[1] for c in hubs.values()])
    m = folium.Map(
        location=[center_lat, center_lon], zoom_start=6, tiles="CartoDB DarkMatter"
    )

    show_all = st.checkbox("Show all potential roads (unoptimised network)", value=True)

    if show_all:
        for u, v, w in edges:
            if u in hubs and v in hubs:
                folium.PolyLine(
                    [hubs[u], hubs[v]], color="white", weight=1, opacity=0.15,
                    tooltip=f"{u} <-> {v}: ${w}M",
                ).add_to(m)

    current_cost = 0
    for i in range(step):
        u, v, w = mst_edge_list[i]
        current_cost += w
        is_dropped = (u, v, w) in dropped
        color = "#FF4444" if is_dropped else "#00FF88"
        folium.PolyLine(
            [hubs[u], hubs[v]], color=color, weight=5, opacity=0.85,
            tooltip=f"{'❌ DROPPED | ' if is_dropped else ''}{u} <-> {v}: ${w}M",
        ).add_to(m)

    for name, coords in hubs.items():
        folium.CircleMarker(
            location=coords, radius=9, color="cyan", fill=True,
            fill_color="cyan", fill_opacity=0.9,
            popup=folium.Popup(
                f"<b>{name}</b><br>Lat {coords[0]:.2f}, Lon {coords[1]:.2f}",
                max_width=200,
            ),
            tooltip=name,
        ).add_to(m)

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("MST Total Cost", f"${mst_total_cost}M")
    k2.metric("Roads Built", f"{step} / {len(mst_edge_list)}")
    k3.metric("CapEx Savings vs Full Network", f"{savings_pct:.1f}%")
    k4.metric(
        "Budget After Cut", f"${budget_limit:.0f}M",
        delta=f"-{budget_cut}%" if budget_cut else None, delta_color="inverse",
    )

    st_folium(m, width=1100, height=520, key="mst_map")

    if step == len(mst_edge_list):
        st.success(
            "✅ MST complete — maximum connectivity at minimum CapEx."
        )

    if dropped:
        st.error(
            f"⚠️ Budget cut of {budget_cut}% forces dropping **{len(dropped)}** backbone road(s): "
            + ", ".join(f"{u}<->{v} (${w}M)" for u, v, w in dropped)
        )

    with st.expander("📊 MST Edge Details"):
        df_mst = pd.DataFrame(mst_edge_list, columns=["From", "To", "Cost ($M)"])
        df_mst["Cumulative"] = df_mst["Cost ($M)"].cumsum()
        df_mst["Status"] = df_mst.apply(
            lambda r: "❌ Dropped (budget)"
            if (r["From"], r["To"], r["Cost ($M)"]) in dropped
            else "✅ Built",
            axis=1,
        )
        st.dataframe(df_mst, width="stretch")

    with st.expander("📈 Greedy Edge-Selection Chart"):
        sorted_all = sorted(edges, key=lambda x: x[2])
        chart_df = pd.DataFrame(sorted_all, columns=["From", "To", "Cost"])
        chart_df["Label"] = chart_df["From"] + " <-> " + chart_df["To"]
        chart_df["In MST"] = chart_df.apply(
            lambda r: "MST"
            if any(
                (r["From"] == u and r["To"] == v) or (r["From"] == v and r["To"] == u)
                for u, v, _ in mst_edge_list
            )
            else "Rejected",
            axis=1,
        )
        fig_bar = px.bar(
            chart_df, x="Label", y="Cost", color="In MST",
            color_discrete_map={"MST": "#00FF88", "Rejected": "#555"},
            title="All Edges Sorted by Cost (Greedy Selection)",
        )
        fig_bar.update_layout(template="plotly_dark", xaxis_tickangle=-45)
        st.plotly_chart(fig_bar, width="stretch")


# =============================================================
# PART 2 - FLOYD-WARSHALL  (Risk & Resilience)
# =============================================================
with tab2:
    st.header("Part 2 · Floyd-Warshall — Risk & Resilience Analysis")
    st.markdown(
        "> **Business Question:** *If a major link is blocked (strike, disaster), "
        "how much does our total operational cost increase?*"
    )

    node_list = sorted(hubs.keys())
    n = len(node_list)
    INF = float("inf")

    def build_dist_matrix(graph, node_list):
        """Build distance matrix from a NetworkX graph."""
        n = len(node_list)
        idx = {name: i for i, name in enumerate(node_list)}
        dist = [[INF] * n for _ in range(n)]
        for i in range(n):
            dist[i][i] = 0
        for u, v, d in graph.edges(data=True):
            i, j = idx[u], idx[v]
            w = d["weight"]
            dist[i][j] = min(dist[i][j], w)
            dist[j][i] = min(dist[j][i], w)
        return dist

    def floyd_warshall(dist):
        """In-place Floyd-Warshall; returns the matrix."""
        n = len(dist)
        d = copy.deepcopy(dist)
        for k in range(n):
            for i in range(n):
                for j in range(n):
                    if d[i][k] + d[k][j] < d[i][j]:
                        d[i][j] = d[i][k] + d[k][j]
        return d

    def avg_path_length(d):
        """Average of all finite pairwise distances."""
        vals = [
            d[i][j]
            for i in range(len(d))
            for j in range(len(d))
            if i != j and d[i][j] < INF
        ]
        return np.mean(vals) if vals else INF

    baseline_dist = build_dist_matrix(G, node_list)
    baseline_fw   = floyd_warshall(baseline_dist)
    baseline_avg  = avg_path_length(baseline_fw)

    # -- Black Swan Simulator --
    st.subheader("🦢 Black Swan Event Simulator")
    st.info(
        "Select a critical link to disable and observe the systemic impact on the "
        "entire network."
    )

    edge_options = [f"{u} <-> {v} (${w}M)" for u, v, w in edges]
    blocked_label = st.selectbox(
        "🚫 Block a road (simulate disruption)", ["(none)"] + edge_options
    )

    G_disrupted = G.copy()
    blocked_edge = None
    if blocked_label != "(none)":
        bi = edge_options.index(blocked_label)
        bu, bv, bw = edges[bi]
        blocked_edge = (bu, bv, bw)
        if G_disrupted.has_edge(bu, bv):
            G_disrupted.remove_edge(bu, bv)

    disrupted_dist = build_dist_matrix(G_disrupted, node_list)
    disrupted_fw   = floyd_warshall(disrupted_dist)
    disrupted_avg  = avg_path_length(disrupted_fw)

    delta_pct = (
        ((disrupted_avg - baseline_avg) / baseline_avg * 100)
        if baseline_avg and baseline_avg < INF
        else 0
    )

    r1, r2, r3 = st.columns(3)
    r1.metric("Baseline Avg Path Cost", f"${baseline_avg:.1f}M")
    r2.metric(
        "Disrupted Avg Path Cost",
        f"${disrupted_avg:.1f}M" if disrupted_avg < INF else "∞ (disconnected)",
    )
    r3.metric(
        "Systemic Risk Increase",
        f"+{delta_pct:.1f}%"
        if delta_pct < INF and delta_pct == delta_pct
        else "Network Split!",
        delta=f"{delta_pct:+.1f}%" if 0 < delta_pct < INF else None,
        delta_color="inverse",
    )

    # Heatmaps
    hm1, hm2 = st.columns(2)
    with hm1:
        st.markdown("**Baseline Distance Matrix**")
        base_arr = np.array(baseline_fw, dtype=float)
        base_arr[base_arr == INF] = np.nan
        fig1 = px.imshow(
            base_arr, x=node_list, y=node_list,
            color_continuous_scale="Viridis",
            labels=dict(color="Cost ($M)"),
            title="Baseline All-Pairs Shortest Path",
        )
        fig1.update_layout(template="plotly_dark", height=450)
        st.plotly_chart(fig1, width="stretch")

    with hm2:
        st.markdown("**Disrupted Distance Matrix**")
        dis_arr = np.array(disrupted_fw, dtype=float)
        dis_arr[dis_arr == INF] = np.nan
        fig2 = px.imshow(
            dis_arr, x=node_list, y=node_list,
            color_continuous_scale="Inferno",
            labels=dict(color="Cost ($M)"),
            title="Post-Disruption All-Pairs Shortest Path",
        )
        fig2.update_layout(template="plotly_dark", height=450)
        st.plotly_chart(fig2, width="stretch")

    # Map showing disruption
    m2 = folium.Map(
        location=[center_lat, center_lon], zoom_start=6, tiles="CartoDB DarkMatter"
    )
    for u, v, w in edges:
        if u in hubs and v in hubs:
            if blocked_edge and (
                (u, v) == (blocked_edge[0], blocked_edge[1])
                or (v, u) == (blocked_edge[0], blocked_edge[1])
            ):
                folium.PolyLine(
                    [hubs[u], hubs[v]], color="#FF0000", weight=6, opacity=0.9,
                    dash_array="10", tooltip=f"🚫 BLOCKED: {u} <-> {v}",
                ).add_to(m2)
            else:
                is_mst = any(
                    (u == mu and v == mv) or (v == mu and u == mv)
                    for mu, mv, _ in mst_edge_list
                )
                folium.PolyLine(
                    [hubs[u], hubs[v]],
                    color="#00FF88" if is_mst else "gray",
                    weight=4 if is_mst else 1,
                    opacity=0.7 if is_mst else 0.2,
                    tooltip=f"{u} <-> {v}: ${w}M {'(MST)' if is_mst else ''}",
                ).add_to(m2)
    for name, coords in hubs.items():
        folium.CircleMarker(
            location=coords, radius=9, color="cyan", fill=True,
            fill_color="cyan", fill_opacity=0.9, tooltip=name,
        ).add_to(m2)

    st_folium(m2, width=1100, height=500, key="risk_map")

    # -- Vulnerability Ranking --
    st.subheader("🔍 Vulnerability Ranking — All Edges")
    st.markdown(
        "Each edge is temporarily removed and the systemic cost increase is measured."
    )

    vuln_data = []
    for u, v, w in edges:
        Gt = G.copy()
        if Gt.has_edge(u, v):
            Gt.remove_edge(u, v)
        td = build_dist_matrix(Gt, node_list)
        tfw = floyd_warshall(td)
        tavg = avg_path_length(tfw)
        pct = (
            ((tavg - baseline_avg) / baseline_avg * 100)
            if baseline_avg and baseline_avg < INF and tavg < INF
            else float("inf")
        )
        vuln_data.append({
            "Road": f"{u} <-> {v}",
            "Cost ($M)": w,
            "Avg Path After Removal": round(tavg, 1) if tavg < INF else "∞",
            "Risk Increase (%)": round(pct, 2) if pct < INF else "Network Split",
        })

    df_vuln = pd.DataFrame(vuln_data)
    df_vuln["_sort"] = df_vuln["Risk Increase (%)"].apply(
        lambda x: 9999 if isinstance(x, str) else x
    )
    df_vuln = df_vuln.sort_values("_sort", ascending=False).drop(columns="_sort")
    st.dataframe(df_vuln, width="stretch")

    # -- Strategic Redundancy --
    st.subheader("🛡️ Strategic Redundancy Analysis")
    st.markdown(
        "Among roads **not** in the MST, which one reduces average path length "
        "the most if added to the backbone?"
    )
    non_mst = [
        (u, v, w) for u, v, w in edges
        if not any(
            (u == mu and v == mv) or (v == mu and u == mv)
            for mu, mv, _ in mst_edge_list
        )
    ]

    best_road = "N/A"
    best_imp = 0
    best_cost = 0

    if non_mst:
        MST_G = nx.Graph()
        for name, coords in hubs.items():
            MST_G.add_node(name, pos=coords)
        for u, v, w in mst_edge_list:
            MST_G.add_edge(u, v, weight=w)

        mst_only_dist = build_dist_matrix(MST_G, node_list)
        mst_only_fw   = floyd_warshall(mst_only_dist)
        mst_only_avg  = avg_path_length(mst_only_fw)

        redundancy_data = []
        for u, v, w in non_mst:
            Gt = MST_G.copy()
            Gt.add_edge(u, v, weight=w)
            td = build_dist_matrix(Gt, node_list)
            tfw = floyd_warshall(td)
            tavg = avg_path_length(tfw)
            improvement = (
                ((mst_only_avg - tavg) / mst_only_avg * 100)
                if mst_only_avg and mst_only_avg < INF
                else 0
            )
            redundancy_data.append({
                "Road": f"{u} <-> {v}",
                "Cost ($M)": w,
                "New Avg Path": round(tavg, 1),
                "Improvement (%)": round(improvement, 2),
                "Value Ratio (Imp/Cost)": round(improvement / w * 100, 3) if w else 0,
            })

        df_red = pd.DataFrame(redundancy_data).sort_values(
            "Improvement (%)", ascending=False
        )
        st.dataframe(df_red, width="stretch")

        best = df_red.iloc[0]
        best_road = best["Road"]
        best_imp  = best["Improvement (%)"]
        best_cost = best["Cost ($M)"]
        st.success(
            f"🏆 **Best redundant road:** {best_road} — reduces average path "
            f"length by **{best_imp}%** for only **${best_cost}M**, giving the "
            "highest insurance value."
        )
    else:
        st.warning("All edges are part of the MST — no redundancy candidates available.")


# =============================================================
# PART 3 - MANAGEMENT RECOMMENDATION
# =============================================================
with tab3:
    st.header("Part 3 · Management Recommendation — Hybrid Strategy")
    st.markdown(
        "> *An MBA project shouldn't end with a number; it ends with a "
        "**Recommendation**.*"
    )

    st.subheader("📊 Executive Summary")

    vuln_numeric = [
        v for v in vuln_data if not isinstance(v["Risk Increase (%)"], str)
    ]
    if vuln_numeric:
        worst = max(vuln_numeric, key=lambda x: x["Risk Increase (%)"])
        worst_road = worst["Road"]
        worst_risk = worst["Risk Increase (%)"]
    else:
        worst_road = "N/A"
        worst_risk = "∞"

    col_a, col_b, col_c = st.columns(3)
    col_a.metric("MST CapEx", f"${mst_total_cost}M")
    col_b.metric("Single Point of Failure", worst_road)
    col_c.metric("Recommended Redundant Link Cost", f"${best_cost}M")

    st.subheader("🗂️ Strategic Roadmap")
    strategy_df = pd.DataFrame([
        {
            "Phase": "1 — Expansion",
            "Algorithm": "MST (Kruskal/Prim)",
            "Business Outcome": (
                f"Minimal initial investment (${mst_total_cost}M) to achieve "
                f"100% connectivity across {len(hubs)} hubs."
            ),
        },
        {
            "Phase": "2 — Operations",
            "Algorithm": "Floyd-Warshall",
            "Business Outcome": (
                f"Identifies that the **{worst_road}** link is a Single Point "
                f"of Failure (risk increase: {worst_risk}%)."
            ),
        },
        {
            "Phase": "3 — Final Strategy",
            "Algorithm": "Hybrid (MST + Redundancy)",
            "Business Outcome": (
                f"Recommend building MST + 1 strategic link ({best_road}) to "
                f"reduce avg path risk by ~{best_imp}% for only ${best_cost}M extra."
            ),
        },
    ])
    st.table(strategy_df)

    st.subheader("💰 Cost-Benefit Analysis")
    fig_cb = go.Figure()
    fig_cb.add_trace(go.Bar(
        name="Full Network", x=["Total Cost ($M)"], y=[total_possible_cost],
        marker_color="#FF6B6B",
    ))
    fig_cb.add_trace(go.Bar(
        name="MST Only", x=["Total Cost ($M)"], y=[mst_total_cost],
        marker_color="#00FF88",
    ))
    fig_cb.add_trace(go.Bar(
        name="MST + Best Redundancy",
        x=["Total Cost ($M)"], y=[mst_total_cost + best_cost],
        marker_color="#4ECDC4",
    ))
    fig_cb.update_layout(
        barmode="group", template="plotly_dark",
        title="Investment Comparison", yaxis_title="Cost ($M)", height=400,
    )
    st.plotly_chart(fig_cb, width="stretch")

    hybrid_cost = mst_total_cost + best_cost
    hybrid_savings = (
        (1 - hybrid_cost / total_possible_cost) * 100 if total_possible_cost else 0
    )

    st.markdown(f"""
### 🎯 Final Recommendation for **{company}**

| Metric | Value |
|--------|-------|
| Full unoptimised network cost | **${total_possible_cost}M** |
| MST backbone cost | **${mst_total_cost}M** (saves **{savings_pct:.1f}%**) |
| Recommended hybrid cost (MST + 1 link) | **${hybrid_cost}M** (saves **{hybrid_savings:.1f}%**) |
| Critical vulnerability | **{worst_road}** ({worst_risk}% risk if lost) |
| Best insurance link | **{best_road}** (-{best_imp}% avg path cost) |

**Action Items:**
1. **Approve** the MST backbone investment of **${mst_total_cost}M**.
2. **Allocate** an additional **${best_cost}M** for the **{best_road}** strategic link as disaster insurance.
3. **Monitor** the **{worst_road}** corridor with real-time logistics dashboards.
4. **Re-evaluate** annually using Floyd-Warshall as traffic patterns and costs evolve.
    """)


# ======================== FOOTER =============================
st.sidebar.divider()
st.sidebar.caption(
    "Project NeuraLink · OR / Supply-Chain Analytics · Built with Streamlit + NetworkX"
)
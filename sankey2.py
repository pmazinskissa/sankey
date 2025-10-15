# app.py
# Streamlit Network + Sankey Builder from CSV
# Author: ChatGPT
# Run: streamlit run app.py

import io
import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go
import networkx as nx

st.set_page_config(page_title="Network & Sankey Builder", layout="wide")

st.title("📊 Network Graph & 🌊 Sankey Diagram from CSV")
st.caption("Upload a CSV with at least two columns (Source, Target) and optionally a numeric Value column. Configure visuals and highlight values on each axis.")

# -------------------------
# Sidebar: File + Mapping
# -------------------------
with st.sidebar:
    st.header("1) Data")
    uploaded = st.file_uploader("Upload CSV", type=["csv"])
    sample = st.checkbox("Use sample dataset", value=not uploaded)
    sep = st.text_input("CSV delimiter (if not comma)", value=",")
    st.divider()
    st.header("2) Column Mapping")
    st.caption("Select which columns represent Source, Target, and optional Value.")

def load_sample():
    # Small sample with categories
    data = {
        "Source": ["A","A","B","B","C","D","D","E","F","G","H","A","C"],
        "Target": ["X","Y","X","Z","X","Z","Y","Z","Y","X","Z","Z","Y"],
        "Value":  [5,3,8,2,4,9,1,6,2,3,4,7,5],
    }
    return pd.DataFrame(data)

@st.cache_data
def read_csv(file, sep=","):
    return pd.read_csv(file, sep=sep)

if sample:
    df = load_sample()
else:
    if uploaded is None:
        st.info("Upload a CSV or tick 'Use sample dataset' in the sidebar to get started.")
        st.stop()
    try:
        df = read_csv(uploaded, sep=sep)
    except Exception as e:
        st.error(f"Failed to read CSV: {e}")
        st.stop()

if df.empty or df.shape[1] < 2:
    st.error("Your CSV needs at least two columns for Source and Target.")
    st.stop()

with st.sidebar:
    # Choose Source first
    src_col = st.selectbox("Source column", options=df.columns, index=0)

    # --- FIXED LOGIC FOR TARGET SELECTBOX ---
    tgt_options = [c for c in df.columns if c != src_col]
    if not tgt_options:
        # Fallback to all columns if filtering leaves none
        tgt_options = list(df.columns)
    tgt_col = st.selectbox("Target column", options=tgt_options, index=0)

    # Optional Value column
    val_col_opt = [None] + [c for c in df.columns if c not in (src_col, tgt_col)]
    default_index = 0
    if "Value" in val_col_opt:
        default_index = val_col_opt.index("Value")
    val_col = st.selectbox("Value column (optional)", options=val_col_opt, index=default_index)

    st.divider()
    st.header("3) Pre-Processing")
    agg_fn = st.selectbox("Aggregate duplicate (Source, Target) rows by", ["sum","mean","count","max","min"], index=0)
    min_value = st.number_input("Filter links with Value below (after aggregation)", value=0.0, step=1.0)
    drop_self_loops = st.checkbox("Drop self-loops (Source == Target)", value=True)

# Ensure Value
if val_col is None:
    df["_Value_"] = 1.0
    value_col = "_Value_"
else:
    # Coerce numeric
    df[val_col] = pd.to_numeric(df[val_col], errors="coerce").fillna(0.0)
    value_col = val_col

# Basic cleaning
df = df[[src_col, tgt_col, value_col]].copy()
if drop_self_loops:
    df = df[df[src_col] != df[tgt_col]]

# Aggregate
agg_map = {"sum":"sum","mean":"mean","count":"count","max":"max","min":"min"}[agg_fn]
grouped = df.groupby([src_col, tgt_col], as_index=False).agg({value_col: agg_map})
grouped = grouped[grouped[value_col] >= min_value]

if grouped.empty:
    st.warning("No data after filtering/aggregation. Adjust your settings.")
    st.stop()

# Sidebar: Highlighting & Styling
with st.sidebar:
    st.header("4) Highlighting")
    src_uniques = sorted(grouped[src_col].unique().tolist())
    tgt_uniques = sorted(grouped[tgt_col].unique().tolist())
    hl_sources = st.multiselect("Highlight specific SOURCE values", options=src_uniques, default=[])
    hl_targets = st.multiselect("Highlight specific TARGET values", options=tgt_uniques, default=[])
    highlight_color = st.color_picker("Highlight color", "#ff4d4f")
    dull_color = st.color_picker("Base node color", "#4a8cf7")
    neutral_link_color = st.color_picker("Base link color", "#9aa3af")
    st.caption("Highlighted nodes and their incident links will stand out.")

    st.divider()
    st.header("5) Sankey Options")
    sankey_orientation = st.selectbox("Orientation", ["h", "v"], index=0)
    sankey_arrange = st.selectbox("Node arrangement", ["snap", "perpendicular", "freeform", "fixed"], index=0)
    node_thickness = st.slider("Node thickness", 8, 40, 18)
    node_pad = st.slider("Node pad", 6, 60, 16)
    font_size = st.slider("Font size", 8, 24, 12)
    link_opacity = st.slider("Link opacity", 0.1, 1.0, 0.4, step=0.05)

    # --- NEW: height controls ---
    auto_height = st.checkbox("Auto height by node count", value=True)
    manual_height = st.slider("Sankey height (px)", 300, 2400, 600, disabled=auto_height)

    # --- NEW: compute recommended height if auto ---
    per_row = node_thickness + node_pad + int(font_size * 0.7)
    est_rows = max(len(src_uniques), len(tgt_uniques))
    suggested_height = int(np.clip(per_row * max(est_rows, 3), 400, 2400))
    sankey_height = suggested_height if auto_height else manual_height

    st.divider()
    st.header("6) Network Options")
    directed = st.checkbox("Directed graph", value=False)
    layout_type = st.selectbox("Layout", ["spring", "kamada_kawai", "circular", "shell", "spectral"], index=0)
    node_size_mode = st.selectbox("Node size by", ["degree","total link value"], index=1)
    node_size_min = st.slider("Node size (min)", 5, 40, 12)
    node_size_max = st.slider("Node size (max)", 15, 80, 28)
    edge_width_scale = st.slider("Edge width scale", 0.1, 10.0, 2.0, step=0.1)

# --------------
# Build Sankey
# --------------
def build_sankey(df_links, src_col, tgt_col, value_col, height):
    # Build node list and map
    sources = df_links[src_col].astype(str).tolist()
    targets = df_links[tgt_col].astype(str).tolist()
    values  = df_links[value_col].astype(float).tolist()

    nodes = sorted(set(sources) | set(targets))
    idx = {n:i for i,n in enumerate(nodes)}

    link_src = [idx[s] for s in sources]
    link_tgt = [idx[t] for t in targets]
    link_val = values

    # Color logic for nodes
    node_colors = []
    for n in nodes:
        if n in hl_sources or n in hl_targets:
            node_colors.append(highlight_color)
        else:
            node_colors.append(dull_color)

    # Link colors: highlight if either endpoint highlighted; otherwise neutral
    link_colors = []
    for s, t in zip(sources, targets):
        if (s in hl_sources) or (t in hl_targets):
            # convert hex to rgba string with opacity if needed
            c = highlight_color
            if c.startswith("#") and len(c)==7:
                r = int(c[1:3],16); g=int(c[3:5],16); b=int(c[5:7],16)
                link_colors.append(f"rgba({r},{g},{b},{link_opacity})")
            else:
                link_colors.append(c)
        else:
            c = neutral_link_color
            if c.startswith("#") and len(c)==7:
                r = int(c[1:3],16); g=int(c[3:5],16); b=int(c[5:7],16)
                link_colors.append(f"rgba({r},{g},{b},{link_opacity})")
            else:
                link_colors.append(c)

    fig = go.Figure(data=[
        go.Sankey(
            arrangement=sankey_arrange,
            orientation=sankey_orientation,
            node=dict(
                pad=node_pad,
                thickness=node_thickness,
                line=dict(color="black", width=0.5),
                label=nodes,
                color=node_colors
            ),
            link=dict(
                source=link_src,
                target=link_tgt,
                value=link_val,
                color=link_colors
            ),
            textfont=dict(size=font_size),
            valueformat=",.2f"
        )
    ])
    fig.update_layout(margin=dict(l=10, r=10, t=20, b=10), height=height)
    return fig, nodes, idx

# --------------
# Build Network
# --------------
def build_network(df_links, src_col, tgt_col, value_col):
    G = nx.DiGraph() if directed else nx.Graph()
    # Add edges with weights
    for _, row in df_links.iterrows():
        s = str(row[src_col]); t = str(row[tgt_col]); w = float(row[value_col])
        if G.has_edge(s,t):
            G[s][t]["weight"] += w
        else:
            G.add_edge(s,t, weight=w)

    # Compute node metrics for sizing
    if node_size_mode == "degree":
        metric = dict(G.degree(weight=None))
    else:
        # total link value (strength)
        metric = {n:0.0 for n in G.nodes()}
        for u,v,d in G.edges(data=True):
            metric[u] += float(d.get("weight",1.0))
            metric[v] += float(d.get("weight",1.0))

    # Normalize to size range
    vals = np.array(list(metric.values()), dtype=float)
    if vals.size == 0:
        vals = np.array([1.0])
    vmin, vmax = float(vals.min()), float(vals.max())
    def scale(x):
        if vmax == vmin:
            return (node_size_min + node_size_max)/2
        return node_size_min + (x - vmin) * (node_size_max - node_size_min) / (vmax - vmin)
    node_sizes = {n: scale(metric[n]) for n in G.nodes()}

    # Layout
    if layout_type == "spring":
        pos = nx.spring_layout(G, seed=42, k=None, weight="weight")
    elif layout_type == "kamada_kawai":
        pos = nx.kamada_kawai_layout(G, weight="weight")
    elif layout_type == "circular":
        pos = nx.circular_layout(G)
    elif layout_type == "shell":
        pos = nx.shell_layout(G)
    else:
        pos = nx.spectral_layout(G)

    # Create individual edge traces for width & color variation
    weights = [float(d.get("weight",1.0)) for _,_,d in G.edges(data=True)]
    if weights:
        ew = np.array(weights, dtype=float)
        ew_min, ew_max = float(np.min(ew)), float(np.max(ew))
        def e_scale(x):
            if ew_max == ew_min:
                return 1.5 * edge_width_scale
            return (0.5 + 2.5*(x - ew_min)/(ew_max - ew_min)) * edge_width_scale
        edge_line_widths = [e_scale(w) for w in weights]
    else:
        edge_line_widths = []

    edge_traces = []
    idx_edge = 0
    for (u, v, d) in G.edges(data=True):
        x0, y0 = pos[u]; x1, y1 = pos[v]
        w = edge_line_widths[idx_edge] if idx_edge < len(edge_line_widths) else 1.0
        c = highlight_color if (u in hl_sources or v in hl_targets) else neutral_link_color
        edge_traces.append(go.Scatter(
            x=[x0, x1], y=[y0, y1],
            mode="lines",
            line=dict(width=w, color=c),
            hoverinfo="text",
            hovertext=f"{u} → {v}<br>weight: {float(d.get('weight',1.0)):,}"
        ))
        idx_edge += 1

    # Node trace
    node_x, node_y, node_text, node_color, node_size_list, node_labels = [], [], [], [], [], []
    for n in G.nodes():
        x, y = pos[n]
        node_x.append(x); node_y.append(y)
        node_labels.append(str(n))
        node_text.append(f"{n}")
        if (n in hl_sources) or (n in hl_targets):
            node_color.append(highlight_color)
        else:
            node_color.append(dull_color)
        node_size_list.append(node_sizes[n])

    node_trace = go.Scatter(
        x=node_x, y=node_y, mode="markers+text",
        text=node_labels,
        textposition="top center",
        hovertext=node_text, hoverinfo="text",
        marker=dict(
            size=node_size_list,
            color=node_color,
            line=dict(width=1, color="black")
        )
    )

    fig = go.Figure(data=edge_traces + [node_trace])
    fig.update_layout(
        showlegend=False,
        margin=dict(l=10, r=10, t=20, b=10),
        xaxis=dict(showgrid=False, zeroline=False, visible=False),
        yaxis=dict(showgrid=False, zeroline=False, visible=False),
        height=650
    )
    return fig, G

# -------------------------
# Main layout with tabs
# -------------------------
tab1, tab2, tab3 = st.tabs(["🌊 Sankey Diagram", "🕸️ Network Graph", "📥 Export"])

with tab1:
    sankey_fig, sankey_nodes, node_index = build_sankey(grouped, src_col, tgt_col, value_col, height=sankey_height)
    st.plotly_chart(sankey_fig, use_container_width=True)

with tab2:
    net_fig, G = build_network(grouped, src_col, tgt_col, value_col)
    st.plotly_chart(net_fig, use_container_width=True)

with tab3:
    st.subheader("Export Charts as PNG")
    st.caption("Uses Plotly's Kaleido engine to save images locally.")
    colA, colB = st.columns(2)
    with colA:
        if st.button("Render Sankey → PNG"):
            buf = sankey_fig.to_image(format="png", scale=2)
            st.download_button("Download Sankey.png", data=buf, file_name="sankey.png", mime="image/png")
    with colB:
        if st.button("Render Network → PNG"):
            buf2 = net_fig.to_image(format="png", scale=2)
            st.download_button("Download Network.png", data=buf2, file_name="network.png", mime="image/png")

st.markdown("---")
with st.expander("ℹ️ Tips"):
    st.markdown(
        '''
        - **Highlighting**: Use the sidebar to pick specific Source/Target values to highlight. Their nodes and incident links will pop.
        - **Aggregation**: If your CSV has multiple rows for the same pair, choose how to combine them.
        - **Filters**: Remove low-value links to declutter visuals.
        - **Sizing**: Network node sizes scale by degree or by total connected value.
        - **Layouts**: Try different network layouts for clarity (spring, kamada-kawai, etc.).
        - **Export**: Use the *Export* tab to download PNGs of both charts.
        '''
    )

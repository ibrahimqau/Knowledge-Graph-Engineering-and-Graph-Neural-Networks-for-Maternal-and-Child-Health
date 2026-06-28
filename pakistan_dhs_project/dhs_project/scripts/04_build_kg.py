"""
=============================================================================
04_build_kg.py
Builds the Pakistan DHS maternal-and-child-health knowledge graph from the
cleaned real data, in two variants:
  (1) a general health KG containing mothers, children, households, regions,
      risk factors, nutrition outcomes and mortality outcomes, and
  (2) a disease-specific (precision) KG restricted to the mortality subgraph.
Both are exported as GraphML and summarised with standard graph metrics so
that the structural comparison reported in the paper is reproducible.
=============================================================================
"""
import json
import numpy as np
import pandas as pd
import networkx as nx
from pathlib import Path
import warnings
warnings.filterwarnings("ignore")

rng = np.random.default_rng(42)

BASE = Path(__file__).resolve().parent.parent
CLEAN = BASE / "data" / "clean"
GRAPHS = BASE / "output" / "graphs"
TABLES = BASE / "output" / "tables"
for d in (GRAPHS, TABLES):
    d.mkdir(parents=True, exist_ok=True)

NODE_COLORS = {
    "Mother": "#4A90D9", "Child": "#F5A623", "Region": "#9B59B6",
    "HealthOutcome": "#E74C3C", "RiskFactor": "#E67E22",
    "TimePoint": "#95A5A6", "NutritionOutcome": "#8E44AD",
}

# Sample sizes kept per year so the interactive graph stays legible
SAMPLE_MOTHERS = 600


def load_data():
    births = pd.read_csv(CLEAN / "births_all.csv")
    births = births[births["in_window"]]
    mat = pd.read_csv(CLEAN / "maternal_care.csv")
    return births, mat


def build_graph(births, mat, mortality_only=False):
    G = nx.DiGraph()

    # ---- static nodes -----------------------------------------------------
    regions = sorted(births["region"].dropna().unique())
    for r in regions:
        G.add_node(f"REG::{r}", node_type="Region", label=r, color=NODE_COLORS["Region"])

    for yr in [2012, 2017]:
        G.add_node(f"TIME::{yr}", node_type="TimePoint",
                   label=f"PDHS {yr}", color=NODE_COLORS["TimePoint"])

    mortality_outcomes = {
        "OUT::NND": "Neonatal death", "OUT::IMR": "Infant death",
        "OUT::U5": "Under-5 death",
    }
    for nid, lab in mortality_outcomes.items():
        G.add_node(nid, node_type="HealthOutcome", label=lab, color=NODE_COLORS["HealthOutcome"])

    if not mortality_only:
        nutrition_outcomes = {
            "OUT::STUNT": "Stunting", "OUT::WAST": "Wasting", "OUT::UWT": "Underweight",
        }
        for nid, lab in nutrition_outcomes.items():
            G.add_node(nid, node_type="NutritionOutcome", label=lab,
                       color=NODE_COLORS["NutritionOutcome"])

    risk_factors = {
        "RF::NOEDU": "No maternal education", "RF::POOR": "Poorest/Poorer wealth",
        "RF::RURAL": "Rural residence", "RF::NOANC": "No antenatal care",
        "RF::HOMEDEL": "Non-facility delivery",
    }
    for nid, lab in risk_factors.items():
        G.add_node(nid, node_type="RiskFactor", label=lab, color=NODE_COLORS["RiskFactor"])

    # ---- mother and child nodes ------------------------------------------
    for yr in [2012, 2017]:
        yb = births[(births.survey_year == yr) & (births.weight > 0)]
        moms = yb["caseid"].dropna().unique()
        if len(moms) > SAMPLE_MOTHERS:
            moms = rng.choice(moms, SAMPLE_MOTHERS, replace=False)
        ybs = yb[yb["caseid"].isin(moms)]

        # maternal-care lookup for risk edges
        mat_y = mat[mat.survey_year == yr].set_index("caseid")

        for cid, g in ybs.groupby("caseid"):
            row0 = g.iloc[0]
            mnode = f"M::{yr}::{cid}"
            G.add_node(mnode, node_type="Mother", label="Mother",
                       color=NODE_COLORS["Mother"], region=row0["region"],
                       residence=row0["residence"], education=row0["education"],
                       wealth=row0["wealth"], year=yr)
            # Mother -> Region, Mother -> TimePoint
            if pd.notna(row0["region"]):
                G.add_edge(mnode, f"REG::{row0['region']}", relationship="LOCATED_IN")
            G.add_edge(mnode, f"TIME::{yr}", relationship="SURVEYED_IN")

            # Risk-factor edges from real attributes
            if row0["education"] == "No education":
                G.add_edge(mnode, "RF::NOEDU", relationship="HAS_RISK_FACTOR")
            if row0["wealth"] in ("Poorest", "Poorer"):
                G.add_edge(mnode, "RF::POOR", relationship="HAS_RISK_FACTOR")
            if row0["residence"] == "Rural":
                G.add_edge(mnode, "RF::RURAL", relationship="HAS_RISK_FACTOR")
            if cid in mat_y.index:
                mr = mat_y.loc[cid]
                if isinstance(mr, pd.DataFrame):
                    mr = mr.iloc[0]
                if mr.get("anc_any") == 0:
                    G.add_edge(mnode, "RF::NOANC", relationship="HAS_RISK_FACTOR")
                if mr.get("facility_delivery") == 0:
                    G.add_edge(mnode, "RF::HOMEDEL", relationship="HAS_RISK_FACTOR")

            # Child nodes and outcome edges
            for _, ch in g.iterrows():
                chnode = f"C::{yr}::{cid}::{int(ch['bidx'])}"
                G.add_node(chnode, node_type="Child", label="Child",
                           color=NODE_COLORS["Child"], sex=ch.get("child_sex"),
                           alive=bool(ch["alive"]), year=yr)
                G.add_edge(mnode, chnode, relationship="MOTHER_OF")
                if not ch["alive"] and pd.notna(ch["aad"]):
                    a = ch["aad"]
                    if a < 1:
                        G.add_edge(chnode, "OUT::NND", relationship="EXPERIENCED_OUTCOME")
                    if a < 12:
                        G.add_edge(chnode, "OUT::IMR", relationship="EXPERIENCED_OUTCOME")
                    if a < 60:
                        G.add_edge(chnode, "OUT::U5", relationship="EXPERIENCED_OUTCOME")

    # Temporal comparison edge
    G.add_edge("TIME::2012", "TIME::2017", relationship="TEMPORAL_COMPARISON")
    return G


def metrics(G, name):
    nt = {}
    for _, d in G.nodes(data=True):
        nt[d.get("node_type", "?")] = nt.get(d.get("node_type", "?"), 0) + 1
    rel = {}
    for _, _, d in G.edges(data=True):
        rel[d.get("relationship", "?")] = rel.get(d.get("relationship", "?"), 0) + 1
    und = G.to_undirected()
    paths = []
    # average shortest path from a sample of RiskFactor nodes to outcome nodes
    rf = [n for n, d in G.nodes(data=True) if d.get("node_type") == "RiskFactor"]
    out = [n for n, d in G.nodes(data=True)
           if d.get("node_type") in ("HealthOutcome", "NutritionOutcome")]
    for s in rf:
        for t in out:
            if nx.has_path(und, s, t):
                paths.append(nx.shortest_path_length(und, s, t))
    m = {
        "name": name,
        "nodes": G.number_of_nodes(),
        "edges": G.number_of_edges(),
        "density": round(nx.density(G), 6),
        "components": nx.number_connected_components(und),
        "avg_degree": round(2 * G.number_of_edges() / G.number_of_nodes(), 3),
        "avg_rf_to_outcome_path": round(float(np.mean(paths)), 2) if paths else None,
        "node_types": nt,
        "relationships": rel,
    }
    return m


def main():
    births, mat = load_data()

    G_general = build_graph(births, mat, mortality_only=False)
    G_precision = build_graph(births, mat, mortality_only=True)

    nx.write_graphml(G_general, GRAPHS / "kg_general.graphml")
    nx.write_graphml(G_precision, GRAPHS / "kg_precision.graphml")

    mg = metrics(G_general, "General KG")
    mp = metrics(G_precision, "Precision KG (mortality)")

    with open(TABLES / "kg_metrics_general.json", "w") as f:
        json.dump(mg, f, indent=2)
    with open(TABLES / "kg_metrics_precision.json", "w") as f:
        json.dump(mp, f, indent=2)

    # Side-by-side comparison table
    comp = pd.DataFrame({
        "Metric": ["Nodes", "Edges", "Graph density", "Connected components",
                   "Average degree", "Avg risk-to-outcome path (hops)"],
        "General KG": [mg["nodes"], mg["edges"], mg["density"], mg["components"],
                       mg["avg_degree"], mg["avg_rf_to_outcome_path"]],
        "Precision KG": [mp["nodes"], mp["edges"], mp["density"], mp["components"],
                         mp["avg_degree"], mp["avg_rf_to_outcome_path"]],
    })
    comp.to_csv(TABLES / "t8_kg_comparison.csv", index=False)

    print("=== Knowledge Graph summary ===")
    print("\nGeneral KG node types:", mg["node_types"])
    print("General KG relationships:", mg["relationships"])
    print("\nComparison:")
    print(comp.to_string(index=False))


if __name__ == "__main__":
    main()

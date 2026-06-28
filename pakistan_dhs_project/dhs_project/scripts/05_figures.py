"""
=============================================================================
05_figures.py
Generates the figures used in the report from the real result tables:
  - National mortality trends (2012 vs 2017)
  - Under-5 mortality by province
  - Mortality gradients by wealth and mother's education
  - Maternal healthcare continuum
  - Child nutrition
  - Knowledge graph schema
  - Interactive KG (PyVis HTML)
=============================================================================
"""
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import networkx as nx
from pathlib import Path
import warnings
warnings.filterwarnings("ignore")

BASE = Path(__file__).resolve().parent.parent
TABLES = BASE / "output" / "tables"
FIGS = BASE / "output" / "figures"
GRAPHS = BASE / "output" / "graphs"
HTML = BASE / "output" / "kg_html"
for d in (FIGS, HTML):
    d.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "figure.dpi": 150, "savefig.dpi": 200,
    "font.family": "DejaVu Sans", "font.size": 11,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.alpha": 0.25, "grid.linewidth": 0.6,
})
C2012, C2017 = "#1F77B4", "#D62728"
NODE_COLORS = {
    "Mother": "#4A90D9", "Child": "#F5A623", "Region": "#9B59B6",
    "HealthOutcome": "#E74C3C", "RiskFactor": "#E67E22",
    "TimePoint": "#95A5A6", "NutritionOutcome": "#8E44AD",
}


def fig_national_trends():
    df = pd.read_csv(TABLES / "t1_national_mortality.csv")
    df = df[df["Survey"].str.startswith("PDHS")]
    inds = ["NMR", "IMR", "U5MR"]
    v12 = df.iloc[0][inds].astype(float).values
    v17 = df.iloc[1][inds].astype(float).values
    x = np.arange(len(inds)); w = 0.38
    fig, ax = plt.subplots(figsize=(8, 5))
    b1 = ax.bar(x - w/2, v12, w, label="PDHS 2012-13", color=C2012)
    b2 = ax.bar(x + w/2, v17, w, label="PDHS 2017-18", color=C2017)
    ax.bar_label(b1, fmt="%.0f", padding=3, fontsize=10)
    ax.bar_label(b2, fmt="%.0f", padding=3, fontsize=10)
    ax.set_xticks(x)
    ax.set_xticklabels(["Neonatal\n(NMR)", "Infant\n(IMR)", "Under-five\n(U5MR)"])
    ax.set_ylabel("Deaths per 1,000 live births")
    ax.set_title("Child mortality in Pakistan, 2012-13 and 2017-18")
    ax.legend(frameon=False)
    ax.set_ylim(0, max(v12.max(), v17.max()) * 1.18)
    plt.tight_layout(); plt.savefig(FIGS / "fig1_national_trends.png"); plt.close()
    print("  fig1_national_trends")


def fig_province():
    df = pd.read_csv(TABLES / "t2_mortality_by_province.csv")
    piv = df.pivot_table(index="Province", columns="Year", values="U5MR")
    piv = piv.sort_values(2012, na_position="last")
    prov = piv.index.tolist()
    y = np.arange(len(prov)); h = 0.38
    fig, ax = plt.subplots(figsize=(9, 6))
    v12 = piv.get(2012); v17 = piv.get(2017)
    ax.barh(y + h/2, v12, h, label="2012-13", color=C2012)
    ax.barh(y - h/2, v17, h, label="2017-18", color=C2017)
    ax.set_yticks(y); ax.set_yticklabels(prov)
    ax.set_xlabel("Under-5 mortality rate (per 1,000 live births)")
    ax.set_title("Under-five mortality by province")
    ax.legend(frameon=False, loc="lower right")
    ax.grid(axis="y", visible=False)
    plt.tight_layout(); plt.savefig(FIGS / "fig2_province_u5mr.png"); plt.close()
    print("  fig2_province_u5mr")


def fig_gradients():
    wealth = pd.read_csv(TABLES / "t5_mortality_by_wealth.csv")
    edu = pd.read_csv(TABLES / "t4_mortality_by_education.csv")
    worder = ["Poorest", "Poorer", "Middle", "Richer", "Richest"]
    eorder = ["No education", "Primary", "Secondary", "Higher"]
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.2))

    for ax, df, order, title in [
        (axes[0], wealth, worder, "By household wealth quintile"),
        (axes[1], edu, eorder, "By mother's education"),
    ]:
        col = df.columns[0]
        piv = df.pivot_table(index=col, columns="Year", values="U5MR").reindex(order)
        x = np.arange(len(order)); w = 0.38
        b1 = ax.bar(x - w/2, piv.get(2012), w, label="2012-13", color=C2012)
        b2 = ax.bar(x + w/2, piv.get(2017), w, label="2017-18", color=C2017)
        ax.bar_label(b1, fmt="%.0f", fontsize=9, padding=2)
        ax.bar_label(b2, fmt="%.0f", fontsize=9, padding=2)
        ax.set_xticks(x); ax.set_xticklabels(order, rotation=20, ha="right")
        ax.set_ylabel("U5MR (per 1,000 live births)")
        ax.set_title(title); ax.legend(frameon=False)
    fig.suptitle("Socioeconomic gradients in under-five mortality", y=1.02, fontsize=13)
    plt.tight_layout(); plt.savefig(FIGS / "fig3_gradients.png", bbox_inches="tight"); plt.close()
    print("  fig3_gradients")


def fig_maternal():
    df = pd.read_csv(TABLES / "t6_maternal_care.csv")
    labels = df["Indicator (%)"].tolist()
    v12 = df["PDHS 2012-13"].values; v17 = df["PDHS 2017-18"].values
    x = np.arange(len(labels)); w = 0.38
    fig, ax = plt.subplots(figsize=(10, 5.2))
    b1 = ax.bar(x - w/2, v12, w, label="2012-13", color=C2012)
    b2 = ax.bar(x + w/2, v17, w, label="2017-18", color=C2017)
    ax.bar_label(b1, fmt="%.0f", fontsize=9, padding=2)
    ax.bar_label(b2, fmt="%.0f", fontsize=9, padding=2)
    ax.set_xticks(x); ax.set_xticklabels(labels, rotation=18, ha="right")
    ax.set_ylabel("Coverage (%)"); ax.set_ylim(0, 100)
    ax.set_title("Maternal healthcare continuum")
    ax.legend(frameon=False)
    plt.tight_layout(); plt.savefig(FIGS / "fig4_maternal_care.png", bbox_inches="tight"); plt.close()
    print("  fig4_maternal_care")


def fig_nutrition():
    df = pd.read_csv(TABLES / "t7_child_nutrition.csv")
    labels = ["Stunting", "Underweight", "Wasting"]
    v12 = df["PDHS 2012-13"].values; v17 = df["PDHS 2017-18"].values
    x = np.arange(len(labels)); w = 0.38
    fig, ax = plt.subplots(figsize=(8, 5))
    b1 = ax.bar(x - w/2, v12, w, label="2012-13", color=C2012)
    b2 = ax.bar(x + w/2, v17, w, label="2017-18", color=C2017)
    ax.bar_label(b1, fmt="%.0f", fontsize=10, padding=2)
    ax.bar_label(b2, fmt="%.0f", fontsize=10, padding=2)
    ax.set_xticks(x); ax.set_xticklabels(labels)
    ax.set_ylabel("Prevalence (%)")
    ax.set_title("Child undernutrition (under-5)")
    ax.legend(frameon=False)
    plt.tight_layout(); plt.savefig(FIGS / "fig5_nutrition.png"); plt.close()
    print("  fig5_nutrition")


def fig_schema():
    fig, ax = plt.subplots(figsize=(13, 8.5))
    ax.set_xlim(0, 13); ax.set_ylim(0, 9); ax.axis("off")
    pos = {
        "TimePoint": (1.6, 7.6), "Region": (6.5, 8.1), "Mother": (3.6, 5.4),
        "Child": (9.4, 5.4), "RiskFactor": (1.6, 3.0),
        "HealthOutcome": (11.3, 3.0), "NutritionOutcome": (7.0, 1.4),
    }
    for nt, (x, y) in pos.items():
        ax.add_patch(plt.Circle((x, y), 0.62, color=NODE_COLORS[nt], zorder=3, alpha=0.92))
        ax.text(x, y, nt, ha="center", va="center", color="white",
                fontsize=8.2, fontweight="bold", zorder=4)
    edges = [
        ("Mother", "Child", "MOTHER_OF"),
        ("Mother", "Region", "LOCATED_IN"),
        ("Mother", "RiskFactor", "HAS_RISK_FACTOR"),
        ("Mother", "TimePoint", "SURVEYED_IN"),
        ("Child", "HealthOutcome", "EXPERIENCED_OUTCOME"),
        ("Child", "NutritionOutcome", "EXPERIENCED_OUTCOME"),
    ]
    for s, t, rel in edges:
        x1, y1 = pos[s]; x2, y2 = pos[t]
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                    arrowprops=dict(arrowstyle="-|>", color="#555",
                                    lw=1.5, mutation_scale=16), zorder=2)
        ax.text((x1+x2)/2, (y1+y2)/2 + 0.13, rel, ha="center", fontsize=7,
                color="#333", bbox=dict(boxstyle="round,pad=0.12",
                fc="white", ec="none", alpha=0.75))
    leg = [mpatches.Patch(color=c, label=n) for n, c in NODE_COLORS.items()]
    ax.legend(handles=leg, loc="lower left", fontsize=8.5, framealpha=0.9,
              title="Node types", ncol=2)
    ax.set_title("Pakistan DHS knowledge graph schema",
                 fontsize=14, fontweight="bold", pad=12)
    plt.tight_layout(); plt.savefig(FIGS / "fig6_kg_schema.png"); plt.close()
    print("  fig6_kg_schema")


def interactive_kg():
    try:
        from pyvis.network import Network
    except ImportError:
        print("  (pyvis unavailable, skipping interactive KG)")
        return
    G = nx.read_graphml(str(GRAPHS / "kg_precision.graphml"))
    # keep a legible sample: all static nodes + a subset of mothers/children
    keep = [n for n, d in G.nodes(data=True)
            if d.get("node_type") not in ("Mother", "Child")]
    moms = [n for n, d in G.nodes(data=True) if d.get("node_type") == "Mother"][:120]
    keep += moms
    keep += [v for m in moms for v in G.successors(m)
             if G.nodes[v].get("node_type") == "Child"]
    H = G.subgraph(set(keep))
    net = Network(height="720px", width="100%", directed=True,
                  bgcolor="#0f1117", font_color="white")
    net.barnes_hut(gravity=-12000, central_gravity=0.3, spring_length=120)
    for n, d in H.nodes(data=True):
        nt = d.get("node_type", "?")
        net.add_node(n, label=d.get("label", nt),
                     color=NODE_COLORS.get(nt, "#AAA"),
                     size={"Region": 32, "HealthOutcome": 26, "RiskFactor": 22,
                           "TimePoint": 30}.get(nt, 12),
                     title=f"{nt}: {d.get('label','')}")
    for s, t, d in H.edges(data=True):
        net.add_edge(s, t, title=d.get("relationship", ""))
    net.write_html(str(HTML / "interactive_precision_kg.html"))
    print("  interactive_precision_kg.html")


def main():
    print("Generating figures...")
    fig_national_trends()
    fig_province()
    fig_gradients()
    fig_maternal()
    fig_nutrition()
    fig_schema()
    interactive_kg()
    print("Done.")


if __name__ == "__main__":
    main()

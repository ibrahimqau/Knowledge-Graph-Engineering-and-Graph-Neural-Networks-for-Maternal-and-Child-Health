# Pakistan DHS Knowledge Graph and GNN Pipeline
### Maternal and Child Health, 2012-13 and 2017-18

A complete, reproducible pipeline that turns the Pakistan Demographic and Health
Survey microdata into a knowledge graph, a set of validated health indicators,
and a comparison of graph based prediction models. The accompanying paper
(`report/report.pdf`) presents both case studies for the final term assessment.

---

## What this produces

**The written paper** `report/report.pdf` (18 pages), with all numbers computed
from the real microdata.

**Validated indicators** (every figure matches the published survey reports):
- Child mortality fell: under-5 from 84 to 69, infant from 72 to 61, neonatal from 55 to 42 (per 1,000 live births)
- Maternal care rose: 4+ antenatal visits 37% to 52%, skilled delivery 57% to 70%, facility delivery 53% to 70%
- Undernutrition fell: stunting 44% to 37%, underweight 29% to 23%, wasting 11% to 7%

**The knowledge graph** in `output/graphs/` (GraphML, opens in Gephi or Cytoscape)
plus an interactive view in `output/kg_html/`.

**The model comparison** showing the transformer attention model beats a plain
graph network and a feature-only baseline at predicting child death.

---

## Folder layout

```
dhs_project/
  data/
    raw/        <- put the ten survey files here
    clean/      <- derived analysis tables (created by the pipeline)
  scripts/
    01_extract_child_mortality.py   reads births, reconstructs 2017 from IR
    02_mortality_rates.py           synthetic cohort NMR/IMR/U5MR + stratified
    03_maternal_and_nutrition.py    antenatal, delivery, nutrition indicators
    04_build_kg.py                  builds general and precision graphs
    05_figures.py                   all figures + interactive graph
    06_gnn_txgnn.py                 baseline vs GraphSAGE vs transformer
  output/
    figures/    seven figures used in the paper
    tables/     every result table as CSV
    graphs/     knowledge graph in GraphML
    kg_html/    interactive graph (open in a browser)
  report/
    report.tex  the paper source
    report.pdf  the compiled paper
    references.bib
  requirements.txt
  run_all.py
```

---

## How to run

```bash
pip install -r requirements.txt
python run_all.py
```

To rebuild the paper:

```bash
cd report
pdflatex report.tex && bibtex report && pdflatex report.tex && pdflatex report.tex
```

---

## Data note

The 2017-18 birth file was supplied in fixed width text rather than Stata format.
The pipeline reconstructs the 2017 birth histories from the women's recode
(`PKIR71FL.DTA`), which holds the same information in its wide birth columns, so
no external dictionary is needed.

Mortality is estimated with the synthetic cohort life table over the five years
before each survey, the same method used in the official reports, with survey
sample weights applied throughout.

---

## Method summary

**Child mortality.** Age segments across the first five years; a conditional
death probability per segment; survival is the product of one minus those
probabilities; the rate is one thousand times one minus survival. Weighted.

**Knowledge graph.** Seven node types (Mother, Child, Household, Region,
HealthOutcome, RiskFactor, TimePoint) and six relationship types (`MOTHER_OF`,
`EXPERIENCED_OUTCOME`, `LOCATED_IN`, `HAS_RISK_FACTOR`, `SURVEYED_IN`,
`TEMPORAL_COMPARISON`).

**Models.** A feed forward baseline, a GraphSAGE graph network, and a feature
tokenised transformer with attention based neighbourhood aggregation, all
trained on the same split and features. Average precision is the headline metric
because child death is a rare event.

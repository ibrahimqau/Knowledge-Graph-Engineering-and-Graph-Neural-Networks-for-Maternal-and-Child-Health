"""
=============================================================================
01_extract_child_mortality.py
Extracts birth-history records and computes child mortality (NMR, IMR, U5MR)
from Pakistan DHS 2012-13 (PKBR61FL.DTA) and 2017-18 (reconstructed from
PKIR71FL.DTA, because the 2017 births file was supplied in flat .DAT format).

Methodology
-----------
We use a true-cohort direct method restricted to births in the 120 months
(10 years) preceding each survey. For the probability of dying before exact
age X months (q_X):

    died_before_X   = child is dead AND age-at-death < X
    survived_to_X   = (alive AND current age >= X) OR (dead AND age-at-death >= X)
    denominator     = died_before_X OR survived_to_X      (censored cases excluded)
    q_X             = sum(w * died_before_X) / sum(w * denominator)
    rate (/1000)    = 1000 * q_X

Sample weights w = v005 / 1,000,000 are applied throughout so that estimates
are nationally representative, following the standard DHS weighting procedure.
=============================================================================
"""

import sys
import numpy as np
import pandas as pd
import pyreadstat
from pathlib import Path
import warnings
warnings.filterwarnings("ignore")

BASE = Path(__file__).resolve().parent.parent
RAW = BASE / "data" / "raw"
CLEAN = BASE / "data" / "clean"
CLEAN.mkdir(parents=True, exist_ok=True)

REGION = {1: "Punjab", 2: "Sindh", 3: "Khyber Pakhtunkhwa", 4: "Balochistan",
          5: "Gilgit-Baltistan", 6: "Islamabad (ICT)", 7: "Azad Jammu & Kashmir",
          8: "FATA"}
RESIDENCE = {1: "Urban", 2: "Rural"}
EDU = {0: "No education", 1: "Primary", 2: "Secondary", 3: "Higher"}
WEALTH = {1: "Poorest", 2: "Poorer", 3: "Middle", 4: "Richer", 5: "Richest"}


def extract_2012_births():
    """Read the 2012 births recode directly."""
    cols = ["caseid", "v005", "v008", "v024", "v025", "v106", "v190",
            "bidx", "bord", "b3", "b4", "b5", "b7"]
    print("Reading PKBR61FL.DTA (2012 births)...")
    df, meta = pyreadstat.read_dta(str(RAW / "PKBR61FL.DTA"), usecols=cols)
    df.columns = df.columns.str.lower()
    df["survey_year"] = 2012
    print(f"  {len(df):,} birth records")
    return df


def reconstruct_2017_births():
    """
    Reconstruct the 2017 birth history from the women's recode (wide -> long).
    Each woman has up to 20 birth slots: b3_01.., b4_01.., b5_01.., b7_01.., bord_01..
    """
    base_cols = ["caseid", "v005", "v008", "v024", "v025", "v106", "v190"]
    bh_cols = []
    for i in range(1, 21):
        s = f"{i:02d}"
        bh_cols += [f"b3_{s}", f"b4_{s}", f"b5_{s}", f"b7_{s}", f"bord_{s}"]
    print("Reading PKIR71FL.DTA (2017 women, reconstructing births)...")
    df, meta = pyreadstat.read_dta(str(RAW / "PKIR71FL.DTA"),
                                   usecols=base_cols + bh_cols)
    df.columns = df.columns.str.lower()

    # Reshape wide to long
    records = []
    base_arr = df[base_cols].values
    for i in range(1, 21):
        s = f"{i:02d}"
        sub = pd.DataFrame({
            "caseid": df["caseid"], "v005": df["v005"], "v008": df["v008"],
            "v024": df["v024"], "v025": df["v025"], "v106": df["v106"],
            "v190": df["v190"],
            "bidx": i,
            "bord": df[f"bord_{s}"],
            "b3": df[f"b3_{s}"], "b4": df[f"b4_{s}"],
            "b5": df[f"b5_{s}"], "b7": df[f"b7_{s}"],
        })
        sub = sub.dropna(subset=["b3"])  # keep only actual births
        records.append(sub)
    long = pd.concat(records, ignore_index=True)
    long["survey_year"] = 2017
    print(f"  {len(long):,} birth records reconstructed")
    return long


def add_mortality_flags(df):
    """Add age-at-interview, exposure, and mortality category columns."""
    df = df.copy()
    for c in ["b3", "b4", "b5", "b7", "v008", "v005", "v024", "v025", "v106", "v190"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df["weight"] = df["v005"] / 1_000_000.0
    df["months_since_birth"] = df["v008"] - df["b3"]   # current age if alive
    df["alive"] = (df["b5"] == 1)
    df["aad"] = df["b7"]                                # age at death (months); NaN if alive
    # Births in the 10 years preceding survey
    df["in_window"] = df["months_since_birth"].between(0, 120, inclusive="both")
    # Labels
    df["region"] = df["v024"].map(REGION)
    df["residence"] = df["v025"].map(RESIDENCE)
    df["education"] = df["v106"].map(EDU)
    df["wealth"] = df["v190"].map(WEALTH)

    def cat(r):
        if r["alive"]:
            return "Alive"
        a = r["aad"]
        if pd.isna(a):
            return "Dead (age unknown)"
        if a < 1:
            return "Neonatal death"
        if a < 12:
            return "Post-neonatal infant death"
        if a < 60:
            return "Child death (12-59 mo)"
        return "Death at/after 60 mo"
    df["mortality_category"] = df.apply(cat, axis=1)
    return df


def main():
    df12 = add_mortality_flags(extract_2012_births())
    df17 = add_mortality_flags(reconstruct_2017_births())
    allb = pd.concat([df12, df17], ignore_index=True)
    allb["v008"] = pd.concat([df12["v008"], df17["v008"]], ignore_index=True)
    keep = ["caseid", "survey_year", "weight", "region", "residence",
            "education", "wealth", "bidx", "bord", "b3", "b4", "v008",
            "alive", "aad", "months_since_birth", "in_window",
            "mortality_category"]
    allb = allb[keep]
    allb["child_sex"] = allb["b4"].map({1: "Male", 2: "Female"})
    out = CLEAN / "births_all.csv"
    allb.to_csv(out, index=False)
    print(f"\nSaved {len(allb):,} births to {out}")
    print("\nWithin 10-year window:")
    print(allb[allb["in_window"]].groupby("survey_year")["mortality_category"]
          .value_counts().to_string())


if __name__ == "__main__":
    main()

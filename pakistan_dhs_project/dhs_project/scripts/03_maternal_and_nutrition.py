"""
=============================================================================
03_maternal_and_nutrition.py
Maternal healthcare access (antenatal care, skilled birth attendance,
facility delivery, postnatal check) from the women's recodes, and child
nutritional status (stunting, wasting, underweight) from the children's
recodes, for both survey rounds. All estimates apply DHS sample weights and
refer to the most recent birth in the three years preceding the survey.
=============================================================================
"""
import numpy as np
import pandas as pd
import pyreadstat
from pathlib import Path
import warnings
warnings.filterwarnings("ignore")

BASE = Path(__file__).resolve().parent.parent
RAW = BASE / "data" / "raw"
CLEAN = BASE / "data" / "clean"
TABLES = BASE / "output" / "tables"
for d in (CLEAN, TABLES):
    d.mkdir(parents=True, exist_ok=True)

REGION = {1: "Punjab", 2: "Sindh", 3: "Khyber Pakhtunkhwa", 4: "Balochistan",
          5: "Gilgit-Baltistan", 6: "Islamabad (ICT)", 7: "Azad Jammu & Kashmir",
          8: "FATA"}
RES = {1: "Urban", 2: "Rural"}
EDU = {0: "No education", 1: "Primary", 2: "Secondary", 3: "Higher"}
WEALTH = {1: "Poorest", 2: "Poorer", 3: "Middle", 4: "Richer", 5: "Richest"}

IR_FILES = {2012: "PKIR61FL.DTA", 2017: "PKIR71FL.DTA"}
KR_FILES = {2012: "PKKR61FL.DTA", 2017: "PKKR71FL.DTA"}


# --------------------------------------------------------------------------
def maternal_indicators():
    cols = ["caseid", "v005", "v008", "v011", "v024", "v025", "v106", "v190",
            "v201", "v212", "v437", "v445",
            "m14_1", "m15_1", "m3a_1", "m3b_1", "m70_1", "b3_01", "b19_01"]
    frames = []
    for yr, f in IR_FILES.items():
        avail = pyreadstat.read_dta(str(RAW / f), metadataonly=True)[1].column_names
        use = [c for c in cols if c in avail]
        df, _ = pyreadstat.read_dta(str(RAW / f), usecols=use)
        df.columns = df.columns.str.lower()
        df["survey_year"] = yr
        df["weight"] = df["v005"] / 1_000_000.0

        # Restrict to women with a birth in the last 3 years (months_since < 36)
        if "b3_01" in df.columns:
            df["months_since_last_birth"] = df["v008"] - df["b3_01"]
            df = df[df["months_since_last_birth"].between(0, 36)]

        # Antenatal care: 4+ visits (code 98 = don't know -> treat as missing)
        anc = pd.to_numeric(df.get("m14_1"), errors="coerce")
        df["anc4plus"] = np.where(anc == 98, np.nan, (anc >= 4).astype(float))
        df["anc_any"] = np.where(anc == 98, np.nan, (anc >= 1).astype(float))

        # Skilled birth attendant: doctor or nurse/midwife/LHV
        sba = ((pd.to_numeric(df.get("m3a_1"), errors="coerce") == 1) |
               (pd.to_numeric(df.get("m3b_1"), errors="coerce") == 1)).astype(float)
        df["skilled_attendant"] = sba

        # Facility delivery: place code >= 20 (public or private sector)
        place = pd.to_numeric(df.get("m15_1"), errors="coerce")
        df["facility_delivery"] = (place >= 20).astype(float)

        # Postnatal check for baby within 2 months
        pnc = pd.to_numeric(df.get("m70_1"), errors="coerce")
        df["postnatal_check"] = (pnc == 1).astype(float)

        for src, lab in [("v024", "region"), ("v025", "residence"),
                         ("v106", "education"), ("v190", "wealth")]:
            mp = {"v024": REGION, "v025": RES, "v106": EDU, "v190": WEALTH}[src]
            df[lab] = df[src].map(mp)

        frames.append(df)
    out = pd.concat(frames, ignore_index=True)
    out.to_csv(CLEAN / "maternal_care.csv", index=False)
    return out


def wmean(df, col):
    d = df[[col, "weight"]].dropna()
    if d["weight"].sum() == 0 or len(d) == 0:
        return np.nan
    return 100.0 * np.average(d[col], weights=d["weight"])


def maternal_table(mat):
    inds = [("anc4plus", "ANC 4+ visits"),
            ("anc_any", "Any ANC"),
            ("skilled_attendant", "Skilled birth attendant"),
            ("facility_delivery", "Facility delivery"),
            ("postnatal_check", "Postnatal check (baby)")]
    rows = []
    for col, lab in inds:
        r = {"Indicator (%)": lab}
        for yr in [2012, 2017]:
            sub = mat[(mat.survey_year == yr) & (mat.weight > 0)]
            r[f"PDHS {yr}-{'13' if yr==2012 else '18'}"] = round(wmean(sub, col), 1)
        a = r["PDHS 2012-13"]; b = r["PDHS 2017-18"]
        r["Change (pp)"] = round(b - a, 1)
        rows.append(r)
    df = pd.DataFrame(rows)
    df.to_csv(TABLES / "t6_maternal_care.csv", index=False)
    return df


# --------------------------------------------------------------------------
def nutrition_indicators():
    cols = ["caseid", "v005", "v024", "v025", "v106", "v190",
            "b4", "hw1", "hw70", "hw71", "hw72"]
    frames = []
    for yr, f in KR_FILES.items():
        avail = pyreadstat.read_dta(str(RAW / f), metadataonly=True)[1].column_names
        use = [c for c in cols if c in avail]
        df, _ = pyreadstat.read_dta(str(RAW / f), usecols=use)
        df.columns = df.columns.str.lower()
        df["survey_year"] = yr
        df["weight"] = df["v005"] / 1_000_000.0
        # z-scores stored as value*100; 9996-9998 are flags -> missing
        for z in ["hw70", "hw71", "hw72"]:
            v = pd.to_numeric(df[z], errors="coerce")
            df[z] = np.where(v >= 9000, np.nan, v / 100.0)
        df["stunted"] = np.where(df["hw70"].notna(), (df["hw70"] < -2).astype(float), np.nan)
        df["underweight"] = np.where(df["hw71"].notna(), (df["hw71"] < -2).astype(float), np.nan)
        df["wasted"] = np.where(df["hw72"].notna(), (df["hw72"] < -2).astype(float), np.nan)
        for src, lab in [("v024", "region"), ("v025", "residence"),
                         ("v106", "education"), ("v190", "wealth")]:
            mp = {"v024": REGION, "v025": RES, "v106": EDU, "v190": WEALTH}[src]
            df[lab] = df[src].map(mp)
        frames.append(df)
    out = pd.concat(frames, ignore_index=True)
    out.to_csv(CLEAN / "nutrition.csv", index=False)
    return out


def nutrition_table(nut):
    inds = [("stunted", "Stunting (HAZ < -2 SD)"),
            ("underweight", "Underweight (WAZ < -2 SD)"),
            ("wasted", "Wasting (WHZ < -2 SD)")]
    rows = []
    for col, lab in inds:
        r = {"Indicator (%)": lab}
        for yr in [2012, 2017]:
            sub = nut[(nut.survey_year == yr) & (nut.weight > 0)]
            r[f"PDHS {yr}-{'13' if yr==2012 else '18'}"] = round(wmean(sub, col), 1)
        a = r["PDHS 2012-13"]; b = r["PDHS 2017-18"]
        r["Change (pp)"] = round(b - a, 1)
        rows.append(r)
    df = pd.DataFrame(rows)
    df.to_csv(TABLES / "t7_child_nutrition.csv", index=False)
    return df


def main():
    print("Extracting maternal healthcare indicators...")
    mat = maternal_indicators()
    mt = maternal_table(mat)
    print(mt.to_string(index=False))

    print("\nExtracting child nutrition indicators...")
    nut = nutrition_indicators()
    nt = nutrition_table(nut)
    print(nt.to_string(index=False))


if __name__ == "__main__":
    main()

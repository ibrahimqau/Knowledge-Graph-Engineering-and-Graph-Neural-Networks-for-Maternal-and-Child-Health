"""
02_mortality_rates.py
Weighted child mortality (NMR, IMR, U5MR) via the DHS synthetic-cohort
life-table method over the 60 months preceding each survey.
Age segments (months): [0,1)[1,3)[3,6)[6,12)[12,24)[24,36)[36,48)[48,60)
q_i = D_i / N_i ; survival = prod(1-q_i) ; rate = 1000*(1-survival).
"""
import numpy as np, pandas as pd
from pathlib import Path
import warnings; warnings.filterwarnings("ignore")

BASE = Path(__file__).resolve().parent.parent
CLEAN = BASE/"data"/"clean"; TABLES = BASE/"output"/"tables"
TABLES.mkdir(parents=True, exist_ok=True)
SEGMENTS = [(0,1),(1,3),(3,6),(6,12),(12,24),(24,36),(36,48),(48,60)]
PERIOD = 60

def synthetic_cohort(df, upto):
    w=df["weight"].values; b3=df["b3"].values; v008=df["v008"].values
    alive=df["alive"].values; aad=df["aad"].values; age_now=v008-b3
    ref_lo=v008-PERIOD; ref_hi=v008; survival=1.0
    for (a,b) in SEGMENTS:
        if a>=upto: break
        entry=b3+a; exit_=b3+b; dcmc=b3+aad
        died_seg=(~alive)&(aad>=a)&(aad<b)
        death_in_period=died_seg&(dcmc>=ref_lo)&(dcmc<ref_hi)
        reached_a=(alive&(age_now>=a))|((~alive)&(aad>=a))
        overlap=(entry<ref_hi)&(exit_>ref_lo)
        at_risk=reached_a&overlap
        D=np.nansum(w[death_in_period]); N=np.nansum(w[at_risk])
        q=D/N if N>0 else 0.0; survival*=(1-q)
    return 1000.0*(1-survival)

def rates_for(df):
    df=df[df["in_window"]]
    if len(df)==0: return {"NMR":np.nan,"IMR":np.nan,"U5MR":np.nan,"N_births":0}
    return {"NMR":round(synthetic_cohort(df,1),1),
            "IMR":round(synthetic_cohort(df,12),1),
            "U5MR":round(synthetic_cohort(df,60),1),"N_births":int(len(df))}

def national_table(births):
    rows=[]
    for yr in [2012,2017]:
        r=rates_for(births[births["survey_year"]==yr])
        r["Survey"]=f"PDHS {yr}-{'13' if yr==2012 else '18'}"; rows.append(r)
    df=pd.DataFrame(rows)[["Survey","NMR","IMR","U5MR","N_births"]]
    chg={}
    for m in ["NMR","IMR","U5MR"]:
        a,b=df.loc[0,m],df.loc[1,m]; chg[m]=f"{b-a:+.1f} ({(b-a)/a*100:+.1f}%)"
    df.loc[len(df)]=["Change 2012 to 2017",chg["NMR"],chg["IMR"],chg["U5MR"],""]
    return df

def stratified_table(births, by, label):
    rows=[]
    for yr in [2012,2017]:
        sub=births[(births["survey_year"]==yr)&(births["in_window"])]
        for g,gdf in sub.groupby(by):
            if pd.isna(g) or len(gdf)<25 or gdf["weight"].sum()<1e-6: continue
            r=rates_for(gdf.assign(in_window=True)); r[label]=g; r["Year"]=yr; rows.append(r)
    df=pd.DataFrame(rows)
    return df[[label,"Year","NMR","IMR","U5MR","N_births"]].sort_values([label,"Year"])

def main():
    births=pd.read_csv(CLEAN/"births_all.csv")
    nat=national_table(births); nat.to_csv(TABLES/"t1_national_mortality.csv",index=False)
    print("=== National child mortality, 5-year synthetic cohort (per 1,000) ===")
    print(nat.to_string(index=False))
    for by,label,fname in [("region","Province","t2_mortality_by_province"),
                           ("residence","Residence","t3_mortality_by_residence"),
                           ("education","Mothers_education","t4_mortality_by_education"),
                           ("wealth","Wealth_quintile","t5_mortality_by_wealth")]:
        t=stratified_table(births,by,label); t.to_csv(TABLES/f"{fname}.csv",index=False)
        print(f"\n=== Child mortality by {label.replace('_',' ')} ===")
        print(t.to_string(index=False))

if __name__=="__main__": main()

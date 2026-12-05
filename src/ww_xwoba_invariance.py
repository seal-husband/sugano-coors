"""xwOBAはEV/LAのみの関数(球場を知らない)なので、同じEV/LAビンではCoorsも他球場もxwOBAは
ほぼ同一のはず。一方、実wOBAはビン内でも球場によって違うはず。両方を直接確認する。"""
import sys
sys.stdout.reconfigure(encoding="utf-8")
import pandas as pd, numpy as np
from scipy import stats
pd.set_option("display.width", 240)

def load(p,yr):
    d=pd.read_parquet(p); d=d[d["game_type"]=="R"].copy(); d["year"]=yr
    d["coors"]=d["home_team"].eq("COL")
    return d
raw=pd.concat([load("../data/statcast_2025.parquet",2025),
               load("../data/statcast_2026.parquet",2026)], ignore_index=True)
b=raw[raw.launch_speed.notna()&raw.launch_angle.notna()&raw.estimated_woba_using_speedangle.notna()
      &raw.woba_value.notna()&(raw.woba_denom>0)].copy()

b["ev_bin"]=pd.cut(b.launch_speed,[0,80,90,95,100,105,130])
b["la_bin"]=pd.cut(b.launch_angle,[-90,0,10,20,30,40,90])

piv=b.groupby(["ev_bin","la_bin"], observed=True).apply(lambda t: pd.Series({
    "n_Coors":t.coors.sum(), "n_他":(~t.coors).sum(),
    "xwOBA_Coors":t.loc[t.coors,"estimated_woba_using_speedangle"].mean(),
    "xwOBA_他":t.loc[~t.coors,"estimated_woba_using_speedangle"].mean(),
    "実wOBA_Coors":t.loc[t.coors,"woba_value"].mean(),
    "実wOBA_他":t.loc[~t.coors,"woba_value"].mean(),
}), include_groups=False)
piv=piv.dropna()
piv=piv[(piv.n_Coors>=25)]
piv["xwOBA差"]=piv["xwOBA_Coors"]-piv["xwOBA_他"]
piv["実wOBA差"]=piv["実wOBA_Coors"]-piv["実wOBA_他"]
print("="*110)
print("EV×LAビンごとの xwOBA差 と 実wOBA差(Coors − 他球場)")
print("="*110)
print(piv[["n_Coors","n_他","xwOBA_Coors","xwOBA_他","xwOBA差","実wOBA_Coors","実wOBA_他","実wOBA差"]].round(4).to_string())

w=piv.n_Coors
print(f"\n加重平均(Coors打球数で加重):")
print(f"  xwOBA差 = {(piv['xwOBA差']*w).sum()/w.sum():+.5f}")
print(f"  実wOBA差 = {(piv['実wOBA差']*w).sum()/w.sum():+.5f}")

# 統計的検定: xwOBA差は0と区別できるか、実wOBA差は?
t_xw=stats.ttest_1samp(piv["xwOBA差"], 0)
t_w =stats.ttest_1samp(piv["実wOBA差"], 0)
print(f"\nビン間でのt検定(xwOBA差=0か): t={t_xw.statistic:.2f} p={t_xw.pvalue:.4f}")
print(f"ビン間でのt検定(実wOBA差=0か): t={t_w.statistic:.2f} p={t_w.pvalue:.4f}")

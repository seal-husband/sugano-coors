import sys
sys.stdout.reconfigure(encoding="utf-8")
import pandas as pd, numpy as np
from scipy import stats
pd.set_option("display.width", 220)
SUG=608372
AB={"single","double","triple","home_run","strikeout","strikeout_double_play","field_out","force_out",
    "grounded_into_double_play","double_play","triple_play","fielders_choice","fielders_choice_out","field_error","other_out"}
df=pd.read_parquet("../data/statcast_2026.parquet")
df=df[(df.pitcher==SUG)&(df.game_type=="R")&(df.pitch_type=="FS")].copy()
df["coors"]=df.home_team.eq("COL")
pa=df[df.events.notna()&(df.events!="")].copy()
ab=pa[pa.events.isin(AB)].copy()
ab["hit"]=ab.events.isin(["single","double","triple","home_run"]).astype(float)

for lab,t in [("クアーズ",ab[ab.coors]),("他球場",ab[~ab.coors])]:
    pat=pa[pa.coors] if lab=="クアーズ" else pa[~pa.coors]
    avg=t.hit.mean()
    woba=pat.woba_value.sum()/pat.woba_denom.sum() if pat.woba_denom.sum()>0 else np.nan
    xwoba=pat["estimated_woba_using_speedangle"].mean()
    print(f"  {lab}: FS終了打席={len(pat)}  AB={len(t)}  被打率={avg:.3f}  実wOBA={woba:.3f}  xwOBA={xwoba:.3f}")

c,o = ab[ab.coors], ab[~ab.coors]
ct=np.array([[int(c.hit.sum()), len(c)-int(c.hit.sum())],[int(o.hit.sum()), len(o)-int(o.hit.sum())]])
print(f"\n被打率の差: Fisher p={stats.fisher_exact(ct)[1]:.4f}")
tw=stats.ttest_ind(pa.loc[pa.coors,'estimated_woba_using_speedangle'].dropna(), pa.loc[~pa.coors,'estimated_woba_using_speedangle'].dropna(), equal_var=False)
print(f"xwOBAの差: p={tw.pvalue:.4f}")

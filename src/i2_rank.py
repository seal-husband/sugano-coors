import sys
sys.stdout.reconfigure(encoding="utf-8")
import pandas as pd, numpy as np
AB={"single","double","triple","home_run","strikeout","strikeout_double_play","field_out","force_out",
    "grounded_into_double_play","double_play","triple_play","fielders_choice","fielders_choice_out","field_error","other_out"}
df=pd.read_parquet("../data/statcast_2026.parquet")
df=df[df["game_type"]=="R"]
p=df[df["events"].notna()&(df["events"]!="")].copy()
p["on"]=p[["on_1b","on_2b","on_3b"]].notna().sum(axis=1)>0
p["is_ab"]=p["events"].isin(AB); p["is_k"]=p["events"].isin(["strikeout","strikeout_double_play"])
a=p[p["is_ab"]&(p["estimated_slg_using_speedangle"].notna()|p["is_k"])].copy()
a["xiso"]=a["estimated_slg_using_speedangle"].fillna(0.0)-a["estimated_ba_using_speedangle"].fillna(0.0)
res={}
for pid,t in a.groupby("pitcher"):
    e,o=t[~t.on],t[t.on]
    if len(e)>=80 and len(o)>=50: res[pid]=o["xiso"].mean()-e["xiso"].mean()
s=pd.Series(res).sort_values()
print(f"351人プール（走者なし80AB・走者あり50AB以上）")
print(f"  菅野 dxISO = {s[608372]:+.4f}   順位 = 下から {list(s.index).index(608372)+1} / {len(s)}  百分位 {100*(s<s[608372]).mean():.1f}%")
print(f"\n  最も極端な5人:")
names=df.drop_duplicates("pitcher").set_index("pitcher")["player_name"]
for pid in s.index[:5]:
    print(f"    {names.get(pid,'?'):<28} {s[pid]:+.4f}")

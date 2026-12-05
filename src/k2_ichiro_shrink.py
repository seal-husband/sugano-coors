"""(1) イチローの年度別安打(重複行を除去)  (2) 『水準』統計量と『差分』統計量の縮小係数の比較"""
import sys, json, urllib.request
sys.stdout.reconfigure(encoding="utf-8")
import pandas as pd, numpy as np
from scipy import stats
def get(u): return json.load(urllib.request.urlopen(urllib.request.Request(u, headers={"User-Agent":"Mozilla/5.0"}), timeout=60))

d = get("https://statsapi.mlb.com/api/v1/people/400085/stats?stats=yearByYear&group=hitting&gameType=R")
seen={}
for sp in d["stats"][0]["splits"]:
    if sp.get("sport",{}).get("id")!=1: continue
    y=sp["season"]; st=sp["stat"]
    seen.setdefault(y, {"AB":0,"H":0})
    # 移籍年は球団別に分割されるので球団名で重複排除
    key=sp.get("team",{}).get("id")
    seen[y].setdefault("teams",set())
    if key in seen[y]["teams"]: continue
    seen[y]["teams"].add(key); seen[y]["AB"]+=int(st["atBats"]); seen[y]["H"]+=int(st["hits"])
t=pd.DataFrame([{"年":int(y),"AB":v["AB"],"H":v["H"]} for y,v in seen.items()]).sort_values("年")
t["打率"]=t.H/t.AB
print("=== イチロー MLB 年度別(重複除去) ===")
print(t.to_string(index=False))
t=t[t.AB<=750]  # 2012年は移籍でAPIが重複行を返すため除外
q=t[t.AB>=400].copy()
print(f"\n400打数以上 {len(q)}季: 通算打率 {q.H.sum()/q.AB.sum():.4f}  年度間SD {q['打率'].std(ddof=1):.4f}")
# 二項サンプリング誤差だけで説明できる年度間SD
p_bar=q.H.sum()/q.AB.sum(); err_sd=np.sqrt(np.mean(p_bar*(1-p_bar)/q.AB))
print(f"  二項誤差だけで生じる年度間SD = {err_sd:.4f}")
print(f"  → 観測SD {q['打率'].std(ddof=1):.4f} は誤差SDの {q['打率'].std(ddof=1)/err_sd:.2f}倍")
print(f"  (菅野のdxISOは 1.01倍だった)")
peak=q.loc[q.H.idxmax()]
others=q[q.年!=peak.年]
print(f"\n2004年: {int(peak.H)}安打 打率{peak['打率']:.4f} / 他{len(others)}季の平均 {others.H.sum()/others.AB.sum():.4f}  差 {peak['打率']-others.H.sum()/others.AB.sum():+.4f}")

print("\n" + "="*78)
print("(2) 2026年データで『水準』と『差分』の縮小係数を同じ手続きで比較")
print("="*78)
df=pd.read_parquet("../data/statcast_2026.parquet")
df=df[df["game_type"]=="R"]
AB={"single","double","triple","home_run","strikeout","strikeout_double_play","field_out","force_out",
    "grounded_into_double_play","double_play","triple_play","fielders_choice","fielders_choice_out","field_error","other_out"}
p=df[df["events"].notna()&(df["events"]!="")].copy()
p["is_ab"]=p["events"].isin(AB); p["hit"]=p["events"].isin(["single","double","triple","home_run"]).astype(float)
b=p[p.is_ab]
g=b.groupby("batter")["hit"].agg(["size","mean"]); g=g[g["size"]>=300]
obs=g["mean"].var(ddof=1); err=np.mean(g["mean"]*(1-g["mean"])/g["size"])
print(f"打者の打率 (300打数以上 {len(g)}人):")
print(f"  観測分散 {obs:.6f} (SD {np.sqrt(obs):.4f}) / 誤差分散 {err:.6f} (SD {np.sqrt(err):.4f})")
print(f"  真の分散 {obs-err:+.6f} → 真のSD {np.sqrt(max(obs-err,0)):.4f}")
n_typ=500
k_ba=(obs-err)/((obs-err)+p_bar*(1-p_bar)/n_typ)
print(f"  500打数の打者1人の縮小係数 k = {k_ba:.3f}  → 観測打率の {100*k_ba:.0f}% を能力に帰属できる")
print(f"\n比較: 菅野の走者あり−なし xISO差 (326/174 AB) の k = 0.028 → 2.8%")

"""イチローの安打率の年度間安定性と、『水準』統計量の縮小係数を測る。
菅野のdxISO(k=0.028)と同じ手続きで比較する。"""
import sys, json, urllib.request
sys.stdout.reconfigure(encoding="utf-8")
import pandas as pd, numpy as np
def get(u): return json.load(urllib.request.urlopen(urllib.request.Request(u, headers={"User-Agent":"Mozilla/5.0"}), timeout=60))

PID = 400085  # Ichiro Suzuki
d = get(f"https://statsapi.mlb.com/api/v1/people/{PID}/stats?stats=yearByYear&group=hitting&gameType=R")
rows=[]
for sp in d["stats"][0]["splits"]:
    st=sp["stat"]
    if sp.get("sport",{}).get("id")!=1: continue
    rows.append(dict(年=sp["season"], AB=int(st["atBats"]), H=int(st["hits"]),
                     打率=float(st["avg"]) if st["avg"]!=".---" else np.nan))
t=pd.DataFrame(rows).groupby("年", as_index=False).sum(numeric_only=True)
t["打率"]=t["H"]/t["AB"]
print("=== イチロー MLB 年度別 ===")
print(t.to_string(index=False))
q=t[t.AB>=400]
print(f"\n400打数以上の{len(q)}季: 打率 平均 {q['H'].sum()/q['AB'].sum():.4f}  年度間SD {q['打率'].std(ddof=1):.4f}  範囲 [{q['打率'].min():.3f}, {q['打率'].max():.3f}]")
peak=t.loc[t.H.idxmax()]
print(f"最多安打の年: {int(peak['年'])}年 {int(peak['H'])}安打 (打率 {peak['打率']:.4f})")
print(f"  その年の打率は、本人の他年平均 {q[q.年!=peak['年']]['H'].sum()/q[q.年!=peak['年']]['AB'].sum():.4f} を {peak['打率']-q[q.年!=peak['年']]['H'].sum()/q[q.年!=peak['年']]['AB'].sum():+.4f} 上回る")
print(f"200安打以上のシーズン: {(t.H>=200).sum()}回")

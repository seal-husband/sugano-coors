"""指摘2: 走者有無の比較を SLG / xSLG / ISO / xISO で行う。
「長打を減らしているか」に直結する指標で、かつ本塁打単体より標本が大きい。"""
import sys
sys.stdout.reconfigure(encoding="utf-8")
import pandas as pd, numpy as np
pd.set_option("display.width", 240)
rng = np.random.default_rng(7)
SUG = 608372

df = pd.read_parquet("../data/statcast_2026.parquet")
df = df[df["game_type"]=="R"].copy()
pa = df[df["events"].notna() & (df["events"]!="")].copy()
pa["n_on"] = pa[["on_1b","on_2b","on_3b"]].notna().sum(axis=1)
pa["ron"]  = np.where(pa["n_on"]>0, "走者あり", "走者なし")
pa["coors"] = pa["home_team"].eq("COL")

AB_EVENTS = {"single","double","triple","home_run","strikeout","strikeout_double_play",
             "field_out","force_out","grounded_into_double_play","double_play","triple_play",
             "fielders_choice","fielders_choice_out","field_error","other_out"}
TB = {"single":1,"double":2,"triple":3,"home_run":4}
pa["is_ab"] = pa["events"].isin(AB_EVENTS)
pa["tb"]    = pa["events"].map(TB).fillna(0)
pa["hit"]   = pa["events"].isin(TB)
pa["xbh"]   = pa["events"].isin(["double","triple","home_run"])
pa["is_k"]  = pa["events"].isin(["strikeout","strikeout_double_play"])
pa["bip"]   = pa["estimated_slg_using_speedangle"].notna()

# 打席(AB)のうち、打球追跡が無く三振でもないもの = 推定不能。両側から除く。
ab = pa[pa["is_ab"]].copy()
ab["usable"] = ab["bip"] | ab["is_k"]
print(f"AB総数 {len(ab):,} / 推定可能 {ab['usable'].sum():,} ({100*ab['usable'].mean():.1f}%) "
      f"→ 除外 {len(ab)-ab['usable'].sum():,} (バント・追跡欠損など)")
ab = ab[ab["usable"]].copy()
ab["xtb"] = ab["estimated_slg_using_speedangle"].fillna(0.0)   # 三振は0
ab["xhit"] = ab["estimated_ba_using_speedangle"].fillna(0.0)

def line(t):
    n = len(t)
    if n == 0: return None
    return dict(AB=n, SLG=t["tb"].sum()/n, xSLG=t["xtb"].sum()/n,
                BA=t["hit"].sum()/n, xBA=t["xhit"].sum()/n,
                ISO=(t["tb"].sum()-t["hit"].sum())/n, xISO=(t["xtb"].sum()-t["xhit"].sum())/n,
                XBH_pct=100*t["xbh"].mean(), K_pct=100*t["is_k"].mean())

def boot_diff(a, b, col_num, n=20000):
    """走者あり - 走者なし の差をブートストラップ"""
    A, B = a[col_num].values, b[col_num].values
    d = np.array([rng.choice(A,len(A),True).mean()-rng.choice(B,len(B),True).mean() for _ in range(n)])
    return A.mean()-B.mean(), np.percentile(d,2.5), np.percentile(d,97.5), 2*min((d>0).mean(),(d<0).mean())

print("\n" + "="*100)
print("【菅野智之 2026】走者状況別（SLGの分母はAB）")
print("="*100)
s = ab[ab.pitcher==SUG]
tbl = pd.DataFrame({k: line(g) for k, g in s.groupby("ron")}).T
tbl["ISO_x差"] = (tbl["ISO"]-tbl["xISO"])
print(tbl.round(4).to_string())
for col, nm in [("tb","SLG"),("xtb","xSLG")]:
    d, lo, hi, p = boot_diff(s[s.ron=="走者あり"], s[s.ron=="走者なし"], col)
    print(f"  {nm}: 走者あり − 走者なし = {d:+.4f}  95%CI[{lo:+.4f},{hi:+.4f}]  p≈{p:.4f}")
s2 = s.copy(); s2["iso"]=s2["tb"]-s2["hit"]; s2["xiso"]=s2["xtb"]-s2["xhit"]
for col, nm in [("iso","ISO"),("xiso","xISO")]:
    d, lo, hi, p = boot_diff(s2[s2.ron=="走者あり"], s2[s2.ron=="走者なし"], col)
    print(f"  {nm}: 走者あり − 走者なし = {d:+.4f}  95%CI[{lo:+.4f},{hi:+.4f}]  p≈{p:.4f}")

print("\n" + "="*100)
print("【リーグ全体】走者状況別（比較の基準線）")
print("="*100)
lt = pd.DataFrame({k: line(g) for k, g in ab.groupby("ron")}).T
print(lt.round(4).to_string())
print(f"  リーグの SLG差(あり−なし) = {lt.loc['走者あり','SLG']-lt.loc['走者なし','SLG']:+.4f}   "
      f"xSLG差 = {lt.loc['走者あり','xSLG']-lt.loc['走者なし','xSLG']:+.4f}")

print("\n" + "="*100)
print("【リーグ内での位置】300打席以上の投手")
print("="*100)
cnt = pa.groupby("pitcher").size(); pool = cnt[cnt>=300].index
res = []
for pid, g in ab[ab.pitcher.isin(pool)].groupby("pitcher"):
    e, o = g[g.ron=="走者なし"], g[g.ron=="走者あり"]
    if len(e)<80 or len(o)<50: continue
    res.append(dict(pitcher=pid, AB=len(g),
        dSLG=o["tb"].mean()-e["tb"].mean(), dxSLG=o["xtb"].mean()-e["xtb"].mean(),
        dISO=(o["tb"]-o["hit"]).mean()-(e["tb"]-e["hit"]).mean(),
        dxISO=(o["xtb"]-o["xhit"]).mean()-(e["xtb"]-e["xhit"]).mean(),
        SLG=g["tb"].mean(), xSLG=g["xtb"].mean()))
R = pd.DataFrame(res).set_index("pitcher")
print(f"対象投手: {len(R)}人")
sg = R.loc[SUG]
for c in ["dSLG","dxSLG","dISO","dxISO"]:
    pct = (R[c] < sg[c]).mean()*100
    print(f"  {c:>6} (走者あり−なし): 菅野 {sg[c]:+.4f}  中央値 {R[c].median():+.4f}  SD {R[c].std():.4f}  百分位 {pct:5.1f}%  z={(sg[c]-R[c].mean())/R[c].std():+.2f}")
R.to_csv("../output/slg_splits.csv")

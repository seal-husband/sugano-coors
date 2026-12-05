"""「走者ありで長打を減らす」は投手の安定した性質か、それとも毎回引き直されるノイズか。
2026年を前半/後半に分割し、172投手のdxISOの分割半信頼性を測る。"""
import sys
sys.stdout.reconfigure(encoding="utf-8")
import pandas as pd, numpy as np
from scipy import stats
pd.set_option("display.width", 240)
SUG=608372
AB_EVENTS = {"single","double","triple","home_run","strikeout","strikeout_double_play",
             "field_out","force_out","grounded_into_double_play","double_play","triple_play",
             "fielders_choice","fielders_choice_out","field_error","other_out"}
TB={"single":1,"double":2,"triple":3,"home_run":4}

df = pd.read_parquet("../data/statcast_2026.parquet")
df = df[df["game_type"]=="R"].copy()
p = df[df["events"].notna()&(df["events"]!="")].copy()
p["n_on"]=p[["on_1b","on_2b","on_3b"]].notna().sum(axis=1)
p["on"]=p["n_on"]>0
p["is_ab"]=p["events"].isin(AB_EVENTS)
p["tb"]=p["events"].map(TB).fillna(0.0); p["hit"]=p["events"].isin(TB).astype(float)
p["is_k"]=p["events"].isin(["strikeout","strikeout_double_play"])
a=p[p["is_ab"]&(p["estimated_slg_using_speedangle"].notna()|p["is_k"])].copy()
a["xiso"]=a["estimated_slg_using_speedangle"].fillna(0.0)-a["estimated_ba_using_speedangle"].fillna(0.0)
a["date"]=pd.to_datetime(a["game_date"])
mid=a["date"].quantile(0.5)
a["half"]=np.where(a["date"]<=mid,"前半","後半")

def dxiso(t, minA=40, minB=25):
    o,e = t[t.on], t[~t.on]
    if len(o)<minB or len(e)<minA: return np.nan
    return o["xiso"].mean()-e["xiso"].mean()

full = a.groupby("pitcher").apply(dxiso, include_groups=False).dropna()
h1 = a[a.half=="前半"].groupby("pitcher").apply(lambda t: dxiso(t,25,15), include_groups=False).dropna()
h2 = a[a.half=="後半"].groupby("pitcher").apply(lambda t: dxiso(t,25,15), include_groups=False).dropna()
both = h1.index.intersection(h2.index)
r = stats.pearsonr(h1[both], h2[both])
sb = 2*r[0]/(1+r[0]) if r[0]>-1 else np.nan
print(f"分割半信頼性(前半 vs 後半, n={len(both)}投手): r={r[0]:+.3f} (p={r[1]:.3f})")
print(f"  Spearman-Brown補正後の全季信頼性 ≈ {sb:+.3f}")
print(f"  → 0に近ければ dxISO は年内でも安定しない=ほぼノイズ")

# 参考: 安定していることが分かっている指標で同じ測定をして較正する
p["is_bb"]=p["events"].isin(["walk","intent_walk"])
bb = p.groupby([p["pitcher"], np.where(pd.to_datetime(p["game_date"])<=mid,"前半","後半")])["is_bb"].agg(["size","mean"])
bb = bb[bb["size"]>=60]["mean"].unstack()
bb = bb.dropna()
rb = stats.pearsonr(bb["前半"], bb["後半"])
print(f"\n  較正用: BB%の分割半信頼性 (n={len(bb)}) r={rb[0]:+.3f}  ← 安定した技能の目安")
k = p[p["is_ab"]].groupby([p.loc[p["is_ab"],"pitcher"], np.where(pd.to_datetime(p.loc[p["is_ab"],"game_date"])<=mid,"前半","後半")])["is_k"].agg(["size","mean"])
k = k[k["size"]>=60]["mean"].unstack().dropna()
rk = stats.pearsonr(k["前半"], k["後半"])
print(f"  較正用: K%の分割半信頼性 (n={len(k)}) r={rk[0]:+.3f}")

print(f"\n菅野の前半/後半 dxISO: 前半={h1.get(SUG,np.nan):+.4f} / 後半={h2.get(SUG,np.nan):+.4f}  (通季 {full[SUG]:+.4f})")

# 相手打者の質・ロケーションで説明できるか
print("\n=== 走者状況で相手打者の質や制球が変わっているか(菅野) ===")
bq = p.groupby("batter").apply(lambda t: pd.Series({"n":len(t),
      "xwoba":t["estimated_woba_using_speedangle"].mean()}), include_groups=False)
bq = bq[bq.n>=150]["xwoba"]
s = p[p.pitcher==SUG].copy(); s["bq"]=s["batter"].map(bq)
print(f"  対戦打者の平均被xwOBA: 走者なし {s[~s.on]['bq'].mean():.4f} (n={s[~s.on]['bq'].notna().sum()}) / "
      f"走者あり {s[s.on]['bq'].mean():.4f} (n={s[s.on]['bq'].notna().sum()})")
pit = df[(df.pitcher==SUG)&df.plate_x.notna()].copy()
pit["n_on"]=pit[["on_1b","on_2b","on_3b"]].notna().sum(axis=1); pit["on"]=pit["n_on"]>0
pit["inzone"]=pit["zone"].between(1,9)
pit["dist"]=np.hypot(pit["plate_x"], pit["plate_z"]-(pit["sz_top"]+pit["sz_bot"])/2)
for lab,t in [("走者なし",pit[~pit.on]),("走者あり",pit[pit.on])]:
    print(f"  {lab}: Zone% {100*t['inzone'].mean():.1f}  中心からの距離 {t['dist'].mean():.3f}ft  "
          f"初球ストライク率 {100*t[t.pitch_number==1]['inzone'].mean():.1f}")
ct = df[df.pitcher==SUG].copy(); ct["n_on"]=ct[["on_1b","on_2b","on_3b"]].notna().sum(axis=1); ct["on"]=ct["n_on"]>0
ab_end = a[a.pitcher==SUG]
print(f"  打席を終えたカウントの平均ストライク数: 走者なし {ab_end[~ab_end.on]['strikes'].mean():.3f} / 走者あり {ab_end[ab_end.on]['strikes'].mean():.3f}")
print(f"  打席を終えたカウントの平均ボール数:   走者なし {ab_end[~ab_end.on]['balls'].mean():.3f} / 走者あり {ab_end[ab_end.on]['balls'].mean():.3f}")

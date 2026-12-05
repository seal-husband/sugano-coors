"""B2: (i) 閾値を下げて FS/FC/CU/ST もリーグ対応比較に入れる
     (ii) 変化量ではなく「結果」で球種別のクアーズ耐性を測る(空振り率・被xwOBA・ゴロ率)"""
import sys
sys.stdout.reconfigure(encoding="utf-8")
import pandas as pd, numpy as np
from scipy import stats
pd.set_option("display.width", 240)

df = pd.read_parquet("../data/statcast_2026.parquet")
df = df[(df["game_type"]=="R") & df["pitch_type"].notna()].copy()
df["coors"] = df["home_team"].eq("COL")
df["pfx_z_in"] = df["pfx_z"]*12

# ---------- (i) 変化量: 閾値15球 ----------
d = df[df["pfx_z"].notna()]
g = d.groupby(["pitcher","pitch_type","coors"]).agg(n=("pfx_z_in","size"), z=("pfx_z_in","mean")).reset_index()
w = g.pivot_table(index=["pitcher","pitch_type"], columns="coors", values=["n","z"])
w.columns=[f"{a}_{'C' if b else 'O'}" for a,b in w.columns]
w = w.dropna(); w = w[(w["n_C"]>=15)&(w["n_O"]>=15)]
w["dz"]=w["z_C"]-w["z_O"]
print(f"[変化量] 対応組 {len(w)} / 投手 {w.index.get_level_values(0).nunique()}人 (各側15球以上)")
rows=[]
for pt,s in w.groupby(level="pitch_type"):
    if len(s)<8: continue
    t=stats.ttest_1samp(s["dz"],0)
    rows.append(dict(球種=pt, 組数=len(s), pfxz_他=s["z_O"].mean(), Δpfxz=s["dz"].mean(),
                     相対pct=100*s["dz"].mean()/s["z_O"].mean() if abs(s["z_O"].mean())>0.5 else np.nan, p=t.pvalue))
r=pd.DataFrame(rows).sort_values("pfxz_他",ascending=False)
print(r.round(3).to_string(index=False))
sub=w.reset_index(); sl=stats.linregress(sub["z_O"],sub["dz"])
print(f"回帰: Δ = {sl.intercept:+.3f} {sl.slope:+.4f}*pfxz_他  (r={sl.rvalue:.3f}, n={len(sub)})")
print("\n菅野の各球種と回帰期待値の比較 (残差>0 = 予想より変化を失っていない):")
sg=sub[sub["pitcher"]==608372]
for _,rr in sg.iterrows():
    exp=sl.intercept+sl.slope*rr["z_O"]
    pool=sub[sub["pitch_type"]==rr["pitch_type"]]
    res_pool = pool["dz"]-(sl.intercept+sl.slope*pool["z_O"])
    pct=(res_pool < (rr["dz"]-exp)).mean()*100
    print(f"  {rr['pitch_type']:>2}: 実測Δ={rr['dz']:+.2f}  期待Δ={exp:+.2f}  残差={rr['dz']-exp:+.2f}  (同球種{len(pool)}組中 百分位{pct:.0f}%)")

# ---------- (ii) 結果ベース ----------
sw = {"swinging_strike","swinging_strike_blocked","foul_tip","missed_bunt"}
sws = {"swinging_strike","swinging_strike_blocked","foul_tip","foul","hit_into_play","foul_bunt","missed_bunt","bunt_foul_tip"}
df["swing"]=df["description"].isin(sws); df["whiff"]=df["description"].isin(sw)
df["is_gb"]=df["bb_type"].eq("ground_ball")
def blk(t):
    return pd.Series({
        "球数":len(t),
        "Whiff%":100*t.loc[t.swing,"whiff"].mean() if t.swing.sum() else np.nan,
        "被xwOBAcon":t["estimated_woba_using_speedangle"].mean(),
        "EV":t["launch_speed"].mean(),
        "GB%":100*t.loc[t.bb_type.notna(),"is_gb"].mean() if t.bb_type.notna().sum() else np.nan,
        "RV/100":100*t["delta_run_exp"].mean(),
    })
MAIN=["FF","SI","FC","SL","ST","CH","FS","CU","KC"]
print("\n[結果] リーグ全体: 球種別 Coors vs 他球場 (投手全員)")
out=[]
for pt in MAIN:
    t=df[df.pitch_type==pt]
    if len(t)<3000: continue
    a=blk(t[t.coors]); b=blk(t[~t.coors])
    out.append(pd.Series({"球種":pt,"n_COL":int(a["球数"]),
        "Whiff差":a["Whiff%"]-b["Whiff%"], "xwOBA差":a["被xwOBAcon"]-b["被xwOBAcon"],
        "EV差":a["EV"]-b["EV"], "GB%差":a["GB%"]-b["GB%"], "RV/100差":a["RV/100"]-b["RV/100"]}))
o=pd.DataFrame(out)
print(o.round(4).to_string(index=False))
print("(RV/100差は正=投手不利。クアーズで最も割を食う球種はどれか)")

print("\n[結果] 菅野: 球種別 Coors vs 他球場")
s=df[df.pitcher==608372]; out=[]
for pt in MAIN:
    t=s[s.pitch_type==pt]
    if len(t)<120: continue
    a=blk(t[t.coors]); b=blk(t[~t.coors])
    out.append(pd.Series({"球種":pt,"n_COL":int(a["球数"]),"n_他":int(b["球数"]),
        "Whiff_COL":a["Whiff%"],"Whiff_他":b["Whiff%"],
        "xwOBA_COL":a["被xwOBAcon"],"xwOBA_他":b["被xwOBAcon"],
        "GB%_COL":a["GB%"],"GB%_他":b["GB%"],"RV/100差":a["RV/100"]-b["RV/100"]}))
print(pd.DataFrame(out).round(3).to_string(index=False))

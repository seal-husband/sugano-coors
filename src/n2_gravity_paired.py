"""落差の分解を、pfx_zと同じ『同一投手×同一球種』の対応比較でやり直す。
成分はすべて軌道パラメータから厳密に計算する:
  飛行時間 t、重力落差 = ½gt²、空気の鉛直力 = ½(az+g)t²、初速由来 = -vz0·t
  モデル落差 = -(vz0·t + ½az·t²)  ← これが release_pos_z - plate_z に対応する"""
import sys
sys.stdout.reconfigure(encoding="utf-8")
import pandas as pd, numpy as np
from scipy import stats
pd.set_option("display.width", 250)
G=32.174; Y_PLATE=17/12.0; Y0=50.0

df=pd.read_parquet("../data/statcast_2026.parquet")
df=df[df["game_type"]=="R"].dropna(subset=["vy0","ay","vz0","az","pfx_z","release_pos_z","plate_z","pitch_type"]).copy()
df["coors"]=df["home_team"].eq("COL")
d=df["vy0"]**2-2*df["ay"]*(Y0-Y_PLATE); df=df[d>0]
df["t"]=(-df["vy0"]-np.sqrt(df["vy0"]**2-2*df["ay"]*(Y0-Y_PLATE)))/df["ay"]
df=df[df["t"].between(0.30,0.60)]
df["重力落差"]=(0.5*G*df["t"]**2)*12
df["空気鉛直"]=(0.5*(df["az"]+G)*df["t"]**2)*12
df["初速由来"]=-(df["vz0"]*df["t"])*12
df["モデル落差"]=-(df["vz0"]*df["t"]+0.5*df["az"]*df["t"]**2)*12
df["実測落差"]=(df["release_pos_z"]-df["plate_z"])*12
df["pfx_z_in"]=df["pfx_z"]*12
df["t_ms"]=df["t"]*1000
print(f"検算: モデル落差 vs 実測落差 の平均絶対差 = {(df['モデル落差']-df['実測落差']).abs().mean():.2f} inch "
      f"(相関 {np.corrcoef(df['モデル落差'],df['実測落差'])[0,1]:.4f})")
print("  ※ リリース点(y=50)と実際の腕の位置の差などで系統的なオフセットが乗るが、球場間の『差』には影響しない\n")

COLS=["t_ms","重力落差","空気鉛直","初速由来","モデル落差","pfx_z_in","release_speed"]
g=df.groupby(["pitcher","pitch_type","coors"])[COLS].agg(["mean","size"])
n=df.groupby(["pitcher","pitch_type","coors"]).size().rename("n")
m=df.groupby(["pitcher","pitch_type","coors"])[COLS].mean().reset_index()
m=m.merge(n.reset_index(), on=["pitcher","pitch_type","coors"])
w=m.pivot_table(index=["pitcher","pitch_type"], columns="coors", values=COLS+["n"])
w.columns=[f"{a}|{'C' if b else 'O'}" for a,b in w.columns]
w=w.dropna(); w=w[(w["n|C"]>=15)&(w["n|O"]>=15)]
print(f"対応の取れた 投手×球種: {len(w)}組 / 投手 {w.index.get_level_values(0).nunique()}人\n")

rows=[]
for pt,s in w.groupby(level="pitch_type"):
    if len(s)<8: continue
    r={"球種":pt,"組数":len(s)}
    for c,nm in [("t_ms","飛行時間ms"),("重力落差","重力落差"),("空気鉛直","空気の鉛直力"),
                 ("初速由来","初速由来"),("モデル落差","総落差"),("pfx_z_in","pfx_z")]:
        diff=s[f"{c}|C"]-s[f"{c}|O"]
        r[nm+"@他"]=s[f"{c}|O"].mean(); r["Δ"+nm]=diff.mean()
        r["p_"+nm]=stats.ttest_1samp(diff,0).pvalue
    rows.append(r)
R=pd.DataFrame(rows)
order=["FF","SI","FC","CH","FS","ST","SL","CU"]
R["_o"]=R["球種"].map({k:i for i,k in enumerate(order)}); R=R.sort_values("_o").drop(columns="_o")
print("="*130)
print("【リーグ全体・同一投手内】クアーズ − 他球場 (inch)")
print("="*130)
print(R[["球種","組数","Δ飛行時間ms","重力落差@他","Δ重力落差","空気の鉛直力@他","Δ空気の鉛直力","Δ初速由来","総落差@他","Δ総落差","Δpfx_z"]].round(3).to_string(index=False))
print("\np値(Δ重力落差 / Δ空気の鉛直力 / Δ総落差):")
print(R[["球種","p_重力落差","p_空気の鉛直力","p_総落差"]].round(4).to_string(index=False))

sg=w.reset_index(); sg=sg[sg.pitcher==608372]
print("\n" + "="*130)
print("【菅野】球種別")
print("="*130)
o=pd.DataFrame({"球種":sg["pitch_type"],"n_C":sg["n|C"],"n_O":sg["n|O"],
   "Δ飛行時間ms":sg["t_ms|C"]-sg["t_ms|O"],
   "重力落差@他":sg["重力落差|O"],"Δ重力落差":sg["重力落差|C"]-sg["重力落差|O"],
   "空気@他":sg["空気鉛直|O"],"Δ空気":sg["空気鉛直|C"]-sg["空気鉛直|O"],
   "Δ初速由来":sg["初速由来|C"]-sg["初速由来|O"],
   "総落差@他":sg["モデル落差|O"],"Δ総落差":sg["モデル落差|C"]-sg["モデル落差|O"],
   "Δpfx_z":sg["pfx_z_in|C"]-sg["pfx_z_in|O"]})
o["_o"]=o["球種"].map({k:i for i,k in enumerate(order)})
print(o.sort_values("_o").drop(columns="_o").round(3).to_string(index=False))
w.to_csv("../output/drop_decomposition_paired.csv")

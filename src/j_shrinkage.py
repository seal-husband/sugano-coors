"""観測された -0.118 のうち、どれだけを『真の能力』に帰属できるか。
真の分散 = 観測分散 - 誤差分散 で分解し、菅野個人の縮小推定値を出す。"""
import sys
sys.stdout.reconfigure(encoding="utf-8")
import pandas as pd, numpy as np
SUG=608372
AB={"single","double","triple","home_run","strikeout","strikeout_double_play","field_out","force_out",
    "grounded_into_double_play","double_play","triple_play","fielders_choice","fielders_choice_out","field_error","other_out"}
df=pd.read_parquet("../data/statcast_2026.parquet")
df=df[df["game_type"]=="R"]
p=df[df["events"].notna()&(df["events"]!="")].copy()
p["on"]=p[["on_1b","on_2b","on_3b"]].notna().sum(axis=1)>0
p["is_ab"]=p["events"].isin(AB); p["is_k"]=p["events"].isin(["strikeout","strikeout_double_play"])
a=p[p["is_ab"]&(p["estimated_slg_using_speedangle"].notna()|p["is_k"])].copy()
a["xiso"]=a["estimated_slg_using_speedangle"].fillna(0.0)-a["estimated_ba_using_speedangle"].fillna(0.0)

rows=[]
for pid,t in a.groupby("pitcher"):
    e,o=t[~t.on],t[t.on]
    if len(e)<80 or len(o)<50: continue
    d=o["xiso"].mean()-e["xiso"].mean()
    ev=o["xiso"].var(ddof=1)/len(o)+e["xiso"].var(ddof=1)/len(e)   # この投手の誤差分散
    rows.append((pid,d,ev,len(e),len(o)))
R=pd.DataFrame(rows,columns=["pid","d","err_var","n_e","n_o"]).set_index("pid")

obs_var=R["d"].var(ddof=1); err_var=R["err_var"].mean()
true_var=obs_var-err_var
print(f"投手 {len(R)}人")
print(f"  観測されたdxISOの分散 = {obs_var:.6f}  (SD {np.sqrt(obs_var):.4f})")
print(f"  サンプリング誤差の平均分散 = {err_var:.6f}  (SD {np.sqrt(err_var):.4f})")
print(f"  → 真の分散 = {true_var:+.6f}  →  真のSD = {np.sqrt(max(true_var,0)):.4f}")
print(f"  誤差が観測ばらつきに占める割合 = {100*err_var/obs_var:.1f}%")

s=R.loc[SUG]
tv=max(true_var,0.0)
k=tv/(tv+s["err_var"])
print(f"\n菅野: 観測 dxISO = {s['d']:+.4f}  (走者なし{int(s['n_e'])}AB / 走者あり{int(s['n_o'])}AB)")
print(f"  この標本サイズでの誤差SD = {np.sqrt(s['err_var']):.4f}")
print(f"  縮小係数 k = 真分散/(真分散+誤差分散) = {k:.4f}")
print(f"  **真の能力の推定値 = k × 観測値 = {k*s['d']:+.5f}**")
print(f"  → 観測された {s['d']:+.4f} のうち、能力に帰属できるのは {100*k:.1f}%、偶然が {100*(1-k):.1f}%")

# 感度分析: 真のSDを仮に .02 (今回の検定の検出限界) と置いたら
for tsd in [0.0067, 0.01, 0.02, 0.03]:
    kk=tsd**2/(tsd**2+s["err_var"])
    print(f"    仮に真のSDが {tsd:.4f} なら → 縮小後 {kk*s['d']:+.4f} (能力分 {100*kk:.0f}%)")

# 3窓すべて負であることの確率
print(f"\n参考: 真の効果ゼロなら、独立な3つの窓すべてで負になる確率 = 1/8 = 12.5%")
print(f"      (前半 -0.1471 / 後半 -0.0851 / 2025年 -0.0725)")

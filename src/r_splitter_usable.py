"""菅野のスプリットはクアーズでも同じように使えるか。
形(縦・横)、制球、使用法、結果 を揃えて確認する。横変化は今まで検証していない。"""
import sys
sys.stdout.reconfigure(encoding="utf-8")
import pandas as pd, numpy as np
from scipy import stats
pd.set_option("display.width", 240)

def load(p, yr):
    d=pd.read_parquet(p); d=d[d["game_type"]=="R"].copy(); d["year"]=yr
    d["coors"]=d["home_team"].eq("COL"); return d
a=pd.concat([load("../data/statcast_2025.parquet",2025),
             load("../data/statcast_2026.parquet",2026)], ignore_index=True)
a=a[a["pitch_type"].notna()].copy()
# 腕側を正に統一(符号の向きを実測で確認)
ff=a[(a.pitch_type=="FF")]
print(f"符号確認: 右投手のFF pfx_x 平均 {ff[ff.p_throws=='R']['pfx_x'].mean()*12:+.2f}in / "
      f"左投手 {ff[ff.p_throws=='L']['pfx_x'].mean()*12:+.2f}in")
a["arm_x"]=a["pfx_x"]*12*np.where(a["p_throws"]=="R",1,-1)   # 正=腕側
a["pfx_z_in"]=a["pfx_z"]*12

print("\n"+"="*104)
print("【1. 形】リーグ全体・投手×球種×年の対応比較: 腕側への横変化 (inch)")
print("="*104)
d=a.dropna(subset=["pfx_x","pfx_z"])
m=d.groupby(["pitcher","pitch_type","year","coors"]).agg(n=("arm_x","size"), x=("arm_x","mean"), z=("pfx_z_in","mean")).reset_index()
w=m.pivot_table(index=["pitcher","pitch_type","year"], columns="coors", values=["n","x","z"])
w.columns=[f"{p}|{'C' if q else 'O'}" for p,q in w.columns]; w=w.dropna()
w=w[(w["n|C"]>=15)&(w["n|O"]>=15)]
rows=[]
for pt,g in w.groupby(level="pitch_type"):
    if len(g)<8: continue
    dx=g["x|C"]-g["x|O"]
    ci=stats.t.interval(0.95,len(dx)-1,dx.mean(),stats.sem(dx))
    rows.append(dict(球種=pt,組数=len(g),横変化_他=g["x|O"].mean(),Δ横変化=dx.mean(),
                     CI下=ci[0],CI上=ci[1],p=stats.ttest_1samp(dx,0).pvalue,
                     相対pct=100*dx.mean()/g["x|O"].mean() if abs(g["x|O"].mean())>0.5 else np.nan))
print(pd.DataFrame(rows).sort_values("横変化_他",ascending=False).round(3).to_string(index=False))
sg=w.reset_index(); sg=sg[sg.pitcher==608372]
print("\n菅野(2026):")
print(sg.assign(Δ横変化=sg["x|C"]-sg["x|O"], Δ縦変化=sg["z|C"]-sg["z|O"])[["pitch_type","n|C","n|O","x|O","Δ横変化","z|O","Δ縦変化"]].round(2).to_string(index=False))

s=a[(a.pitcher==608372)&(a.year==2026)]
fs=s[s.pitch_type=="FS"]
print("\n"+"="*104); print("【2. 制球】菅野のスプリットの投球位置"); print("="*104)
f=fs.dropna(subset=["plate_x","plate_z","sz_bot","sz_top"]).copy()
f["z_rel"]=(f["plate_z"]-f["sz_bot"])/(f["sz_top"]-f["sz_bot"])
f["inzone"]=f["zone"].between(1,9); f["below"]=f["plate_z"]<f["sz_bot"]
for lab,t in [("クアーズ",f[f.coors]),("他球場",f[~f.coors])]:
    print(f"  {lab}: n={len(t)}  plate_z={t['plate_z'].mean():.3f}ft  z_rel={t['z_rel'].mean():+.3f}  "
          f"Zone%={100*t['inzone'].mean():.1f}  ゾーン下%={100*t['below'].mean():.1f}  "
          f"左右のばらつき(SD)={t['plate_x'].std():.3f}  上下のばらつき(SD)={t['plate_z'].std():.3f}")
for c,nm in [("z_rel","高さ"),("plate_x","左右"),("plate_z","高さ(ft)")]:
    p=stats.ttest_ind(f.loc[f.coors,c].dropna(), f.loc[~f.coors,c].dropna(), equal_var=False).pvalue
    print(f"    {nm}の差の検定 p={p:.3f}")

print("\n"+"="*104); print("【3. 使用法】"); print("="*104)
print(f"  使用率: クアーズ {100*(s[s.coors].pitch_type=='FS').mean():.1f}%  他球場 {100*(s[~s.coors].pitch_type=='FS').mean():.1f}%")
s2=s.copy(); s2["cnt"]=s2["balls"].astype(str)+"-"+s2["strikes"].astype(str)
t=pd.crosstab(s2[s2.pitch_type=="FS"]["cnt"], s2[s2.pitch_type=="FS"]["coors"], normalize="columns").mul(100)
n=pd.crosstab(s2["cnt"], s2["coors"])
u=(pd.crosstab(s2[s2.pitch_type=="FS"]["cnt"], s2[s2.pitch_type=="FS"]["coors"])/n*100).round(1)
u.columns=["他球場","クアーズ"]; u["差"]=(u["クアーズ"]-u["他球場"]).round(1)
print("\n  カウント別FS使用率(%):"); print(u[n.sum(axis=1)>=50].to_string())
print(f"\n  2ストライク時のFS使用率: クアーズ {100*(s2[(s2.coors)&(s2.strikes==2)].pitch_type=='FS').mean():.1f}% / "
      f"他球場 {100*(s2[(~s2.coors)&(s2.strikes==2)].pitch_type=='FS').mean():.1f}%")

print("\n"+"="*104); print("【4. 結果】菅野のスプリット"); print("="*104)
SW={"swinging_strike","swinging_strike_blocked","foul_tip","missed_bunt"}
SWS=SW|{"foul","hit_into_play","foul_bunt","bunt_foul_tip"}
for lab,t in [("クアーズ",fs[fs.coors]),("他球場",fs[~fs.coors])]:
    sw=t["description"].isin(SWS); wh=t["description"].isin(SW)
    oz=t[~t["zone"].between(1,9)]
    print(f"  {lab}: n={len(t)}  Swing%={100*sw.mean():.1f}  Whiff%={100*wh.sum()/sw.sum():.1f}  "
          f"ゾーン外スイング%={100*oz['description'].isin(SWS).mean():.1f}  "
          f"被xwOBA={t['estimated_woba_using_speedangle'].mean():.3f}  "
          f"GB%={100*t[t.bb_type.notna()]['bb_type'].eq('ground_ball').mean():.1f}  "
          f"RV/100={100*t['delta_run_exp'].mean():+.2f}")
ct=np.array([[fs[fs.coors]["description"].isin(SW).sum(), fs[fs.coors]["description"].isin(SWS).sum()-fs[fs.coors]["description"].isin(SW).sum()],
             [fs[~fs.coors]["description"].isin(SW).sum(), fs[~fs.coors]["description"].isin(SWS).sum()-fs[~fs.coors]["description"].isin(SW).sum()]])
print(f"  Whiff%の差: Fisher p={stats.fisher_exact(ct)[1]:.3f}")

print("\n"+"="*104); print("【5. 速球との分離】2年分・リーグ"); print("="*104)
piv=w.reset_index()
for yr in [2025,2026]:
    sug=piv[(piv.pitcher==608372)&(piv.year==yr)]
    if len(sug)==0: continue
    for pair in [("FF","FS"),("SI","FS")]:
        A=sug[sug.pitch_type==pair[0]]; B=sug[sug.pitch_type==pair[1]]
        if len(A) and len(B):
            print(f"  {yr} {pair[0]}−{pair[1]}: 他球場 縦{A['z|O'].iloc[0]-B['z|O'].iloc[0]:+.2f}in 横{A['x|O'].iloc[0]-B['x|O'].iloc[0]:+.2f}in / "
                  f"クアーズ 縦{A['z|C'].iloc[0]-B['z|C'].iloc[0]:+.2f}in 横{A['x|C'].iloc[0]-B['x|C'].iloc[0]:+.2f}in")

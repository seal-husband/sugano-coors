"""FanGraphsの打球データ(BIS由来)とStatcastの自前集計を突き合わせる。
GB%はどちらも同じ物理量のはずなので一致度を確認し、
Hard%/Soft%はBIS(人間の目視評価)なのでStatcastの実測EVと直接比較して食い違いの正体を探る。"""
import sys
sys.stdout.reconfigure(encoding="utf-8")
import pandas as pd, numpy as np
pd.set_option("display.width", 220)
SUG=608372

df=pd.read_parquet("../data/statcast_2026.parquet")
df=df[(df.pitcher==SUG)&(df.game_type=="R")].copy()
df["coors"]=df.home_team.eq("COL")   # 菅野の本拠地なので coors=Home と同義

bb=df[df.bb_type.notna()].copy()   # 4分類(fly_ball/ground_ball/line_drive/popup)が付く=打球扱いされた球
print(f"打球総数: Home(COL) {bb.coors.sum()} / Away {(~bb.coors).sum()}")

print("\n=== GB%系: FanGraphs(BIS) vs Statcast(自前集計) ===")
for lab,t in [("Home",bb[bb.coors]),("Away",bb[~bb.coors])]:
    n=len(t)
    gb=(t.bb_type=="ground_ball").mean()*100
    fb=(t.bb_type=="fly_ball").mean()*100
    ld=(t.bb_type=="line_drive").mean()*100
    pu=(t.bb_type=="popup").mean()*100
    gbfb=(t.bb_type=="ground_ball").sum()/max((t.bb_type=="fly_ball").sum(),1)
    print(f"  {lab:<5} n={n:>4}  GB%={gb:5.1f}  FB%={fb:5.1f}  LD%={ld:5.1f}  IFFB(popup)%={pu:5.1f}  GB/FB={gbfb:.2f}")
print("  FanGraphs実測: Home GB%=41.1 FB%=36.9 LD%=22.0 IFFB%=6.9 GB/FB=1.11")
print("               Away GB%=34.1 FB%=45.3 LD%=20.6 IFFB%=7.2 GB/FB=0.75")

print("\n=== 参考: 全投球(打球以外も含む)の中でのゴロ率(前回レポート§4の定義) ===")
for lab,t in [("Home",df[df.coors]),("Away",df[~df.coors])]:
    b=t[t.bb_type.notna()]
    print(f"  {lab}: 全投球中のゴロ割合(打球分の中で) = {100*(b.bb_type=='ground_ball').mean():.1f}%  (打球化した球 {len(b)}/{len(t)})")

print("\n=== Hard%/Soft%(BIS・人間評価) vs Statcastの実測指標 ===")
for lab,t in [("Home",bb[bb.coors]),("Away",bb[~bb.coors])]:
    ev=t.launch_speed.dropna()
    print(f"  {lab}: 平均EV={ev.mean():.2f}mph  中央値EV={ev.median():.1f}  "
          f"HardHit%(EV>=95)={100*(ev>=95).mean():.1f}  Soft相当(EV<80)%={100*(ev<80).mean():.1f}  "
          f"Barrel%={100*((ev>=98)&(t.launch_angle.between(26,30))).mean():.2f}  n(EV有)={len(ev)}")
print("  FanGraphs(BIS)実測: Home Hard%=45.4 Soft%=8.8 / Away Hard%=38.4 Soft%=10.6")

print("\n=== 球種別のEV分布 (Homeでゴロが増えた分、平均EVがどう動くか分解) ===")
for lab,t in [("Home",bb[bb.coors]),("Away",bb[~bb.coors])]:
    for bt in ["ground_ball","fly_ball","line_drive"]:
        s=t[t.bb_type==bt].launch_speed.dropna()
        if len(s)>=5:
            print(f"  {lab:<5} {bt:<12} n={len(s):>3}  平均EV={s.mean():5.1f}  HardHit%={100*(s>=95).mean():4.1f}")

print("\n=== Pull%(全打球) ===")
sp=bb.dropna(subset=["hc_x","hc_y","stand"]).copy()
sp["spray"]=np.degrees(np.arctan2(sp.hc_x-125.42, 198.27-sp.hc_y))
sp["adj"]=np.where(sp.stand=="R", -sp.spray, sp.spray)
sp["dir"]=pd.cut(sp.adj, [-90,-15,15,90], labels=["Oppo","Cent","Pull"])
for lab,t in [("Home",sp[sp.coors]),("Away",sp[~sp.coors])]:
    d=t.dir.value_counts(normalize=True).mul(100)
    print(f"  {lab}: Pull%={d.get('Pull',0):.1f}  Cent%={d.get('Cent',0):.1f}  Oppo%={d.get('Oppo',0):.1f}  n={len(t)}")
print("  FanGraphs実測: Home Pull%=44.1 Cent%=37.0 Oppo%=18.9 / Away Pull%=39.4 Cent%=38.0 Oppo%=22.7")

print("\n=== HR/FB% ===")
for lab,t in [("Home",bb[bb.coors]),("Away",bb[~bb.coors])]:
    fb=t[t.bb_type=="fly_ball"]
    hr=t[(t.bb_type=="fly_ball")&(df.loc[t.index,"events"]=="home_run")] if False else None
print("  (home_runはbb_type='fly_ball'に分類されないケースがあるため次のセルで別集計)")
ev=df[df.events.notna()&(df.events!="")].copy()
for lab,t in [("Home",ev[ev.coors]),("Away",ev[~ev.coors])]:
    fbld=t[t.bb_type.isin(["fly_ball"])]
    hr=t[t.events=="home_run"]
    print(f"  {lab}: FB(打席終了分)={len(fbld)}  HR={len(hr)}  HR/FB%={100*len(hr)/max(len(fbld),1):.1f}")
print("  FanGraphs実測: Home HR/FB%=12.6 / Away HR/FB%=16.5")

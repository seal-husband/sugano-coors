"""菅野以外のロッキーズ投手について、TBF基準のゴロ/フライ/ライナー/ポップ構成比を
ホーム(クアーズ)/アウェイで比較する。菅野の表と同じ形式で、
(1)チーム合算 (2)投手内対応+ブートストラップ の両方を出す。
比較対象として他球団投手(Coors vs 通常Away)も同時に出す。"""
import sys
sys.stdout.reconfigure(encoding="utf-8")
import pandas as pd, numpy as np
pd.set_option("display.width", 240)
SUG=608372
rng=np.random.default_rng(31)

def load(p,yr):
    d=pd.read_parquet(p); d=d[d["game_type"]=="R"].copy(); d["year"]=yr
    d["is_home"]=np.where(d["inning_topbot"]=="Top", d["home_team"], d["away_team"])==d["home_team"]
    d["team"]=np.where(d["is_home"], d["home_team"], d["away_team"])
    d["coors"]=d["home_team"].eq("COL")
    return d
raw=pd.concat([load("../data/statcast_2025.parquet",2025),
               load("../data/statcast_2026.parquet",2026)], ignore_index=True)
pa=raw[raw.events.notna()&(raw.events!="")].copy()
order=["ground_ball","fly_ball","line_drive","popup"]
jp={"ground_ball":"ゴロ","fly_ball":"フライ","line_drive":"ライナー","popup":"ポップ"}

def team_agg(mask_h, mask_a, label):
    th=pa[mask_h]; ta=pa[mask_a]
    tbf_h=len(th); tbf_a=len(ta)
    print(f"\n--- {label} (チーム合算, TBF: Coors={tbf_h} / Away={tbf_a}) ---")
    for bt in order:
        nh=(th.bb_type==bt).sum(); na=(ta.bb_type==bt).sum()
        print(f"  {jp[bt]:<4}: Coors={100*nh/tbf_h:5.1f}%(n={nh:>4})  Away={100*na/tbf_a:5.1f}%(n={na:>4})  差={100*nh/tbf_h-100*na/tbf_a:+5.2f}pt")

def paired(mask_h, mask_a, label, minn_tbf=100):
    th=pa[mask_h].copy(); ta=pa[mask_a].copy()
    gh=th.groupby(["pitcher","year"]).size().rename("tbf_h")
    ga=ta.groupby(["pitcher","year"]).size().rename("tbf_a")
    idx=gh.index.intersection(ga.index)
    idx=idx[(gh.reindex(idx)>=minn_tbf/3)&(ga.reindex(idx)>=minn_tbf/3)]  # 緩めの閾値(投手単位TBFなので)
    print(f"\n--- {label} (投手内対応, n投手×年={len(idx)}) ---")
    for bt in order:
        rows=[]
        for pid,yr in idx:
            h=th[(th.pitcher==pid)&(th.year==yr)]; a=ta[(ta.pitcher==pid)&(ta.year==yr)]
            rows.append((100*(h.bb_type==bt).mean() if len(h) else np.nan, 100*(a.bb_type==bt).mean() if len(a) else np.nan,
                        len(h), len(a)))
        d=pd.DataFrame(rows, columns=["h","a","nh","na"]).dropna()
        diff=d.h-d.a
        if len(diff)<5: print(f"  {jp[bt]:<4}: 対応不足"); continue
        boot=np.array([rng.choice(diff.values,len(diff),replace=True).mean() for _ in range(4000)])
        print(f"  {jp[bt]:<4}: n={len(diff):>3}  平均Δ={diff.mean():+5.2f}pt  95%CI[{np.percentile(boot,2.5):+.2f},{np.percentile(boot,97.5):+.2f}]  "
              f"p={2*min((boot>0).mean(),(boot<0).mean()):.4f}")

# ロッキーズ(菅野除く)
mh = (pa.team=="COL")&(pa.is_home)&(pa.pitcher!=SUG)
ma = (pa.team=="COL")&(~pa.is_home)&(pa.pitcher!=SUG)
team_agg(mh, ma, "ロッキーズ(菅野を除く)")
paired(mh, ma, "ロッキーズ(菅野を除く)")

# 参考: 菅野自身(再掲)
mh_s=(pa.pitcher==SUG)&(pa.coors); ma_s=(pa.pitcher==SUG)&(~pa.coors)
team_agg(mh_s, ma_s, "菅野本人(参考再掲)")

# 参考: 他球団投手(Coors vs 通常Away)
mh_o=(pa.team!="COL")&(~pa.is_home)&(pa.home_team=="COL")
ma_o=(pa.team!="COL")&(~pa.is_home)&(pa.home_team!="COL")
team_agg(mh_o, ma_o, "他球団投手(Coors vs 通常Away、ホーム利抜き)")
paired(mh_o, ma_o, "他球団投手(Coors vs 通常Away)", minn_tbf=60)

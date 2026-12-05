"""wOBAの線形加重すら『恣意的』だという指摘に応え、加重の度合いを最小限まで落として
同じ検証をやり直す。
段階0: 塁打数(SLG)——単打=1塁打・二塁打=2塁打…は結果の定義そのもので推定ではない
段階1: 安打率(AVG)——ヒットかどうかの単純比率、加重ゼロ
段階2: 本塁打率——最も極端な結果だけを見る、加重ゼロ
これらで『構成シフトだけの寄与』を計算し直し、wOBA版の結論(-6%程度)が加重方法に
依存しないかを確認する。"""
import sys
sys.stdout.reconfigure(encoding="utf-8")
import pandas as pd, numpy as np
pd.set_option("display.width", 240)
SUG=608372
TB={"single":1,"double":2,"triple":3,"home_run":4}

def load(p,yr):
    d=pd.read_parquet(p); d=d[d["game_type"]=="R"].copy(); d["year"]=yr
    d["coors"]=d["home_team"].eq("COL")
    return d
raw=pd.concat([load("../data/statcast_2025.parquet",2025),
               load("../data/statcast_2026.parquet",2026)], ignore_index=True)
pa=raw[raw.events.notna()&(raw.events!="")].copy()
bip=pa[pa.bb_type.notna()].copy()
bip["tb"]=bip.events.map(TB).fillna(0.0)
bip["hit"]=bip.events.isin(TB).astype(float)
bip["hr"]=bip.events.eq("home_run").astype(float)

print("="*100); print("段階0-2: 打球種別の『加重ゼロ』な実測値(リーグ全体)"); print("="*100)
lg=bip.groupby("bb_type").apply(lambda t: pd.Series({
    "n":len(t), "塁打/打球(SLG相当)":t.tb.mean(), "安打率(AVG相当)":t.hit.mean(), "本塁打率":t.hr.mean()}),
    include_groups=False)
print(lg.round(4).to_string())

s=bip[(bip.pitcher==SUG)&(bip.year==2026)]
mix=pd.crosstab(s.bb_type, s.coors, normalize="columns").mul(100).rename(columns={True:"Home",False:"Away"})
we=mix["Away"]/100; wh=mix["Home"]/100
print("\n菅野2026の打球構成(実測):"); print(mix.round(1).to_string())

def decompose(metric_col, label, own=False):
    if own:
        vh = s[s.coors].groupby("bb_type")[metric_col].mean()
        va = s[~s.coors].groupby("bb_type")[metric_col].mean()
        v_for_mix = va  # 構成シフトの評価には「元々(Away)の中身」を使うのが筋
    else:
        v_for_mix = bip.groupby("bb_type")[metric_col].mean()
    idx = we.index.union(wh.index)
    we2=we.reindex(idx,fill_value=0); wh2=wh.reindex(idx,fill_value=0); v2=v_for_mix.reindex(idx).fillna(0)
    away_exp=(we2*v2).sum(); home_exp=(wh2*v2).sum()
    print(f"  [{label}] 構成シフトだけの効果(ウェイト={'菅野自身のAway実測' if own else 'リーグ平均'}): "
        f"{away_exp:.4f} → {home_exp:.4f}  (差 {home_exp-away_exp:+.4f})")
    if own:
        actual_away=(we2*va.reindex(idx).fillna(0)).sum(); actual_home=(wh2*vh.reindex(idx).fillna(0)).sum()
        print(f"       実際の変化(菅野自身): {actual_away:.4f} → {actual_home:.4f} (差 {actual_home-actual_away:+.4f})")
        print(f"       構成シフトが説明する割合: {100*(home_exp-away_exp)/(actual_home-actual_away):.1f}%")
    return home_exp-away_exp

print("\n"+"="*100); print("構成シフトだけの効果——加重方法を段階的に落として比較"); print("="*100)
for col,lab in [("tb","塁打/打球（SLG相当、加重=定義そのもの）"),("hit","安打率（加重ゼロ）"),("hr","本塁打率（加重ゼロ）")]:
    decompose(col, lab+" [リーグ平均ウェイト]", own=False)
    decompose(col, lab+" [菅野自身の実測ウェイト]", own=True)
    print()

print("="*100); print("較正: wOBA版(前回)の構成シフト効果 = -0.0009（リーグ平均）/ +0.0038（菅野自身）"); print("="*100)

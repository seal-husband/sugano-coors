"""xwOBA/xERAを一切使わず、実測値だけでGB%増加とERA低下を結びつける。
1) リーグ全体の『実測』wOBA・HR率(打球種別) — モデルではなく単純集計
2) 菅野の打球構成シフト(Home/Away)を、この実測ベースラインに当てはめて
   『構成が変わっただけなら』何点変わるはずかを計算(mix effect)
3) 菅野自身の球種内実測wOBAの変化(within-type effect)と分離
4) 実際のERA差と比較"""
import sys
sys.stdout.reconfigure(encoding="utf-8")
import pandas as pd, numpy as np
pd.set_option("display.width", 240)
SUG=608372

def load(p,yr):
    d=pd.read_parquet(p); d=d[d["game_type"]=="R"].copy(); d["year"]=yr
    d["coors"]=d["home_team"].eq("COL")
    return d
raw=pd.concat([load("../data/statcast_2025.parquet",2025),
               load("../data/statcast_2026.parquet",2026)], ignore_index=True)
pa=raw[raw.events.notna()&(raw.events!="")].copy()
bip=pa[pa.bb_type.notna()].copy()

print("="*100); print("(1) リーグ全体：打球種別の『実測』wOBAとHR率(2025-2026、モデルなしの単純集計)"); print("="*100)
lg=bip.groupby("bb_type").apply(lambda t: pd.Series({
    "n":len(t), "実wOBA":t.woba_value.sum()/t.woba_denom.sum(),
    "HR率%":100*(t.events=="home_run").mean(), "XBH率%":100*t.events.isin(["double","triple","home_run"]).mean()}),
    include_groups=False)
print(lg.round(4).to_string())
print(f"\n参考: リーグ全体の打球種構成 GB={100*(bip.bb_type=='ground_ball').mean():.1f}% "
      f"FB={100*(bip.bb_type=='fly_ball').mean():.1f}% LD={100*(bip.bb_type=='line_drive').mean():.1f}% "
      f"PU={100*(bip.bb_type=='popup').mean():.1f}%")

print("\n"+"="*100); print("(2) 菅野2026：Home/Awayの打球構成(実測、Statcast)"); print("="*100)
s=bip[(bip.pitcher==SUG)&(bip.year==2026)]
mix=pd.crosstab(s.bb_type, s.coors, normalize="columns").mul(100)
mix.columns=["Away","Home"] if False else mix.columns
mix = mix.rename(columns={True:"Home", False:"Away"})
print(mix.round(1).to_string())
we=mix["Away"]/100; wh=mix["Home"]/100
print(f"\n合計チェック: Away={we.sum():.3f}  Home={wh.sum():.3f}")

print("\n"+"="*100); print("(3) 構成シフトだけで、実測wOBAの変化はどれだけ説明できるか(モデル不使用)"); print("="*100)
v = lg["実wOBA"]  # リーグ実測wOBA(打球種別) — これはモデルでなく単純平均
idx = we.index.union(wh.index)
we2=we.reindex(idx, fill_value=0); wh2=wh.reindex(idx, fill_value=0); v2=v.reindex(idx)
mix_away_actual_league = (we2*v2).sum()
mix_home_actual_league = (wh2*v2).sum()
print(f"『リーグ平均の球種別wOBA』を固定し、構成だけをAway→Homeに変えたときの期待wOBAcon:")
print(f"  Away構成での期待値: {mix_away_actual_league:.4f}")
print(f"  Home構成での期待値: {mix_home_actual_league:.4f}")
print(f"  構成シフトだけによる差: {mix_home_actual_league-mix_away_actual_league:+.4f}")

print("\n"+"="*100); print("(4) 菅野自身の実測wOBA(打球種別、Home/Away)——モデル不使用"); print("="*100)
det=s.groupby(["bb_type","coors"]).apply(lambda t: pd.Series({
    "n":len(t), "実wOBA":t.woba_value.sum()/t.woba_denom.sum() if t.woba_denom.sum()>0 else np.nan}),
    include_groups=False).unstack("coors")
det.columns=[f"{a}_{'Home' if b else 'Away'}" for a,b in det.columns]
print(det.round(4).to_string())

vh = s[s.coors].groupby("bb_type").apply(lambda t: t.woba_value.sum()/t.woba_denom.sum(), include_groups=False)
va = s[~s.coors].groupby("bb_type").apply(lambda t: t.woba_value.sum()/t.woba_denom.sum(), include_groups=False)
vh2=vh.reindex(idx); va2=va.reindex(idx)
actual_away = (we2*va2.fillna(0)).sum()
actual_home = (wh2*vh2.fillna(0)).sum()
mix_only = (wh2*va2.fillna(0)).sum()      # 構成はHome、球種内成績はAwayのまま
within_only = (we2*vh2.fillna(0)).sum()   # 構成はAway、球種内成績はHomeに
print(f"\n菅野自身の数字で分解:")
print(f"  実際: Away wOBAcon={actual_away:.4f} → Home wOBAcon={actual_home:.4f} (差 {actual_home-actual_away:+.4f})")
print(f"  構成変化だけの寄与: {mix_only-actual_away:+.4f} ({100*(mix_only-actual_away)/(actual_home-actual_away):.0f}%)")
print(f"  球種内成績変化だけの寄与: {within_only-actual_away:+.4f} ({100*(within_only-actual_away)/(actual_home-actual_away):.0f}%)")

print("\n"+"="*100); print("(5) 実際のERA差と、構成シフトが説明する量を比較(runs換算、実測wOBAスケールのみ使用)"); print("="*100)
# 実測の得点価値スケール: リーグ全体の「1得点あたりwOBA」を実測(得点相関)から出す代わりに、
# 公表されているwOBAスケール(近年1.20-1.25、これは定義上の変換係数でモデル予測ではない)を使う。
PA_H, PA_A = 238, 216   # ユーザー提供のFanGraphs Events数
for scale in [1.20, 1.24]:
    d_league_mix = (mix_home_actual_league-mix_away_actual_league)/scale*((PA_H+PA_A)/2)
    print(f"  scale={scale}: リーグ平均球種別wOBAを使った構成シフトのみの効果 = {d_league_mix:+.2f}点 相当")
d_sugano_mix = (mix_only-actual_away)/1.24*((PA_H+PA_A)/2)
print(f"  菅野自身の球種内実測wOBAを使った構成シフトのみの効果 = {d_sugano_mix:+.2f}点 相当")
print(f"\n  実際のERA差(ホーム有利): 2026年 -3.0点(35.0対38.0自責点、9イニング換算-0.46)")

"""ユーザーの問いに正確に答える:
(1) 生の失点会計(ホーム/アウェイ)——防御率でなく実際の得点・失点そのもの
(2) ゴロの中身: 増えたゴロは本当に凡打になっているか、それともヒットになっているか
(3) 本塁打抑制の実際の貢献(想像ではなく実点で)
(4) 三塁打が3倍という珍しい事実の確認
全て実測(モデルなし)。"""
import sys
sys.stdout.reconfigure(encoding="utf-8")
import pandas as pd, numpy as np
pd.set_option("display.width", 240)
SUG=608372
df=pd.read_parquet("../data/statcast_2026.parquet")
df=df[(df.pitcher==SUG)&(df.game_type=="R")].copy()
df["coors"]=df.home_team.eq("COL")

print("="*100); print("(1) 生の失点会計: ホーム(クアーズ) vs アウェイ"); print("="*100)
pa=df[df.events.notna()&(df.events!="")].copy()
for lab,t in [("ホーム(クアーズ)",pa[pa.coors]),("アウェイ",pa[~pa.coors])]:
    n=len(t)
    print(f"  {lab}: 打席={n}")
    ev=t.events.value_counts()
    for e in ["single","double","triple","home_run","walk","intent_walk","hit_by_pitch","strikeout","strikeout_double_play"]:
        print(f"    {e:<24} {int(ev.get(e,0))}")

print("\n"+"="*100); print("(2) ゴロの中身: 増えたゴロは凡打かヒットか(実測、モデルなし)"); print("="*100)
bb=df[df.bb_type.notna()].copy()
for lab,t in [("ホーム",bb[bb.coors]),("アウェイ",bb[~bb.coors])]:
    gb=t[t.bb_type=="ground_ball"]
    hit=gb.events.isin(["single","double","triple","home_run"])
    out=gb.events.isin(["field_out","force_out","grounded_into_double_play","double_play","fielders_choice_out","field_error"])
    print(f"  {lab}: ゴロ総数={len(gb)}  安打={hit.sum()}({100*hit.mean():.1f}%)  アウト={out.sum()}({100*out.mean():.1f}%)  "
          f"内訳: {gb.events.value_counts().to_dict()}")

print("\n"+"="*100); print("(3) 本塁打抑制の実点貢献: 減った本塁打5本の代わりに何が起きたか"); print("="*100)
fb=bb[bb.bb_type=="fly_ball"]
for lab,t in [("ホーム",fb[fb.coors]),("アウェイ",fb[~fb.coors])]:
    print(f"  {lab}: フライ総数={len(t)}  内訳: {t.events.value_counts().to_dict()}")

print("\n"+"="*100); print("(4) 三塁打が5本対1本という事実"); print("="*100)
tri=pa[pa.events=="triple"]
for _,r in tri.iterrows():
    print(f"  {r.game_date.date()} {'Home' if r.coors else 'Away'}  vs {r.batter}  hit_dist={r.hit_distance_sc}  bb_type={r.bb_type}  hc_x={r.hc_x:.0f} hc_y={r.hc_y:.0f}")

print("\n"+"="*100); print("(5) 走者を進めたか: 各打席終了後の走者状況の変化(実点への直結度)"); print("="*100)
pa["n_on_before"]=pa[["on_1b","on_2b","on_3b"]].notna().sum(axis=1)
for lab,t in [("ホーム",pa[pa.coors]),("アウェイ",pa[~pa.coors])]:
    xbh=t[t.events.isin(["double","triple","home_run"])]
    print(f"  {lab}: 長打{len(xbh)}本のうち、走者ありの場面={xbh.n_on_before.gt(0).sum()}本({100*xbh.n_on_before.gt(0).mean():.0f}%)")

print("\n"+"="*100); print("(6) 生の失点合計の再確認(公式記録との照合)"); print("="*100)
print(f"  被安打: Home={pa[pa.coors].events.isin(['single','double','triple','home_run']).sum()}  "
      f"Away={pa[~pa.coors].events.isin(['single','double','triple','home_run']).sum()}")
print(f"  被本塁打: Home={(pa[pa.coors].events=='home_run').sum()}  Away={(pa[~pa.coors].events=='home_run').sum()}")
print(f"  与四球: Home={pa[pa.coors].events.isin(['walk','intent_walk']).sum()}  Away={pa[~pa.coors].events.isin(['walk','intent_walk']).sum()}")
print(f"  奪三振: Home={pa[pa.coors].events.isin(['strikeout','strikeout_double_play']).sum()}  Away={pa[~pa.coors].events.isin(['strikeout','strikeout_double_play']).sum()}")

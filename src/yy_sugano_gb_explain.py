"""菅野自身のGB%(打球化した球のうちゴロの割合)変化を、
(1)球種構成の変化(mix) (2)各球種自身のゴロ化率の変化(within)
に分解し、確立した物理前提(FF/SI/FCはIVB損失でゴロ化、CUはむしろ平らになりフライ化)
と整合するか確認する。"""
import sys
sys.stdout.reconfigure(encoding="utf-8")
import pandas as pd, numpy as np
pd.set_option("display.width", 240)
SUG=608372
df=pd.read_parquet("../data/statcast_2026.parquet")
df=df[(df.pitcher==SUG)&(df.game_type=="R")&df.pitch_type.notna()].copy()
df["coors"]=df.home_team.eq("COL")
bb=df[df.bb_type.notna()].copy()
bb["gb"]=bb.bb_type.eq("ground_ball").astype(float)
bb["fb"]=bb.bb_type.eq("fly_ball").astype(float)

order=["FF","SI","FC","ST","SL","CU","FS"]
def stats_by(coors_val):
    t=bb[bb.coors==coors_val]; n=len(t)
    g=t.groupby("pitch_type").agg(n=("gb","size"), gb=("gb","mean"), fb=("fb","mean"))
    g["w"]=g["n"]/n
    return g.reindex(order).fillna(0), n
gh,nh=stats_by(True); ga,na=stats_by(False)

print("球種別: 構成比w(打球化した球の中での割合) と ゴロ化率v")
comp=pd.DataFrame({"w_home":gh.w,"w_away":ga.w,"gb_home":gh.gb,"gb_away":ga.gb,"n_home":gh.n,"n_away":ga.n})
print(comp.round(3).to_string())

GB_home=(gh.w*gh.gb).sum(); GB_away=(ga.w*ga.gb).sum()
print(f"\n全体ゴロ率(打球化した球のうち): ホーム={GB_home:.4f}  アウェイ={GB_away:.4f}  差={GB_home-GB_away:+.4f}")

mix=(( (gh.w-ga.w)*ga.gb ).sum() + ( (gh.w-ga.w)*gh.gb ).sum())/2
within=(( ga.w*(gh.gb-ga.gb) ).sum() + ( gh.w*(gh.gb-ga.gb) ).sum())/2
print(f"\nmix効果(球種構成の変化だけ)   = {mix:+.4f}  ({100*mix/(GB_home-GB_away):.1f}%)")
print(f"within効果(各球種のゴロ化率変化) = {within:+.4f}  ({100*within/(GB_home-GB_away):.1f}%)")
print(f"合計 = {mix+within:+.4f}")

print("\n球種別within寄与(構成比はHome固定): 物理前提との整合性チェック")
wb=gh.w*(gh.gb-ga.gb)
for c in order:
    print(f"  {c:<3}: within寄与={wb[c]:+.4f}   (Δゴロ化率={100*(gh.gb[c]-ga.gb[c]):+.1f}pt, w_home={100*gh.w[c]:.1f}%)")
print(f"  合計={wb.sum():+.4f}")

print("\n"+"="*80)
print("FB(フライ化率)についても同じ分解")
print("="*80)
FB_home=(gh.w*gh.fb).sum(); FB_away=(ga.w*ga.fb).sum()
print(f"全体フライ率: ホーム={FB_home:.4f}  アウェイ={FB_away:.4f}  差={FB_home-FB_away:+.4f}")
mixf=(( (gh.w-ga.w)*ga.fb ).sum() + ( (gh.w-ga.w)*gh.fb ).sum())/2
withinf=(( ga.w*(gh.fb-ga.fb) ).sum() + ( gh.w*(gh.fb-ga.fb) ).sum())/2
print(f"mix効果   = {mixf:+.4f}  ({100*mixf/(FB_home-FB_away):.1f}%)")
print(f"within効果 = {withinf:+.4f}  ({100*withinf/(FB_home-FB_away):.1f}%)")
wbf=gh.w*(gh.fb-ga.fb)
for c in order:
    print(f"  {c:<3}: within寄与={wbf[c]:+.4f}   (Δフライ化率={100*(gh.fb[c]-ga.fb[c]):+.1f}pt)")

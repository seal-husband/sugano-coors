"""実wOBAの差を、TBF基準の構成比×カテゴリ別実wOBAに完全分解する。
mix効果(構成比だけ変えたら) と within効果(中身の質だけ変えたら) を両方計算し、
足し合わせて実際の差に一致することを検算する(交差項も明示)。"""
import sys
sys.stdout.reconfigure(encoding="utf-8")
import pandas as pd, numpy as np
pd.set_option("display.width", 240)
SUG=608372
df=pd.read_parquet("../data/statcast_2026.parquet")
df=df[(df.pitcher==SUG)&(df.game_type=="R")].copy()
df["coors"]=df.home_team.eq("COL")
pa=df[df.events.notna()&(df.events!="")].copy()

# カテゴリごとの実wOBA分子分母(woba_value/woba_denomをそのまま使う=実測の線形加重、モデル予測は使わない)
pa["cat"]=np.select(
    [pa.events.isin(["strikeout","strikeout_double_play"]),
     pa.events.isin(["walk","intent_walk"]),
     pa.events.eq("hit_by_pitch"),
     pa.bb_type=="ground_ball", pa.bb_type=="fly_ball",
     pa.bb_type=="line_drive", pa.bb_type=="popup"],
    ["K","BB","HBP","GB","FB","LD","PU"], default="other")
print("other行:", (pa.cat=="other").sum(), pa[pa.cat=="other"].events.unique())

order=["K","BB","HBP","GB","FB","LD","PU"]
jp={"K":"三振","BB":"四球","HBP":"死球","GB":"ゴロ","FB":"フライ","LD":"ライナー","PU":"ポップ"}

def stats_by(coors_val):
    t=pa[pa.coors==coors_val]
    tbf=len(t)
    g=t.groupby("cat").agg(n=("cat","size"), num=("woba_value","sum"), den=("woba_denom","sum"))
    g["w"]=g["n"]/tbf                              # TBF構成比
    g["v"]=g["num"]/g["den"].replace(0,np.nan)      # カテゴリ内 実wOBA(打席あたり真の加重平均)
    g["v"]=g["v"].fillna(0)
    return g.reindex(order).fillna(0), tbf

gh,tbf_h = stats_by(True)
ga,tbf_a = stats_by(False)
print(f"\nTBF: ホーム={tbf_h}  アウェイ={tbf_a}")
print("\nカテゴリ別 w(構成比)とv(カテゴリ内実wOBA):")
comp=pd.DataFrame({"w_home":gh.w,"v_home":gh.v,"w_away":ga.w,"v_away":ga.v})
comp.index=[jp[c] for c in comp.index]
print(comp.round(4).to_string())

W_home=(gh.w*gh.v).sum(); W_away=(ga.w*ga.v).sum()
print(f"\n実際の全体wOBA: ホーム={W_home:.4f}  アウェイ={W_away:.4f}  差={W_home-W_away:+.4f}")

# 標準的な分解(Away重みで評価するmix効果 + Home中身で評価するwithin効果、を平均する対称版)
mix_effect_a = ((gh.w-ga.w)*ga.v).sum()      # 構成比だけ変えた場合の変化(中身はAwayのまま)
mix_effect_h = ((gh.w-ga.w)*gh.v).sum()      # 構成比だけ変えた場合の変化(中身はHomeのまま)
within_effect_a = (ga.w*(gh.v-ga.v)).sum()   # 中身だけ変えた場合の変化(構成比はAwayのまま)
within_effect_h = (gh.w*(gh.v-ga.v)).sum()   # 中身だけ変えた場合の変化(構成比はHomeのまま)
mix_sym=(mix_effect_a+mix_effect_h)/2
within_sym=(within_effect_a+within_effect_h)/2
print(f"\n=== 分解(対称版、mix+within=実際の差になるよう検算) ===")
print(f"  mix効果(構成比の変化だけ)    = {mix_sym:+.4f}   ({100*mix_sym/(W_home-W_away):.1f}%)")
print(f"  within効果(中身の質の変化だけ) = {within_sym:+.4f}   ({100*within_sym/(W_home-W_away):.1f}%)")
print(f"  合計 = {mix_sym+within_sym:+.4f}  (実際の差 {W_home-W_away:+.4f} と一致するはず)")

print(f"\n=== カテゴリ別のwithin寄与(構成比はHomeで固定、どのカテゴリの質変化が効いたか) ===")
within_by_cat = gh.w*(gh.v-ga.v)
for c in order:
    print(f"  {jp[c]:<4}: within寄与={within_by_cat[c]:+.4f}")
print(f"  合計={within_by_cat.sum():+.4f}")

print(f"\n=== カテゴリ別のmix寄与(中身はAwayで固定、どのカテゴリの構成比変化が効いたか) ===")
mix_by_cat = (gh.w-ga.w)*ga.v
for c in order:
    print(f"  {jp[c]:<4}: mix寄与={mix_by_cat[c]:+.4f}")
print(f"  合計={mix_by_cat.sum():+.4f}")

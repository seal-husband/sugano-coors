"""4群のDiD設計で、Coors固有の効果と一般的なホームアドバンテージを分離する。

  セルA: ロッキーズ投手 @ホーム(=クアーズ)
  セルB: ロッキーズ投手 @アウェイ(=クアーズ以外)
  セルC: 他球団投手     @クアーズ(彼らにとってのアウェイ)
  セルD: 他球団投手     @アウェイ・クアーズ以外(=通常のアウェイ)

  A-B = クアーズ効果 + ホームアドバンテージ (分離不可、ロッキーズの本拠地は常にクアーズなので)
  C-D = クアーズ効果のみ (どちらもアウェイ試合なので、ホームアドバンテージは両側でキャンセルされる)
  DiD = (A-B) - (C-D) = ホームアドバンテージの推定値
  同一投手内対応で投手の質の交絡も落とす。"""
import sys
sys.stdout.reconfigure(encoding="utf-8")
import pandas as pd, numpy as np
from scipy import stats
pd.set_option("display.width", 240)
SUG=608372
rng=np.random.default_rng(3)

def load(p,yr):
    d=pd.read_parquet(p); d=d[d["game_type"]=="R"].copy(); d["year"]=yr
    d["is_home"]=np.where(d["inning_topbot"]=="Top", d["home_team"], d["away_team"])==d["home_team"]
    d["team"]=np.where(d["is_home"], d["home_team"], d["away_team"])
    return d
raw=pd.concat([load("../data/statcast_2025.parquet",2025),
               load("../data/statcast_2026.parquet",2026)], ignore_index=True)

pa=raw[raw["events"].notna()&(raw["events"]!="")].copy()
pa["xw"]=pa["estimated_woba_using_speedangle"]

def cell(mask, minPA=1):
    t=pa[mask]
    g=t.groupby(["pitcher","year"]).agg(PA=("events","size"), num=("woba_value","sum"), den=("woba_denom","sum"),
                                        xw=("xw","mean"))
    g["wOBA"]=g["num"]/g["den"]
    return g[g.PA>=minPA]

cA = cell((pa.team=="COL")&(pa.is_home))                          # ロッキーズ@クアーズ
cB = cell((pa.team=="COL")&(~pa.is_home))                          # ロッキーズ@アウェイ
cC = cell((pa.team!="COL")&(~pa.is_home)&(pa.home_team=="COL"))    # 他球団@クアーズ(アウェイ)
cD = cell((pa.team!="COL")&(~pa.is_home)&(pa.home_team!="COL"))    # 他球団@通常アウェイ

print(f"打席数: A(ロッキーズ@クアーズ)={cA.PA.sum():.0f}  B(ロッキーズ@アウェイ)={cB.PA.sum():.0f}  "
      f"C(他球団@クアーズ)={cC.PA.sum():.0f}  D(他球団@通常アウェイ)={cD.PA.sum():.0f}")

def wavg(g, col, w="PA" if False else "den"):
    return (g["num"].sum()/g["den"].sum()) if col=="wOBA" else (g["xw"]*g["PA"]).sum()/g["PA"].sum()

print("\n=== 単純な球団合算(全ロッキーズ投手 vs 全他球団投手, 打者側の値=投手には不利な方向が正) ===")
for nm,g in [("A ロッキーズ@クアーズ",cA),("B ロッキーズ@アウェイ",cB),("C 他球団@クアーズ",cC),("D 他球団@通常アウェイ",cD)]:
    print(f"  {nm:<24} PA={g.PA.sum():>7.0f}  wOBA={wavg(g,'wOBA'):.4f}  xwOBA={wavg(g,'xw'):.4f}")

AmB_w = wavg(cA,"wOBA")-wavg(cB,"wOBA"); CmD_w = wavg(cC,"wOBA")-wavg(cD,"wOBA")
AmB_x = wavg(cA,"xw")-wavg(cB,"xw");     CmD_x = wavg(cC,"xw")-wavg(cD,"xw")
print(f"\n  A-B (ロッキーズ:クアーズ−アウェイ) wOBA={AmB_w:+.4f}  xwOBA={AmB_x:+.4f}   ← クアーズ効果+ホーム利")
print(f"  C-D (他球団:クアーズ−通常アウェイ) wOBA={CmD_w:+.4f}  xwOBA={CmD_x:+.4f}   ← クアーズ効果のみ(アウェイ同士)")
print(f"  DiD = (A-B)-(C-D)                  wOBA={AmB_w-CmD_w:+.4f}  xwOBA={AmB_x-CmD_x:+.4f}   ← ホームアドバンテージ")

print("\n=== 同一投手内対応(投手の質の交絡を落とす)+ ブートストラップ95%CI ===")
def paired_diff(c1, c2, col="wOBA", nboot=5000):
    j = c1[["num","den","xw","PA"]].join(c2[["num","den","xw","PA"]], lsuffix="_1", rsuffix="_2", how="inner")
    if len(j)<5: return None
    if col=="wOBA":
        v1=j["num_1"]/j["den_1"]; v2=j["num_2"]/j["den_2"]; w=np.minimum(j["den_1"],j["den_2"])
    else:
        v1=j["xw_1"]; v2=j["xw_2"]; w=np.minimum(j["PA_1"],j["PA_2"])
    d=(v1-v2).values
    boot=np.array([rng.choice(d,len(d),replace=True).mean() for _ in range(nboot)])
    return dict(n=len(j), mean=d.mean(), lo=np.percentile(boot,2.5), hi=np.percentile(boot,97.5),
               p=2*min((boot>0).mean(),(boot<0).mean()))

for col in ["wOBA","xw"]:
    lab="wOBA" if col=="wOBA" else "xwOBA"
    r_ab = paired_diff(cA,cB,col)
    r_cd = paired_diff(cC,cD,col)
    print(f"\n  [{lab}] A-B (ロッキーズ投手内対応, n={r_ab['n']}): {r_ab['mean']:+.4f}  95%CI[{r_ab['lo']:+.4f},{r_ab['hi']:+.4f}]  p={r_ab['p']:.3f}")
    print(f"  [{lab}] C-D (他球団投手内対応, n={r_cd['n']}):    {r_cd['mean']:+.4f}  95%CI[{r_cd['lo']:+.4f},{r_cd['hi']:+.4f}]  p={r_cd['p']:.3f}")
    diff = r_ab['mean']-r_cd['mean']
    se = np.sqrt(((r_ab['hi']-r_ab['lo'])/3.92)**2 + ((r_cd['hi']-r_cd['lo'])/3.92)**2)
    print(f"  [{lab}] DiD (ホームアドバンテージ推定):        {diff:+.4f}  近似95%CI[{diff-1.96*se:+.4f},{diff+1.96*se:+.4f}]")

print("\n=== 菅野個人: セルAとセルBの値 ===")
for cell_name, g in [("A ホーム(クアーズ)",cA),("B アウェイ",cB)]:
    if SUG in g.index.get_level_values(0):
        for yr in [2025,2026]:
            if (SUG,yr) in g.index:
                row=g.loc[(SUG,yr)]
                print(f"  {cell_name} {yr}: PA={row.PA:.0f}  wOBA={row.num/row.den:.4f}  xwOBA={row.xw:.4f}")

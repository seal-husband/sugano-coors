import sys
sys.stdout.reconfigure(encoding="utf-8")
import pandas as pd, numpy as np
pd.set_option("display.width", 240)
SUG=608372
df=pd.read_parquet("../data/statcast_2026.parquet")
df=df[(df.pitcher==SUG)&(df.game_type=="R")].copy()
df["coors"]=df.home_team.eq("COL")
pa=df[df.events.notna()&(df.events!="")].copy()
bb=pa[pa.bb_type.notna()].copy()
bb["is_hit"]=bb.events.isin(["single","double","triple","home_run"])
bb["is_hr"]=bb.events.eq("home_run")

TBF={"ホーム":293,"アウェイ":273}
K={"ホーム":int(pa[pa.coors].events.isin(["strikeout","strikeout_double_play"]).sum()),
   "アウェイ":int(pa[~pa.coors].events.isin(["strikeout","strikeout_double_play"]).sum())}
BB={"ホーム":int(pa[pa.coors].events.isin(["walk","intent_walk"]).sum()),
    "アウェイ":int(pa[~pa.coors].events.isin(["walk","intent_walk"]).sum())}
HBP={"ホーム":int((pa[pa.coors].events=="hit_by_pitch").sum()),
     "アウェイ":int((pa[~pa.coors].events=="hit_by_pitch").sum())}

order=["ground_ball","fly_ball","line_drive","popup"]
jp={"ground_ball":"ゴロ","fly_ball":"フライ","line_drive":"ライナー","popup":"ポップ"}
rows=[]
for lab in ["ホーム","アウェイ"]:
    coors_val = (lab=="ホーム")
    t_tbf = TBF[lab]
    rows.append(dict(区分=lab, カテゴリ="三振", n=K[lab], TBF比=100*K[lab]/t_tbf))
    rows.append(dict(区分=lab, カテゴリ="四球", n=BB[lab], TBF比=100*BB[lab]/t_tbf))
    rows.append(dict(区分=lab, カテゴリ="死球", n=HBP[lab], TBF比=100*HBP[lab]/t_tbf))
    for bt in order:
        t=bb[(bb.bb_type==bt)&(bb.coors==coors_val)]
        rows.append(dict(区分=lab, カテゴリ=jp[bt], n=len(t), TBF比=100*len(t)/t_tbf,
            安打=int(t.is_hit.sum()), 安打率=100*t.is_hit.mean() if len(t) else np.nan,
            HR=int(t.is_hr.sum()),
            平均EV=t.launch_speed.mean(), 平均LA=t.launch_angle.mean(),
            平均xwOBA=t["estimated_woba_using_speedangle"].mean(),
            実wOBA=(t.woba_value.sum()/t.woba_denom.sum()) if t.woba_denom.sum()>0 else np.nan))
R=pd.DataFrame(rows)
order_cat=["三振","四球","死球","ゴロ","フライ","ライナー","ポップ"]
R["カテゴリ"]=pd.Categorical(R["カテゴリ"], categories=order_cat, ordered=True)
R=R.sort_values(["カテゴリ","区分"])
cols=["カテゴリ","区分","n","TBF比","安打","安打率","HR","平均EV","平均LA","平均xwOBA","実wOBA"]
print("="*130)
print("菅野(2026年)：TBFに占める割合つき全カテゴリ内訳")
print("="*130)
print(R[cols].round(3).to_string(index=False))

print("\n検算(TBF比の合計=100%になるはず):")
print(R.groupby("区分")["TBF比"].sum().round(2))

print("\n--- TBF比の差(ホーム-アウェイ) ---")
piv=R.pivot(index="カテゴリ", columns="区分", values="TBF比").reindex(order_cat)
piv["差"]=piv["ホーム"]-piv["アウェイ"]
print(piv.round(2).to_string())
print(f"差の合計(検算=0): {piv['差'].sum():+.2f}")

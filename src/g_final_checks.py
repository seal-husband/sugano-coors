import sys
sys.stdout.reconfigure(encoding="utf-8")
import pandas as pd, numpy as np
from scipy import stats
pd.set_option("display.width", 240)
SUG=608372
df = pd.read_parquet("../data/statcast_2026.parquet")
df = df[df["game_type"]=="R"].copy(); df["coors"]=df["home_team"].eq("COL")

# 1. FSの空振り率差の検定
sws={"swinging_strike","swinging_strike_blocked","foul_tip","foul","hit_into_play","foul_bunt","missed_bunt","bunt_foul_tip"}
sw={"swinging_strike","swinging_strike_blocked","foul_tip","missed_bunt"}
s=df[(df.pitcher==SUG)&(df.pitch_type=="FS")]
a=s[s.coors]; b=s[~s.coors]
for lab,t in [("COL",a),("他",b)]:
    sg=t[t.description.isin(sws)]; print(f"  FS@{lab}: 球数{len(t)} スイング{len(sg)} 空振り{t.description.isin(sw).sum()} Whiff%={100*t.description.isin(sw).sum()/len(sg):.1f}")
ct=np.array([[a.description.isin(sw).sum(), a.description.isin(sws).sum()-a.description.isin(sw).sum()],
             [b.description.isin(sw).sum(), b.description.isin(sws).sum()-b.description.isin(sw).sum()]])
print(f"  FS Whiff% COL vs 他: Fisher p={stats.fisher_exact(ct)[1]:.4f}  (χ2 p={stats.chi2_contingency(ct)[1]:.4f})")

# 2. FF-FS の縦変化の分離幅
m=df[(df.pitcher==SUG)&df.pitch_type.isin(["FF","FS"])&df.pfx_z.notna()].copy(); m["z"]=m.pfx_z*12
for lab,t in [("COL",m[m.coors]),("他球場",m[~m.coors])]:
    ff=t[t.pitch_type=="FF"]["z"].mean(); fs=t[t.pitch_type=="FS"]["z"].mean()
    print(f"  {lab}: FF={ff:.2f}in FS={fs:.2f}in 分離={ff-fs:.2f}in")

# 3. 規定投球回投手の中での菅野
pa=df[df["events"].notna()&(df["events"]!="")]
bf=pa.groupby("pitcher").size(); qual=bf[bf>=400].index
print(f"\n=== 400打者以上と対戦した先発級 {len(qual)}人の中での菅野 ===")
g=pa[pa.pitcher.isin(qual)].groupby("pitcher").apply(lambda t: pd.Series({
  "PA":len(t), "wOBA":t.woba_value.sum()/t.woba_denom.sum(),
  "xwOBA":t["estimated_woba_using_speedangle"].fillna(t.woba_value).sum()/t.woba_denom.sum(),
  "K%":100*t.events.isin(["strikeout","strikeout_double_play"]).mean(),
  "BB%":100*t.events.eq("walk").mean(),
  "HR%":100*t.events.eq("home_run").mean()}), include_groups=False)
g["gap"]=g.wOBA-g.xwOBA
sg=g.loc[SUG]
for c in ["wOBA","xwOBA","K%","BB%","HR%","gap"]:
    print(f"  {c:>6}: 菅野 {sg[c]:+.4f}  中央値 {g[c].median():+.4f}  百分位 {(g[c]<sg[c]).mean()*100:5.1f}%")

# 4. ロッキーズ先発陣の中での位置
col_p = pa[pa.coors & (pa.inning_topbot=="Top")]["pitcher"].unique()
cg = pa[pa.pitcher.isin(col_p)].groupby("pitcher").apply(lambda t: pd.Series({
  "PA":len(t), "wOBA":t.woba_value.sum()/t.woba_denom.sum(),
  "xwOBA":t["estimated_woba_using_speedangle"].fillna(t.woba_value).sum()/t.woba_denom.sum()}), include_groups=False)
cg=cg[cg.PA>=200].sort_values("wOBA")
names = df.drop_duplicates("pitcher").set_index("pitcher")["player_name"]
cg["名前"]=names.reindex(cg.index)
cg["gap"]=(cg.wOBA-cg.xwOBA).round(4)
print(f"\n=== ロッキーズ投手(200打席以上) 被wOBA順 ===")
print(cg[["名前","PA","wOBA","xwOBA","gap"]].round(4).to_string())

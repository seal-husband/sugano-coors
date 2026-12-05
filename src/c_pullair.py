"""C: 仮説3。打球方向×打球角度(Pull Air%)を計算し、菅野をクアーズで投げた他投手と比較する。
Savant流の定義: 打球方向を3等分(pull/straight/oppo)、LA>=10 を Air とする。"""
import sys
sys.stdout.reconfigure(encoding="utf-8")
import pandas as pd, numpy as np
from scipy import stats
pd.set_option("display.width", 240)

df = pd.read_parquet("../data/statcast_2026.parquet")
df = df[df["game_type"]=="R"].copy()
b = df[df["launch_angle"].notna() & df["launch_speed"].notna() & df["hc_x"].notna() & df["hc_y"].notna()].copy()
# 打球方向(度): -45=左翼線, +45=右翼線
b["spray"] = np.degrees(np.arctan2(b["hc_x"]-125.42, 198.27-b["hc_y"]))
# 打者の引っ張り方向を正にそろえる (右打者は左方向が引っ張り)
b["adj_spray"] = np.where(b["stand"]=="R", -b["spray"], b["spray"])
b = b[b["adj_spray"].between(-50,50)]
b["dir"] = pd.cut(b["adj_spray"], [-50,-15,15,50], labels=["流し","センター","引っ張り"])
b["air"] = b["launch_angle"] >= 10
b["pull_air"] = (b["dir"]=="引っ張り") & b["air"]
b["coors"] = b["home_team"].eq("COL")
b["barrel"] = (b["launch_speed"]>=98) & b["launch_angle"].between(26,30)
b["sweet"] = b["launch_angle"].between(8,32)
b["gb"] = b["launch_angle"] < 10
print("BBE(方向つき):", len(b))

def prof(t):
    return pd.Series({"BBE":len(t), "PullAir%":100*t["pull_air"].mean(), "GB%":100*t["gb"].mean(),
        "SweetSpot%":100*t["sweet"].mean(), "Barrel%":100*t["barrel"].mean(),
        "EV":t["launch_speed"].mean(), "LA":t["launch_angle"].mean(),
        "実wOBAcon":t["woba_value"].sum()/t["woba_denom"].sum(),
        "xwOBAcon":t["estimated_woba_using_speedangle"].mean()})

print("\n=== クアーズでの打球プロファイル: 菅野 vs 他 ===")
c = b[b.coors]
rows = {"菅野@COL": prof(c[c.pitcher==608372]),
        "他のCOL投手@COL": prof(c[(c.pitcher!=608372) & (c.inning_topbot=="Top")]),
        "ビジター投手@COL": prof(c[c.inning_topbot=="Bot"]),
        "COL以外の球場・全投手": prof(b[~b.coors])}
print(pd.DataFrame(rows).T.round(3).to_string())

print("\n=== 菅野自身: Coors vs 他球場 ===")
s = b[b.pitcher==608372]
print(pd.DataFrame({"菅野@COL":prof(s[s.coors]), "菅野@他球場":prof(s[~s.coors])}).T.round(3).to_string())

# クアーズで100打球以上投げた投手の中での菅野の位置
print("\n=== クアーズで50打球以上の投手内での菅野の百分位 ===")
grp = c.groupby("pitcher").apply(prof, include_groups=False)
grp = grp[grp["BBE"]>=50]
print("該当投手:", len(grp))
sug = grp.loc[608372]
for m in ["PullAir%","GB%","SweetSpot%","Barrel%","EV","実wOBAcon","xwOBAcon"]:
    pct = (grp[m] < sug[m]).mean()*100
    print(f"  {m:>11}: 菅野 {sug[m]:8.3f} / 中央値 {grp[m].median():8.3f} / 百分位 {pct:5.1f}%")

# PullAir% と クアーズでの被wOBAcon の関係(そもそもPullAirを減らすことが有効か)
sc = grp[grp["BBE"]>=50]
for m in ["PullAir%","GB%","Barrel%","EV"]:
    r = stats.pearsonr(sc[m], sc["実wOBAcon"])
    print(f"  クアーズ内 {m} vs 実wOBAcon: r={r[0]:+.3f} (p={r[1]:.3f}, n={len(sc)})")
grp.to_csv("../output/coors_bbe_profiles.csv")

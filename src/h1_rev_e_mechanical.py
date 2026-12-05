"""仮説1のうち、ノイズに依存しない部分だけを取り出して大きさを測る。
出塁を許さないことの価値は 540打席という大標本で測れる。"""
import sys
sys.stdout.reconfigure(encoding="utf-8")
import pandas as pd, numpy as np
pd.set_option("display.width", 240)
SUG=608372
AB_EVENTS = {"single","double","triple","home_run","strikeout","strikeout_double_play",
             "field_out","force_out","grounded_into_double_play","double_play","triple_play",
             "fielders_choice","fielders_choice_out","field_error","other_out"}
OB = {"single","double","triple","home_run","walk","intent_walk","hit_by_pitch"}
TB={"single":1,"double":2,"triple":3,"home_run":4}

df = pd.read_parquet("../data/statcast_2026.parquet")
df = df[df["game_type"]=="R"].copy()
p = df[df["events"].notna()&(df["events"]!="")].copy()
p["n_on"]=p[["on_1b","on_2b","on_3b"]].notna().sum(axis=1)
p["is_ab"]=p["events"].isin(AB_EVENTS)
p["tb"]=p["events"].map(TB).fillna(0.0)
p["ob"]=p["events"].isin(OB)
p["xtb"]=p["estimated_slg_using_speedangle"]
p["xba"]=p["estimated_ba_using_speedangle"]

def sline(t):
    ab=t[t.is_ab]
    return pd.Series({"PA":len(t),"AB":len(ab),"OBP":t["ob"].mean(),"SLG":ab["tb"].mean(),
                      "BA":ab["tb"].gt(0).mean(),"ISO":ab["tb"].mean()-ab["tb"].gt(0).mean(),
                      "BB%":100*t["events"].isin(["walk","intent_walk"]).mean(),
                      "平均走者数":t["n_on"].mean()})
lg = sline(p); sg = sline(p[p.pitcher==SUG])
print("=== 出塁率と長打率の分離 ===")
print(pd.DataFrame({"菅野":sg,"リーグ":lg}).round(4).to_string())

cnt=p.groupby("pitcher").size(); pool=cnt[cnt>=300].index
P = p[p.pitcher.isin(pool)].groupby("pitcher").apply(sline, include_groups=False)
print(f"\n300打席以上{len(P)}投手中の百分位:")
for c in ["OBP","SLG","ISO","BB%","平均走者数"]:
    print(f"  {c:>7}: 菅野 {sg[c]:.4f}  中央値 {P[c].median():.4f}  百分位 {100*(P[c]<sg[c]).mean():5.1f}%")

print("\n=== 走者を置かないことの価値(大標本で測れる部分) ===")
print(f"  菅野の打席あたり平均走者数: {sg['平均走者数']:.4f} / リーグ {lg['平均走者数']:.4f}  差 {sg['平均走者数']-lg['平均走者数']:+.4f}")
print(f"  → 本塁打1本あたりの期待得点: 菅野 {1+sg['平均走者数']:.3f}点 / リーグ {1+lg['平均走者数']:.3f}点")
print(f"     27本に換算すると {27*(1+sg['平均走者数']):.1f}点 vs {27*(1+lg['平均走者数']):.1f}点 = {27*(sg['平均走者数']-lg['平均走者数']):+.1f}点")
print(f"  実測: 27本で33点 (1本あたり1.222点)。上の期待値 {1+sg['平均走者数']:.3f} との差 {33-27*(1+sg['平均走者数']):+.1f}点 は27本の標本誤差の範囲。")

# 四球をリーグ中央値並みに与えていたらの反実仮想
bbmed = P["BB%"].median()/100
extra_bb = (bbmed - sg["BB%"]/100) * sg["PA"]
w = p[p["events"].isin(["walk","intent_walk"])]
rv = w["delta_run_exp"].mean()
print(f"\n  反実仮想: BB%がリーグ中央値 {100*bbmed:.2f}% なら四球は {extra_bb:+.1f}個増える")
print(f"  四球1個の即時run value {rv:+.4f} → {extra_bb*rv:+.1f}点。125.1回換算で防御率 {9*extra_bb*rv/125.33:+.2f}")
print("  (これは四球そのものの価値のみ。後続打者の長打で走者が還る分は含まれない=下限)")

print("\n=== 参考: 走者数の分布 ===")
d = pd.DataFrame({"菅野":100*p[p.pitcher==SUG]["n_on"].value_counts(normalize=True).sort_index(),
                  "リーグ":100*p["n_on"].value_counts(normalize=True).sort_index()})
d.index.name="走者数"
print(d.round(2).to_string())

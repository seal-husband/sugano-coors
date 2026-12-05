"""(1) 2025年(BAL)でも同じ走者あり/なしの長打抑制が出るか
   (2) その差は「球種構成の変化」でどこまで説明できるか(分解)"""
import sys
sys.stdout.reconfigure(encoding="utf-8")
import pandas as pd, numpy as np
from pybaseball import statcast_pitcher, cache
cache.enable()
pd.set_option("display.width", 240)
SUG = 608372
AB_EVENTS = {"single","double","triple","home_run","strikeout","strikeout_double_play",
             "field_out","force_out","grounded_into_double_play","double_play","triple_play",
             "fielders_choice","fielders_choice_out","field_error","other_out"}
TB = {"single":1,"double":2,"triple":3,"home_run":4}

def prep(d):
    d = d[d["game_type"]=="R"].copy()
    p = d[d["events"].notna() & (d["events"]!="")].copy()
    p["n_on"] = p[["on_1b","on_2b","on_3b"]].notna().sum(axis=1)
    p["ron"] = np.where(p["n_on"]>0,"走者あり","走者なし")
    p["is_ab"] = p["events"].isin(AB_EVENTS)
    p["tb"] = p["events"].map(TB).fillna(0.0)
    p["hit"] = p["events"].isin(TB).astype(float)
    p["is_k"] = p["events"].isin(["strikeout","strikeout_double_play"])
    a = p[p["is_ab"] & (p["estimated_slg_using_speedangle"].notna() | p["is_k"])].copy()
    a["xtb"] = a["estimated_slg_using_speedangle"].fillna(0.0)
    a["xhit"] = a["estimated_ba_using_speedangle"].fillna(0.0)
    a["iso"] = a["tb"]-a["hit"]; a["xiso"] = a["xtb"]-a["xhit"]
    return d, a

print("="*90); print("(1) 再現性: 2025年(BAL) vs 2026年(COL)"); print("="*90)
d25 = statcast_pitcher("2025-03-01","2025-11-01",SUG)
_, a25 = prep(d25)
d26 = pd.read_parquet("../data/statcast_2026.parquet")
d26 = d26[d26["pitcher"]==SUG]
_, a26 = prep(d26)
for yr, a in [("2025 BAL", a25), ("2026 COL", a26)]:
    g = a.groupby("ron").agg(AB=("tb","size"), SLG=("tb","mean"), xSLG=("xtb","mean"),
                             ISO=("iso","mean"), xISO=("xiso","mean"))
    d = g.loc["走者あり"]-g.loc["走者なし"]
    print(f"\n{yr}")
    print(g.round(4).to_string())
    print(f"  差(あり−なし): SLG {d['SLG']:+.4f}  xSLG {d['xSLG']:+.4f}  ISO {d['ISO']:+.4f}  xISO {d['xISO']:+.4f}")

print("\n" + "="*90); print("(2) 2026年: xISO差は球種構成の変化でどこまで説明できるか"); print("="*90)
# 打席を終わらせた1球の球種で分類
a = a26.copy()
piv = a.pivot_table(index="pitch_type", columns="ron", values="xiso", aggfunc="mean")
cnt = a.pivot_table(index="pitch_type", columns="ron", values="xiso", aggfunc="size")
sh  = cnt/cnt.sum()
tab = pd.DataFrame({"n_なし":cnt["走者なし"],"n_あり":cnt["走者あり"],
                    "構成比_なし":100*sh["走者なし"],"構成比_あり":100*sh["走者あり"],
                    "xISO_なし":piv["走者なし"],"xISO_あり":piv["走者あり"]})
tab["構成比差"]=tab["構成比_あり"]-tab["構成比_なし"]
print(tab.round(3).sort_values("構成比_なし",ascending=False).to_string())

we = sh["走者なし"].fillna(0); wo = sh["走者あり"].fillna(0)
ve = piv["走者なし"].fillna(0); vo = piv["走者あり"].fillna(0)
actual_e = (we*ve).sum(); actual_o = (wo*vo).sum()
mix_only  = (wo*ve).sum()          # 構成だけ走者ありに、球種ごとの成績は走者なしのまま
within_only = (we*vo).sum()        # 構成は走者なしのまま、球種ごとの成績だけ走者ありに
print(f"\n  実際:   走者なし xISO={actual_e:.4f} → 走者あり xISO={actual_o:.4f}  (差 {actual_o-actual_e:+.4f})")
print(f"  構成の変化だけ:       {mix_only:.4f}  (寄与 {mix_only-actual_e:+.4f} = 全体の {100*(mix_only-actual_e)/(actual_o-actual_e):.0f}%)")
print(f"  球種ごとの質の変化だけ: {within_only:.4f}  (寄与 {within_only-actual_e:+.4f} = 全体の {100*(within_only-actual_e)/(actual_o-actual_e):.0f}%)")
print("\n  → 配球を変えたこと自体より、同じ球でも打球が弱くなっていることが効いている場合は後者が大きい")

# スプリットで終わった打席だけを見る
fs = a[a.pitch_type=="FS"]
print(f"\n  スプリットで終わった打席: 走者なし n={len(fs[fs.ron=='走者なし'])} xISO={fs[fs.ron=='走者なし']['xiso'].mean():.4f} / "
      f"走者あり n={len(fs[fs.ron=='走者あり'])} xISO={fs[fs.ron=='走者あり']['xiso'].mean():.4f}")

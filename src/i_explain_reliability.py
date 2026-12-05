"""分割半信頼性が何を言っているかを、順列検定で直接示す。
各投手の中で「走者あり/なし」のラベルだけをシャッフルすれば、真の効果はゼロになる。
そのときに現れる dxISO の散らばりが、実データの散らばりとどれだけ違うか。"""
import sys
sys.stdout.reconfigure(encoding="utf-8")
import pandas as pd, numpy as np
pd.set_option("display.width", 200)
rng = np.random.default_rng(42)
SUG = 608372
AB={"single","double","triple","home_run","strikeout","strikeout_double_play","field_out","force_out",
    "grounded_into_double_play","double_play","triple_play","fielders_choice","fielders_choice_out",
    "field_error","other_out"}
TB={"single":1,"double":2,"triple":3,"home_run":4}

df=pd.read_parquet("../data/statcast_2026.parquet")
df=df[df["game_type"]=="R"]
p=df[df["events"].notna()&(df["events"]!="")].copy()
p["on"]=p[["on_1b","on_2b","on_3b"]].notna().sum(axis=1)>0
p["is_ab"]=p["events"].isin(AB)
p["is_k"]=p["events"].isin(["strikeout","strikeout_double_play"])
a=p[p["is_ab"]&(p["estimated_slg_using_speedangle"].notna()|p["is_k"])].copy()
a["xiso"]=a["estimated_slg_using_speedangle"].fillna(0.0)-a["estimated_ba_using_speedangle"].fillna(0.0)

# 対象: 走者なし80AB以上・走者あり50AB以上
g = a.groupby("pitcher")
keep=[pid for pid,t in g if (~t["on"]).sum()>=80 and t["on"].sum()>=50]
a=a[a.pitcher.isin(keep)]
print(f"対象投手: {len(keep)}人  /  AB合計 {len(a):,}")

def dxiso_vec(frame, on_col):
    r=[]
    for pid,t in frame.groupby("pitcher"):
        m=on_col[t.index].values; v=t["xiso"].values
        r.append(v[m].mean()-v[~m].mean())
    return np.array(r)

real = dxiso_vec(a, a["on"])
print(f"\n【実データ】dxISO の投手間ばらつき: SD = {real.std(ddof=1):.4f}  (平均 {real.mean():+.4f})")

# 帰無: 各投手の中でラベルをシャッフル(標本サイズも各投手のxISO分布もそのまま、真の効果だけ消す)
NSIM=400
sds=[]; mins=[]; frac_extreme=[]
sug_val = -0.1179
for _ in range(NSIM):
    perm = a.groupby("pitcher")["on"].transform(lambda s: pd.Series(rng.permutation(s.values), index=s.index))
    d = dxiso_vec(a, perm.astype(bool))
    sds.append(d.std(ddof=1)); mins.append(d.min()); frac_extreme.append((d<=sug_val).mean())
sds=np.array(sds); mins=np.array(mins); frac_extreme=np.array(frac_extreme)

print(f"【真の効果ゼロの世界】同じ標本サイズでラベルだけシャッフルしたとき:")
print(f"  dxISO のSD = {sds.mean():.4f}  (95%範囲 [{np.percentile(sds,2.5):.4f}, {np.percentile(sds,97.5):.4f}])")
print(f"\n  → 実データのSD {real.std(ddof=1):.4f} は、偶然だけで出るSD {sds.mean():.4f} と "
      f"{'ほぼ同じ' if abs(real.std(ddof=1)-sds.mean())<0.005 else '異なる'}")
tv = real.var(ddof=1)-sds.mean()**2
print(f"  投手間の『真の』分散 = 実測分散 − 誤差分散 = {real.var(ddof=1):.5f} − {sds.mean()**2:.5f} = {tv:+.5f}")
print(f"  → 真のSD = {np.sqrt(max(tv,0)):.4f}  (負なら真のばらつきは検出できないという意味)")

print(f"\n【菅野の位置づけ】dxISO = {sug_val:+.4f}")
print(f"  真の効果がゼロの世界でも、{len(keep)}人中 平均 {100*frac_extreme.mean():.1f}% "
      f"= {len(keep)*frac_extreme.mean():.1f}人 がこれ以上に極端な値を出す")
print(f"  そして『最も極端な投手』の値は平均 {mins.mean():+.4f} (95%範囲 [{np.percentile(mins,2.5):+.4f}, {np.percentile(mins,97.5):+.4f}])")
print(f"  → 菅野の {sug_val:+.4f} は、偶然だけの世界で予想される最極端値 {mins.mean():+.4f} より{'穏やか' if sug_val>mins.mean() else '極端'}")
print(f"  偶然の世界で最極端値が菅野以下になる確率 = {100*(mins<=sug_val).mean():.0f}%")

# 較正: BB%で同じことをやると?
print("\n" + "="*80)
print("【較正】同じ手続きを『技能』であるBB%に当てると何が起きるか")
print("="*80)
pp = p[p.pitcher.isin(keep)].copy()
pp["bb"]=pp["events"].isin(["walk","intent_walk"]).astype(float)
real_bb = pp.groupby("pitcher")["bb"].mean().values
print(f"  実データ BB% の投手間SD = {real_bb.std(ddof=1):.4f}")
sim=[]
for _ in range(200):
    x = pp.groupby("pitcher")["bb"].apply(lambda s: rng.choice(pp["bb"].values, len(s)).mean())
    sim.append(x.values.std(ddof=1))
print(f"  真の差がゼロなら(全投手同じ確率で四球を出すなら) SD = {np.mean(sim):.4f}")
print(f"  → 実測SDは誤差SDの {real_bb.std(ddof=1)/np.mean(sim):.1f}倍。これが『技能が存在する』ということ。")
print(f"  dxISO の同じ比は {real.std(ddof=1)/sds.mean():.2f}倍。")

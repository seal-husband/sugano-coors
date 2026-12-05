"""Statcast全期間(2015-2026, 12季)を使えば投手間の真のSD τ を検出できるか。
鍵は『シーズンを標本数として足す』のではなく『投手ごとに全キャリアを合算して誤差分散を下げる』こと。"""
import sys
sys.stdout.reconfigure(encoding="utf-8")
import numpy as np, pandas as pd
rng=np.random.default_rng(11)

# 2026年の実測から: 1打席あたり xISO の分散
AB={"single","double","triple","home_run","strikeout","strikeout_double_play","field_out","force_out",
    "grounded_into_double_play","double_play","triple_play","fielders_choice","fielders_choice_out","field_error","other_out"}
df=pd.read_parquet("../data/statcast_2026.parquet")
df=df[df["game_type"]=="R"]
p=df[df["events"].notna()&(df["events"]!="")].copy()
p["on"]=p[["on_1b","on_2b","on_3b"]].notna().sum(axis=1)>0
p["is_ab"]=p["events"].isin(AB); p["is_k"]=p["events"].isin(["strikeout","strikeout_double_play"])
a=p[p["is_ab"]&(p["estimated_slg_using_speedangle"].notna()|p["is_k"])].copy()
a["xiso"]=a["estimated_slg_using_speedangle"].fillna(0.0)-a["estimated_ba_using_speedangle"].fillna(0.0)
V=a["xiso"].var(ddof=1)
print(f"1打席あたり xISO の分散 = {V:.4f} (SD {np.sqrt(V):.4f})")

# 1季あたりの打席数分布(実測)
cnt=a.groupby(["pitcher", a["on"]]).size().unstack(fill_value=0)
cnt.columns=["e","o"]; cnt=cnt[(cnt.e>=80)&(cnt.o>=50)]
print(f"2026年の該当投手 {len(cnt)}人 / 1季あたり中央値 走者なし{cnt.e.median():.0f}AB・走者あり{cnt.o.median():.0f}AB")

def simulate(P, mean_seasons, tau, nsim=600):
    """P人の投手、平均mean_seasons季のキャリア。真のSD=tau。τ²>0 を95%で検出できる割合を返す"""
    hits=0
    for _ in range(nsim):
        seasons=np.maximum(1, rng.geometric(1/mean_seasons, P))
        idx=rng.integers(0,len(cnt),P)
        ne=cnt.e.values[idx]*seasons; no=cnt.o.values[idx]*seasons
        err_var=V*(1/ne+1/no)
        true=rng.normal(0,tau,P)
        obs=true+rng.normal(0,np.sqrt(err_var))
        tau2=obs.var(ddof=1)-err_var.mean()
        se=obs.var(ddof=1)*np.sqrt(2/(P-1))
        if tau2 > 1.96*se: hits+=1
    return hits/nsim

print("\n" + "="*84)
print("τ²>0 を検出できる確率(検出力)。行=真のSD、列=投手数×平均キャリア年数")
print("="*84)
scen=[(400,8,"400人×平均8季"),(800,6,"800人×平均6季"),(1500,5,"1500人×平均5季"),(2500,4,"2500人×平均4季")]
print(f"  {'真のSD τ':>10} " + " ".join(f"{lab:>16}" for _,_,lab in scen))
for tau in [0.0081, 0.010, 0.015, 0.020, 0.030]:
    row=[simulate(P,T,tau) for P,T,_ in scen]
    mark = " ← 現在の点推定" if tau==0.0081 else ""
    print(f"  {tau:>10.4f} " + " ".join(f"{100*r:>15.0f}%" for r in row) + mark)

print("\n" + "="*84)
print("仮にτが確定したとして、菅野個人の縮小係数はどうなるか(1季 / キャリア3季)")
print("="*84)
SE1=0.0481; OBS=-0.1179
print(f"  {'真のSD τ':>10} {'k(1季)':>10} {'推定値':>10} {'k(3季)':>10} {'推定値':>10}")
for tau in [0.0081, 0.010, 0.015, 0.020, 0.030, 0.050]:
    k1=tau**2/(tau**2+SE1**2); k3=tau**2/(tau**2+SE1**2/3)
    print(f"  {tau:>10.4f} {k1:>10.3f} {k1*OBS:>10.4f} {k3:>10.3f} {k3*OBS:>10.4f}")

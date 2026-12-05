"""仮説2の機構を直接検証する。
pfx_z は Magnus 成分だけなので、『重力による落差は球場によらない』かどうかは pfx_z では分からない。
薄い空気は抗力も減らす → 飛行時間が短くなる → 重力落差も減る。
軌道パラメータ(vy0, ay, vz0, az)から飛行時間と落差を分解して確かめる。"""
import sys
sys.stdout.reconfigure(encoding="utf-8")
import pandas as pd, numpy as np
from scipy import stats
pd.set_option("display.width", 240)
G = 32.174  # ft/s^2
Y_PLATE = 17/12.0   # 本塁前縁
Y0 = 50.0           # 計測開始点

df = pd.read_parquet("../data/statcast_2026.parquet")
df = df[(df["game_type"]=="R")].copy()
need=["vy0","ay","vz0","az","release_pos_z","plate_z","pfx_z","release_speed","pitch_type"]
df = df.dropna(subset=need)
df["coors"] = df["home_team"].eq("COL")

# 飛行時間: 0.5*ay*t^2 + vy0*t + (Y0-Y_PLATE) = 0
disc = df["vy0"]**2 - 2*df["ay"]*(Y0-Y_PLATE)
df = df[disc>0]
df["t"] = (-df["vy0"] - np.sqrt(df["vy0"]**2 - 2*df["ay"]*(Y0-Y_PLATE)))/df["ay"]
df = df[df["t"].between(0.30, 0.60)]

# 落差の分解 (すべて inch)
df["総落差"]      = (df["release_pos_z"] - df["plate_z"])*12
df["初速由来"]    = -(df["vz0"]*df["t"])*12                 # vz0>0 なら上向き=落差を減らす
df["重力落差"]    = (0.5*G*df["t"]**2)*12
df["空気の揚力"]  = (0.5*(df["az"]+G)*df["t"]**2)*12        # 正=浮き上がらせる向き
df["pfx_z_in"]    = df["pfx_z"]*12

print(f"対象 {len(df):,}球 (Coors {df.coors.sum():,})")
print("検算: 総落差 ≈ 初速由来 + 重力落差 − 空気の揚力 …残差 = "
      f"{(df['総落差']-(df['初速由来']+df['重力落差']-df['空気の揚力'])).abs().mean():.3f} inch\n")

def cmp(sub, label):
    a,b = sub[sub.coors], sub[~sub.coors]
    if len(a)<40 or len(b)<40: return None
    r={"球種":label,"n_COL":len(a),"n_他":len(b)}
    for c,nm in [("t","飛行時間(ms)"),("重力落差","重力落差"),("空気の揚力","空気の揚力"),
                 ("総落差","総落差"),("pfx_z_in","pfx_z"),("release_speed","球速")]:
        va,vb = a[c].mean(), b[c].mean()
        if c=="t": va,vb = va*1000, vb*1000
        r[nm]=va-vb
        r[nm+"_他"]=vb
    r["p_重力"]=stats.ttest_ind(a["重力落差"],b["重力落差"],equal_var=False).pvalue
    return r

print("="*112)
print("【菅野】球種別: クアーズ − 他球場 (inch、正=クアーズの方が大きい)")
print("="*112)
s=df[df.pitcher==608372]
rows=[cmp(s[s.pitch_type==pt], pt) for pt in ["FF","SI","FC","FS","ST","SL","CU"]]
r=pd.DataFrame([x for x in rows if x])
print(r[["球種","n_COL","n_他","飛行時間(ms)","重力落差_他","重力落差","空気の揚力_他","空気の揚力","総落差_他","総落差","p_重力"]].round(3).to_string(index=False))

print("\n" + "="*112)
print("【リーグ全体】球種別: クアーズ − 他球場")
print("="*112)
rows=[cmp(df[df.pitch_type==pt], pt) for pt in ["FF","SI","FC","FS","CH","ST","SL","CU"]]
r2=pd.DataFrame([x for x in rows if x])
print(r2[["球種","n_COL","n_他","飛行時間(ms)","重力落差_他","重力落差","空気の揚力_他","空気の揚力","総落差_他","総落差"]].round(3).to_string(index=False))

print("\n【要点】重力落差の列が負なら、『重力成分は球場によらない』という前提が崩れる。")
print("       空気が薄い→抗力が減る→飛行時間が短い→重力が働く時間も短い。")

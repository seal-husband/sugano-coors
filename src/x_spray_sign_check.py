"""spray angleの符号規約を、確実な事実(左打者の引っ張りは一塁線側=右翼)で検証する。
左投手中村(左打者相手のサンプルではなく)ではなく、確実な基準として
『右打者の内野安打の多くは一塁線側(引っ張りは三塁線側)』などの一般known-factでなく、
最も確実な方法: 実際のホームランの着弾方向(hc_x)と、打者の利き手を突き合わせる。
右打者の本塁打は左翼(3塁側)に偏り、左打者は右翼(1塁側)に偏るのがMLBの基本傾向。"""
import sys
sys.stdout.reconfigure(encoding="utf-8")
import pandas as pd, numpy as np
df=pd.read_parquet("../data/statcast_2026.parquet")
df=df[(df.game_type=="R")&(df.events=="home_run")&df.hc_x.notna()&df.hc_y.notna()].copy()
df["spray"]=np.degrees(np.arctan2(df.hc_x-125.42, 198.27-df.hc_y))
print(f"本塁打 n={len(df)}")
print(f"右打者の平均spray角度 = {df[df.stand=='R']['spray'].mean():+.2f}  (負なら左翼寄り=正しい)")
print(f"左打者の平均spray角度 = {df[df.stand=='L']['spray'].mean():+.2f}  (正なら右翼寄り=正しい)")
print(f"\n右打者 spray中央値={df[df.stand=='R']['spray'].median():+.2f}  左打者 spray中央値={df[df.stand=='L']['spray'].median():+.2f}")

# 生の hc_x の分布でも確認 (一般に一塁側 hc_x は大きい値のはず? を確認)
print(f"\n右打者HRのhc_x平均={df[df.stand=='R']['hc_x'].mean():.1f}  左打者HRのhc_x平均={df[df.stand=='L']['hc_x'].mean():.1f}")
print("(もし右打者の方がhc_xが小さいなら、hc_x増加方向=一塁側(右翼)で規約通り)")

"""ベテラン(年齢・MLB経験年数)がxERA上回り現象と関係するか。
ERA水準を統制した上で、年齢/経験年数がratioを追加的に説明するかを検定する。"""
import sys
sys.stdout.reconfigure(encoding="utf-8")
import pandas as pd, numpy as np
from scipy import stats
from pybaseball import chadwick_register, cache
cache.enable()
pd.set_option("display.width", 240)

df = pd.read_parquet("../data/era_xera_panel.parquet")
df = df[df.pa>=150].copy()
df["ratio"] = df.xera/df.era - 1

reg = chadwick_register()
print("chadwick_registerの列:", reg.columns.tolist())

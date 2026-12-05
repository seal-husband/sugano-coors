import sys
sys.stdout.reconfigure(encoding="utf-8")
import pandas as pd, numpy as np
SUG=608372
def load(p,yr):
    d=pd.read_parquet(p); d=d[d["game_type"]=="R"].copy(); d["year"]=yr
    d["coors"]=d["home_team"].eq("COL")
    return d
raw=pd.concat([load("../data/statcast_2025.parquet",2025),
               load("../data/statcast_2026.parquet",2026)], ignore_index=True)
bb=raw[raw.bb_type.notna()].copy()

# リーグ平均GB%(全打球)
lg_gb = 100*bb.bb_type.eq("ground_ball").mean()
print(f"リーグ平均GB%(2025-2026、全打球): {lg_gb:.1f}%")

# 菅野: アウェイ(=クアーズ以外)でのGB%(パーク中立に近い環境)
s26 = bb[(bb.pitcher==SUG)&(bb.year==2026)]
away = s26[~s26.coors]
print(f"\n菅野 2026年アウェイ(パーク中立)GB%: {100*away.bb_type.eq('ground_ball').mean():.1f}%  (n={len(away)})")

# 全投手のアウェイGB%分布の中での菅野の位置(2026年、home_team別に投手ごとaway打球集計)
pit_away = bb[(bb.year==2026)]
pit_away_g = pit_away[~pit_away.coors] if False else None
# 投手ごとの"ホーム球場以外"は個別チームでホーム球場が違うので、単純化のため
# 2026年の全打球のうち、各投手の"最頻出球場以外"での成績、ではなく
# シンプルにMLB全体のGB%分布(投手ごと)と比較する
g = bb[bb.year==2026].groupby("pitcher").agg(n=("bb_type","size"), gb=("bb_type", lambda s:(s=="ground_ball").mean()))
g = g[g.n>=100]
sug_away_gb = away.bb_type.eq("ground_ball").mean()
print(f"\n2026年、打球100以上の投手{len(g)}人の中で、菅野のアウェイGB%({100*sug_away_gb:.1f}%)の位置: "
      f"百分位 {100*(g.gb<sug_away_gb).mean():.1f}%  (リーグ中央値 {100*g.gb.median():.1f}%)")

# HR/FB%とHR%(アウェイ限定、パーク中立)
fb_away = away[away.bb_type=="fly_ball"]
print(f"\n菅野アウェイ: フライ{len(fb_away)}球中HR={fb_away.events.eq('home_run').sum()}  "
      f"HR/FB%={100*fb_away.events.eq('home_run').mean():.1f}%")

pa=raw[(raw.pitcher==SUG)&(raw.year==2026)]
pa_events=pa[pa.events.notna()&(pa.events!="")]
pa_away=pa_events[~pa_events.coors]
print(f"菅野アウェイ: 打席{len(pa_away)}中HR={pa_away.events.eq('home_run').sum()}  "
      f"HR%={100*pa_away.events.eq('home_run').mean():.2f}%")

# リーグの投手HR%分布との比較(2026年、300打席以上)
pa_all=raw[(raw.year==2026)&raw.events.notna()&(raw.events!="")]
ghr = pa_all.groupby("pitcher").agg(n=("events","size"), hr=("events", lambda s:(s=="home_run").mean()))
ghr=ghr[ghr.n>=300]
print(f"\n300打席以上{len(ghr)}投手中、菅野アウェイHR%({100*pa_away.events.eq('home_run').mean():.2f}%)の位置: "
      f"百分位 {100*(ghr.hr<pa_away.events.eq('home_run').mean()).mean():.1f}%  (中央値 {100*ghr.hr.median():.2f}%)")

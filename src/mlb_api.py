import sys, json, urllib.request
sys.stdout.reconfigure(encoding="utf-8")

def get(url):
    req = urllib.request.Request(url, headers={"User-Agent":"Mozilla/5.0"})
    return json.load(urllib.request.urlopen(req, timeout=60))

PID = 608372
d = get(f"https://statsapi.mlb.com/api/v1/people/{PID}/stats?stats=season&season=2026&group=pitching&gameType=R")
st = d["stats"][0]["splits"][0]["stat"]
print("=== Sugano 2026 season (MLB StatsAPI) ===")
for k in ["gamesPlayed","gamesStarted","inningsPitched","wins","losses","era","whip","strikeOuts","baseOnBalls","hitByPitch","homeRuns","hits","runs","earnedRuns","battersFaced","strikeoutsPer9Inn","walksPer9Inn","homeRunsPer9","avg","obp","slg","ops","groundOutsToAirouts","winPercentage"]:
    if k in st: print(f"  {k:>22}: {st[k]}")

print("\n=== home/away split ===")
d2 = get(f"https://statsapi.mlb.com/api/v1/people/{PID}/stats?stats=homeAndAway&season=2026&group=pitching&gameType=R")
for sp in d2["stats"][0]["splits"]:
    s = sp["stat"]
    print(f"  {sp.get('isHome') and 'HOME(Coors)' or 'AWAY':>12}: G={s['gamesPlayed']} IP={s['inningsPitched']} ERA={s['era']} W-L={s['wins']}-{s['losses']} H={s['hits']} HR={s['homeRuns']} BB={s['baseOnBalls']} K={s['strikeOuts']} OPS={s.get('ops')} AVG={s.get('avg')}")

print("\n=== league pitching totals 2026 (for context) ===")
for lg,name in [(103,"AL"),(104,"NL")]:
    dl = get(f"https://statsapi.mlb.com/api/v1/teams/stats?stats=season&season=2026&group=pitching&sportId=1&leagueId={lg}")
    s = dl["stats"][0]["splits"][0]["stat"]
    print(f"  {name}: ERA={s['era']} IP={s['inningsPitched']}")

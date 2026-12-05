import sys, json, urllib.request
sys.stdout.reconfigure(encoding="utf-8")
def get(u): return json.load(urllib.request.urlopen(urllib.request.Request(u, headers={"User-Agent":"Mozilla/5.0"}), timeout=60))
d = get("https://statsapi.mlb.com/api/v1/people/608372/stats?stats=gameLog&season=2026&group=pitching&gameType=R")
for sp in d["stats"][0]["splits"]:
    st=sp["stat"]
    print(sp["date"], sp.get("isHome"), "IP="+str(st.get("inningsPitched")), "ER="+str(st.get("earnedRuns")), "H="+str(st.get("hits")), "vs", sp.get("opponent",{}).get("name"))

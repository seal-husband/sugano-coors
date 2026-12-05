import sys, json, urllib.request
sys.stdout.reconfigure(encoding="utf-8")
def get(u):
    return json.load(urllib.request.urlopen(urllib.request.Request(u, headers={"User-Agent":"Mozilla/5.0"}), timeout=60))

d = get("https://statsapi.mlb.com/api/v1/teams/stats?stats=season&season=2026&group=pitching&sportId=1&limit=40")
sp = d["stats"][0]["splits"]
print("teams:", len(sp))
tot_er=tot_ip=0
rows=[]
for s in sp:
    st=s["stat"]; nm=s.get("team",{}).get("abbreviation") or s.get("team",{}).get("name")
    ip=float(st["inningsPitched"].split(".")[0])+float(st["inningsPitched"].split(".")[1])/3 if "." in str(st["inningsPitched"]) else float(st["inningsPitched"])
    rows.append((nm, st["era"], st["inningsPitched"], st["homeRuns"]))
    tot_er+=int(st["earnedRuns"]); tot_ip+=ip
rows.sort(key=lambda r: float(r[1]))
for r in rows: print(f"  {str(r[0]):>5}  ERA={r[1]:>5}  IP={r[2]:>7}  HR={r[3]}")
print(f"\nLEAGUE ERA = {tot_er*9/tot_ip:.3f}  (ER={tot_er}, IP={tot_ip:.1f})")

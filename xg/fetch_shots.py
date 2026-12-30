"""Download StatsBomb open-data events and keep only what Episode 1 needs.

Outputs (data/):
  shots.parquet   one row per shot, with the assisting pass joined on
  feet.parquet    per-player left/right foot pass counts (to infer preferred foot)
"""
import json
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd
import requests

BASE = "https://raw.githubusercontent.com/statsbomb/open-data/master/data"
SEASONS = [(2, 27), (11, 27), (12, 27), (9, 27), (7, 27), (16, 27),  # big 5 + UCL 2015/16
           (43, 3), (43, 106), (55, 43), (55, 282), (223, 282)]      # WC 18/22, Euro 20/24, Copa 24
OUT = Path(__file__).resolve().parent.parent / "data"
CACHE = OUT / "events"


def get(url):
    r = requests.get(url, timeout=60)
    r.raise_for_status()
    return r.json()


def events(match_id):
    f = CACHE / f"{match_id}.json"
    if f.exists():
        return json.loads(f.read_text())
    ev = get(f"{BASE}/events/{match_id}.json")
    f.write_text(json.dumps(ev))
    return ev


def extract(match):
    mid = match["match_id"]
    ev = events(mid)
    by_id = {e["id"]: e for e in ev}
    shots, feet = [], Counter()
    for e in ev:
        t = e["type"]["name"]
        if t == "Pass" and "body_part" in e["pass"]:
            bp = e["pass"]["body_part"]["name"]
            if bp in ("Left Foot", "Right Foot"):
                feet[(e["player"]["id"], e["player"]["name"], bp)] += 1
        if t != "Shot":
            continue
        s = e["shot"]
        end = s.get("end_location", [None, None, None]) + [None]
        gk = next((p["location"] for p in s.get("freeze_frame", [])
                   if p["position"]["name"] == "Goalkeeper" and not p["teammate"]), [None, None])
        row = dict(
            match_id=mid, competition=match["competition"]["competition_name"],
            season=match["season"]["season_name"], id=e["id"], index=e["index"],
            period=e["period"], minute=e["minute"], second=e["second"], timestamp=e["timestamp"],
            possession=e["possession"], team=e["team"]["name"],
            player_id=e["player"]["id"], player=e["player"]["name"],
            position=e.get("position", {}).get("name"),
            x=e["location"][0], y=e["location"][1],
            end_x=end[0], end_y=end[1], end_z=end[2],
            outcome=s["outcome"]["name"], body_part=s["body_part"]["name"],
            technique=s["technique"]["name"], shot_type=s["type"]["name"],
            first_time=s.get("first_time", False), under_pressure=e.get("under_pressure", False),
            play_pattern=e["play_pattern"]["name"], sb_xg=s.get("statsbomb_xg"),
            gk_x=gk[0], gk_y=gk[1], n_freeze=len(s.get("freeze_frame", [])),
        )
        kp = by_id.get(s.get("key_pass_id"))
        if kp:
            p = kp["pass"]
            row.update(
                kp_player=kp["player"]["name"], kp_x=kp["location"][0], kp_y=kp["location"][1],
                kp_length=p.get("length"), kp_height=p.get("height", {}).get("name"),
                kp_cross=p.get("cross", False), kp_through=p.get("through_ball", False),
                kp_cutback=p.get("cut_back", False),
            )
        shots.append(row)
    return shots, feet


def main():
    CACHE.mkdir(parents=True, exist_ok=True)
    matches = [m for c, s in SEASONS for m in get(f"{BASE}/matches/{c}/{s}.json")]
    print(f"{len(matches)} matches")
    shots, feet = [], Counter()
    with ThreadPoolExecutor(16) as pool:
        for i, (sh, ft) in enumerate(pool.map(extract, matches), 1):
            shots += sh
            feet.update(ft)
            if i % 200 == 0:
                print(i, len(shots), flush=True)
    pd.DataFrame(shots).to_parquet(OUT / "shots.parquet")
    pd.DataFrame([(pid, name, bp, n) for (pid, name, bp), n in feet.items()],
                 columns=["player_id", "player", "foot", "passes"]).to_parquet(OUT / "feet.parquet")
    print(f"done: {len(shots)} shots")


if __name__ == "__main__":
    main()

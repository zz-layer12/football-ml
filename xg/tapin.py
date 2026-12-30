"""Limitation 3: how hard is the pass that sets up a tap-in, vs. shooting from where the passer stood?"""
from xg import ROOT
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

shots = pd.read_parquet(ROOT / "data/shots_ep01.parquet")
np_ = shots[shots.shot_type != "Penalty"]
xg = LogisticRegression(max_iter=1000).fit(np_[["dist", "angle", "header"]], np_.goal)


def feats(x, y):
    d = np.hypot(120 - x, 40 - y)
    a = np.arctan2(7.32 * (120 - x), (120 - x) ** 2 + (y - 40) ** 2 - 3.66 ** 2)
    return pd.DataFrame({"dist": d, "angle": np.where(a < 0, a + np.pi, a), "header": 0})


rows = []
for f in (ROOT / "data/events").glob("*.json"):
    for e in json.loads(f.read_text()):
        if e["type"]["name"] != "Pass" or e["play_pattern"]["name"] != "Regular Play":
            continue
        p = e["pass"]
        if "type" in p:  # corners, free kicks, throw-ins...
            continue
        ex, ey = p["end_location"]
        if ex >= 114 and 30 <= ey <= 50 and e["location"][0] >= 90:  # aimed into the 6-yard box
            rows.append(dict(x=e["location"][0], y=e["location"][1], ok="outcome" not in p,
                             player=e["player"]["name"], cross=p.get("cross", False),
                             cutback=p.get("cut_back", False), height=p["height"]["name"]))
p = pd.DataFrame(rows)
p["shot_xg_from_here"] = xg.predict_proba(feats(p.x, p.y))[:, 1]
print(f"open-play passes aimed into the 6-yard box: {len(p)}, completed {p.ok.mean():.3f}")
print(f"xG of shooting from the passer's spot instead: {p.shot_xg_from_here.mean():.3f}")
p["kind"] = np.select([p.cutback, p.height == "Ground Pass"], ["cutback", "ground pass"], "lofted/cross")
print(p.groupby("kind").agg(n=("ok", "size"), completed=("ok", "mean"), xg_here=("shot_xg_from_here", "mean")).round(3))
kdb = p[p.player == "Kevin De Bruyne"]
print(f"De Bruyne: {len(kdb)} attempts, completed {kdb.ok.mean():.3f}")

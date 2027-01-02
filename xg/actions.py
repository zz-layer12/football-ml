"""EP02 action table: every open-play pass, carry, dribble and shot in the cached StatsBomb matches,
with the player, team, possession and outcome, plus pressing events (pressures, recoveries, turnovers).
Where a 360 freeze frame exists, `bypassed` counts the outfield opponents the action took the ball past.

    uv run python -m xg.actions    -> data/actions.parquet, data/press.parquet
"""
import json
from concurrent.futures import ProcessPoolExecutor

import pandas as pd

from xg import ROOT

EV, F360 = ROOT / "data/events", ROOT / "data/360"
LOSS = {"Dispossessed", "Miscontrol"}          # the carrier loses the ball without a pass


def frames(mid):
    f = F360 / f"{mid}.json"
    if not f.exists():
        return {}, {}
    raw = json.loads(f.read_text())
    return ({fr["event_uuid"]: fr["freeze_frame"] for fr in raw},
            {fr["event_uuid"]: fr.get("visible_area") for fr in raw})


def clip_area(poly, x0):
    """Area of the part of a polygon (flat [x1, y1, x2, y2, ...]) with x > x0 (Sutherland-Hodgman, one edge)."""
    pts = list(zip(poly[0::2], poly[1::2]))
    out = []
    for i in range(len(pts)):
        (ax, ay), (bx, by) = pts[i - 1], pts[i]
        ain, bin_ = ax > x0, bx > x0
        if ain != bin_:
            t = (x0 - ax) / (bx - ax)
            out.append((x0, ay + t * (by - ay)))
        if bin_:
            out.append((bx, by))
    return abs(sum(out[i - 1][0] * out[i][1] - out[i][0] * out[i - 1][1] for i in range(len(out)))) / 2 if len(out) > 2 else 0.0


def shot_cone(ff, x, y):
    """Outfield opponents inside the triangle ball - left post - right post; keeper's distance from goal."""
    n, kd = 0, None
    for p in ff:
        if p["teammate"]:
            continue
        px, py = p["location"]
        if p.get("keeper"):
            kd = ((120 - px) ** 2 + (40 - py) ** 2) ** .5
            continue
        if px <= x:
            continue
        t = (px - x) / max(120 - x, 1e-6)
        if t <= 1 and y + t * (36 - y) <= py <= y + t * (44 - y):
            n += 1
    return n, kd


def bypassed(ff, x0, x1):
    """Outfield opponents in the frame whose x lies between where the ball started and ended."""
    if ff is None or x1 <= x0:
        return None if ff is None else 0
    return sum(1 for p in ff if not p["teammate"] and not p.get("keeper")
               and x0 < p["location"][0] < x1)


def ahead(ff, x0):
    """Outfield opponents visible in the frame who are nearer their own goal than the ball."""
    if ff is None:
        return None
    return sum(1 for p in ff if not p["teammate"] and not p.get("keeper") and p["location"][0] > x0)


def one(path):
    mid = int(path.stem)
    ev = json.loads(path.read_text())
    ff, vis = frames(mid)
    score = {}
    acts, press = [], []
    for e in ev:
        k = e["type"]["name"]
        base = dict(match_id=mid, id=e["id"], idx=e["index"], period=e["period"],
                    t=e["minute"] * 60 + e["second"], poss=e["possession"],
                    team=e["team"]["name"], player=e.get("player", {}).get("name"),
                    pattern=e["play_pattern"]["name"], under_pressure=bool(e.get("under_pressure")))
        loc = e.get("location")
        tm = e["team"]["name"]
        base["gd"] = score.get(tm, 0) - sum(v for t_, v in score.items() if t_ != tm)
        if k == "Shot" and e["shot"]["outcome"]["name"] == "Goal":
            score[tm] = score.get(tm, 0) + 1
        if k == "Own Goal For":
            score[tm] = score.get(tm, 0) + 1
        if k == "Ball Receipt*" and loc:
            acts.append(dict(base, kind="receipt", x=loc[0], y=loc[1], end_x=loc[0], end_y=loc[1],
                             ok="ball_receipt" not in e, bypassed=None, set_piece=False))
            continue
        if k in ("Pressure", "Ball Recovery", "Interception", "Duel", "Block") and loc:
            press.append(dict(base, kind=k, x=loc[0], y=loc[1],
                              counterpress=bool(e.get("counterpress")),
                              ok=not (k == "Ball Recovery" and e.get("ball_recovery", {}).get("recovery_failure"))
                              and not (k == "Interception" and e["interception"]["outcome"]["name"] in ("Lost", "Lost In Play", "Lost Out"))))
        if k in LOSS and loc:
            acts.append(dict(base, kind="loss", x=loc[0], y=loc[1], end_x=loc[0], end_y=loc[1], ok=False,
                             bypassed=None, set_piece=False))
            continue
        if k not in ("Pass", "Carry", "Shot", "Dribble") or not loc:
            continue
        x, y = loc[:2]
        if k == "Shot":
            sff = [dict(teammate=p_["teammate"], keeper=p_["position"]["name"] == "Goalkeeper", location=p_["location"])
                   for p_ in e["shot"].get("freeze_frame", [])]
            cs, ks = shot_cone(sff, x, y) if sff else (None, None)
            acts.append(dict(base, kind="shot", x=x, y=y, end_x=None, end_y=None, cone_s=cs, kd_s=ks,
                             ok=e["shot"]["outcome"]["name"] == "Goal", xg=e["shot"].get("statsbomb_xg"),
                             bypassed=None, set_piece=e["shot"]["type"]["name"] != "Open Play"))
            continue
        if k == "Dribble":
            acts.append(dict(base, kind="dribble", x=x, y=y, end_x=x, end_y=y,
                             ok=e["dribble"]["outcome"]["name"] == "Complete", bypassed=None, set_piece=False))
            continue
        p = e["pass"] if k == "Pass" else e["carry"]
        ex, ey = p["end_location"][:2]
        ok = ("outcome" not in p) if k == "Pass" else True
        sp = k == "Pass" and "type" in p and p["type"]["name"] not in ("Recovery", "Interception")
        acts.append(dict(base, kind=k.lower(), x=x, y=y, end_x=ex, end_y=ey, ok=ok, set_piece=sp,
                         through=bool(p.get("through_ball")) if k == "Pass" else False,
                         recipient=p.get("recipient", {}).get("name") if k == "Pass" else None,
                         bypassed=bypassed(ff.get(e["id"]), x, ex) if ff else None))
    for d in acts:
        f = ff.get(d["id"]) if ff else None
        d["ahead"] = ahead(f, d["x"]) if ff else None
        d["n_opp"] = None if f is None else sum(1 for p in f if not p["teammate"])
        d["cone"], d["kd"] = shot_cone(f, d["x"], d["y"]) if f is not None else (None, None)
        va = vis.get(d["id"]) if ff else None
        d["vis_ahead"] = clip_area(va, d["x"]) / max((120 - d["x"]) * 80, 1) if va else None
        d["near"] = None if f is None else sum(1 for p in f if not p["teammate"] and not p.get("actor")
                                              and ((p["location"][0] - d["x"]) ** 2 + (p["location"][1] - d["y"]) ** 2) ** .5 < 5)
    return pd.DataFrame(acts), pd.DataFrame(press), minutes(ev, mid)


def minutes(ev, mid):
    """Minutes on the pitch per player: starters from 0, substitutes from when they came on."""
    end = max(e["minute"] * 60 + e["second"] for e in ev) / 60
    on, off = {}, {}
    for e in ev:
        k = e["type"]["name"]
        t = (e["minute"] * 60 + e["second"]) / 60
        if k == "Starting XI":
            for p in e["tactics"]["lineup"]:
                on[(e["team"]["name"], p["player"]["name"], p["position"]["name"])] = 0.0
        elif k == "Substitution":
            out = e["player"]["name"]
            for key in list(on):
                if key[1] == out and key not in off:
                    off[key] = t
            on[(e["team"]["name"], e["substitution"]["replacement"]["name"], "Substitute")] = t
        elif k in ("Bad Behaviour", "Foul Committed") and "card" in str(e.get(k.lower().replace(" ", "_"), "")) \
                and "Red" in str(e.get(k.lower().replace(" ", "_"), {}).get("card", "")):
            for key in list(on):
                if key[1] == e["player"]["name"] and key not in off:
                    off[key] = t
    return pd.DataFrame([dict(match_id=mid, team=k[0], player=k[1], position=k[2],
                              minutes=off.get(k, end) - t0) for k, t0 in on.items()])


def main():
    files = sorted(EV.glob("*.json"))
    with ProcessPoolExecutor(8) as ex:
        out = list(ex.map(one, files, chunksize=10))
    a = pd.concat([o[0] for o in out], ignore_index=True)
    p = pd.concat([o[1] for o in out], ignore_index=True)
    pd.concat([o[2] for o in out], ignore_index=True).to_parquet(ROOT / "data/minutes.parquet")
    a.to_parquet(ROOT / "data/actions.parquet")
    p.to_parquet(ROOT / "data/press.parquet")
    print(len(a), "actions in", a.match_id.nunique(), "matches;", a.bypassed.notna().sum(), "with 360;",
          len(p), "pressing events")


if __name__ == "__main__":
    main()

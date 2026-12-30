"""Data the episode graphics draw from. Everything here is cached per process."""
import json
from functools import cache

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from xg import ROOT

GOAL_X, GOAL_Y, HALF_W = 120, 40, 3.66

ARG_KSA = 3857300        # WC 2022, Argentina 1-2 Saudi Arabia
ARG_CRO = 3869519        # WC 2022 semi-final, Argentina 3-0 Croatia
BRA_SRB = 3857258        # WC 2022, Brazil 2-0 Serbia
NICE_MON = 3829416       # Ligue 1 2015/16 matchday 1, Nice 1-2 Monaco


def feats(x, y, header=0):
    x, y = np.asarray(x, float), np.asarray(y, float)
    d = np.hypot(GOAL_X - x, GOAL_Y - y)
    a = np.arctan2(HALF_W * 2 * (GOAL_X - x), (GOAL_X - x) ** 2 + (y - GOAL_Y) ** 2 - HALF_W ** 2)
    return pd.DataFrame({"dist": d, "angle": np.where(a < 0, a + np.pi, a),
                         "header": np.broadcast_to(header, d.shape)})


@cache
def shots():
    return pd.read_parquet(ROOT / "data/shots_ep01.parquet")


@cache
def xg_model():
    s = shots()
    s = s[s.shot_type != "Penalty"]
    return LogisticRegression(max_iter=1000).fit(s[["dist", "angle", "header"]], s.goal)


def model_xg(x, y, header=0):
    return xg_model().predict_proba(feats(x, y, header))[:, 1]


@cache
def events(match_id):
    return json.loads((ROOT / f"data/events/{match_id}.json").read_text())


def event(match_id, team, minute, player="", kind="Shot", nth=0):
    """nth event of `kind` by `team` at the 0-based StatsBomb minute, optionally by player."""
    for e in events(match_id):
        if (e["type"]["name"] == kind and e["team"]["name"] == team and e["minute"] == minute
                and player in e.get("player", {}).get("name", "")):
            if nth == 0:
                return e
            nth -= 1
    raise KeyError((match_id, team, minute, player, kind))


def ts(e):
    h, m, s = e["timestamp"].split(":")
    return int(h) * 3600 + int(m) * 60 + float(s) + (e["period"] - 1) * 10_000


def build_up(match_id, shot, seconds=12.0):
    """Ball path for the last `seconds` of the possession ending in `shot`.

    Returns a list of segments (t0, t1, (x0, y0), (x1, y1), kind, player) on a clock where
    the shot is struck at t = 0.
    """
    evs = [e for e in events(match_id) if e["possession"] == shot["possession"]
           and e["period"] == shot["period"] and "location" in e
           and ts(e) <= ts(shot) and e["type"]["name"] in ("Pass", "Carry", "Shot", "Dribble")]
    t_shot = ts(shot)
    segs = []
    for e in evs:
        t0 = ts(e) - t_shot
        if t0 < -seconds:
            continue
        k = e["type"]["name"]
        # every team's events are recorded attacking left to right; mirror the defenders'
        flip = e["team"]["name"] != shot["team"]["name"]
        start = tuple(e["location"][:2])
        if k == "Pass":
            end = tuple(e["pass"]["end_location"][:2])
        elif k == "Carry":
            end = tuple(e["carry"]["end_location"][:2])
        elif k == "Shot":
            end = tuple(e["shot"]["end_location"][:2])
        else:
            end = start
        if flip:
            start, end = (120 - start[0], 80 - start[1]), (120 - end[0], 80 - end[1])
        dur = max(e.get("duration", 0.0) or 0.0, 0.25)
        if k == "Shot":
            dur = max(0.5, min(dur, 1.0))
        segs.append((t0, t0 + dur, start, end, k, e.get("player", {}).get("name", "")))
    return segs


def freeze(shot):
    ff = shot["shot"].get("freeze_frame", [])
    return pd.DataFrame([{"x": p["location"][0], "y": p["location"][1], "mate": p["teammate"],
                          "gk": p["position"]["name"] == "Goalkeeper"} for p in ff])


@cache
def fotmob():
    s = pd.read_parquet(ROOT / "data/fotmob/shots_2526.parquet")
    return s[(s.situation != "Penalty") & (~s.isOwnGoal.fillna(False).astype(bool))]


# 2025/26 league, non-penalty, Opta via FotMob (NOTES.md), ranked by goals - xG
FINISHERS = pd.DataFrame([
    ("凯恩", "拜仁", 26, 17.98, 23.02, "Harry Kane"),
    ("塞门约", "伯恩茅斯 → 曼城", 16, 9.65, 11.09, "Antoine Semenyo"),
    ("哲凯赖什", "阿森纳", 11, 10.06, 7.37, "Viktor Gyökeres"),
    ("路易斯·迪亚斯", "拜仁", 15, 15.52, 13.93, "Luis Díaz"),
    ("萨拉赫", "利物浦", 6, 7.33, 6.15, "Mohamed Salah"),
    ("卡尔弗特-勒温", "利兹联", 10, 12.73, 12.01, "Dominic Calvert-Lewin"),
], columns=["name", "club", "goals", "xg", "xgot", "fotmob"])


@cache
def metrica_window(f0=52800, f1=53100):
    """Metrica Sports sample game 2 tracking (25 Hz), frames f0..f1, in metres on 105x68.

    Returns (home, away, ball) with shapes (frames, players, 2) and (frames, 2); players who
    are off the pitch in this window are dropped.
    """
    out = []
    for side in ("Home", "Away"):
        df = pd.read_csv(ROOT / f"data/metrica/Sample_Game_2_RawTrackingData_{side}_Team.csv",
                         skiprows=3, header=None)
        df = df[(df[1] >= f0) & (df[1] < f1)]
        xy = df.iloc[:, 3:].to_numpy(float)
        ball = xy[:, -2:]
        pl = xy[:, :-2].reshape(len(df), -1, 2)
        pl = pl[:, ~np.isnan(pl).any(axis=(0, 2))]
        out.append(pl)
    scale = np.array([105.0, 68.0])
    home, away = (o * scale for o in out)
    ball = ball * scale
    home[..., 1] = 68 - home[..., 1]
    away[..., 1] = 68 - away[..., 1]
    ball[:, 1] = 68 - ball[:, 1]
    return home, away, ball


@cache
def xt_grid(nx=16, ny=12, iters=40):
    """Expected threat on an nx-by-ny grid (Karun Singh's method) from every open-play move."""
    path = ROOT / f"data/xt_{nx}x{ny}.npy"
    if path.exists():
        return np.load(path)
    m = pd.read_parquet(ROOT / "data/moves.parquet")
    m = m[m.kind != "set_piece"]

    def cell(x, y):
        return (np.clip((x / 120 * nx).astype(int), 0, nx - 1),
                np.clip((y / 80 * ny).astype(int), 0, ny - 1))

    sx, sy = cell(m.x.values, m.y.values)
    shot = (m.kind == "shot").values
    goal = shot & m.ok.values
    n_all = np.zeros((nx, ny))
    np.add.at(n_all, (sx, sy), 1)
    n_shot = np.zeros((nx, ny))
    np.add.at(n_shot, (sx[shot], sy[shot]), 1)
    n_goal = np.zeros((nx, ny))
    np.add.at(n_goal, (sx[goal], sy[goal]), 1)
    p_shot = n_shot / np.maximum(n_all, 1)
    p_move = 1 - p_shot
    p_goal = n_goal / np.maximum(n_shot, 1)
    mv = (~shot) & m.ok.values
    ex, ey = cell(m.end_x.values[mv], m.end_y.values[mv])
    T = np.zeros((nx, ny, nx, ny))
    np.add.at(T, (sx[mv], sy[mv], ex, ey), 1)
    n_move = np.maximum(n_all - n_shot, 1)[..., None, None]
    T = T / n_move
    xt = np.zeros((nx, ny))
    for _ in range(iters):
        xt = p_shot * p_goal + p_move * np.einsum("ijkl,kl->ij", T, xt)
    np.save(path, xt)
    return xt

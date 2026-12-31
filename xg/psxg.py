"""Post-shot xG for any on-target shot: fitted once on StatsBomb's on-target shots (EP01 features:
where the ball crosses the goal line, distance, angle, header, pre-shot xG). Off-target shots have PSxG 0."""
from functools import cache
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from xg import ROOT

GOAL_X, GOAL_Y, HALF_W = 120, 40, 3.66


def _geo(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    d = np.hypot(GOAL_X - x, GOAL_Y - y)
    a = np.arctan2(HALF_W * 2 * (GOAL_X - x), (GOAL_X - x) ** 2 + (y - GOAL_Y) ** 2 - HALF_W ** 2)
    return d, np.where(a < 0, a + np.pi, a)


@cache
def _models():
    s = pd.read_parquet(ROOT / "data/shots.parquet")
    s["goal"] = (s.outcome == "Goal").astype(int); s["header"] = (s.body_part == "Head").astype(int)
    s["dist"], s["angle"] = _geo(s.x, s.y)
    np_ = s[s.shot_type != "Penalty"]
    xgm = LogisticRegression(max_iter=1000).fit(np_[["dist", "angle", "header"]], np_.goal)
    s["xg"] = xgm.predict_proba(s[["dist", "angle", "header"]])[:, 1]
    ot = s[s.outcome.isin({"Goal", "Saved", "Saved to Post"}) & s.end_z.notna()].copy()
    t = (GOAL_X - ot.x) / (ot.end_x - ot.x).where(lambda d: d > 0.5)
    ot["gy"] = ot.y + (ot.end_y - ot.y) * t.clip(upper=3); ot["gz"] = ot.end_z * t.clip(upper=3)
    ot = ot[ot.gy.between(34, 46) & ot.gz.between(0, 3.5)]
    ot["off_c"] = (ot.gy - GOAL_Y).abs(); ot["gz"] = band(ot.gz)
    # smooth: big leaves + monotone in off-centre (+), distance (-), pre-shot xG (+). The unconstrained in-sample fit
    # learned spikes from StatsBomb's 0.1-yard end_z steps (a low central shot at z=0.27 came out 0.03).
    ps = HistGradientBoostingClassifier(max_depth=4, learning_rate=.05, max_iter=300, random_state=0, min_samples_leaf=100,
                                        monotonic_cst=[1, 0, -1, 0, 0, 1])
    ps.fit(ot[["off_c", "gz", "dist", "angle", "header", "xg"]], ot.goal)
    return xgm, ps


def band(gz):
    """Height as three bands. Exact StatsBomb heights leak the outcome: a saved shot ends where the keeper touched it,
    recorded in 0.1-yard steps, so the fine-grained model learned 'z = 0.27 means saved'."""
    gz = np.asarray(gz, float)
    return np.select([gz < 0.5, gz < 1.5], [0.0, 1.0], 2.0)


def xg(x, y, header):
    d, a = _geo(x, y)
    return _models()[0].predict_proba(pd.DataFrame({"dist": d, "angle": a, "header": np.asarray(header, int)}))[:, 1]


def psxg(x, y, header, gy, gz):
    """gy, gz: where the shot crosses the goal line in StatsBomb yards (posts y=36/44, bar z=2.67)."""
    d, a = _geo(x, y); pre = xg(x, y, header)
    F = pd.DataFrame({"off_c": np.abs(np.asarray(gy, float) - GOAL_Y), "gz": band(gz), "dist": d, "angle": a,
                      "header": np.asarray(header, int), "xg": pre})
    return _models()[1].predict_proba(F)[:, 1]

"""Section 1 feature clips: one feature at a time, everything introduced before it held fixed.

Distance is compared straight in front of goal; angle at one distance; from then on every
comparison stays in one patch of the box (9-14 m out, within 30 degrees of straight on) and adds the
previous feature's "easy" value as a further condition, so a group differs from its neighbours in
the one feature on screen. Rates are plain conversion (goals / shots), open-play shots only.
"""
import json

import numpy as np
import pandas as pd

from xg import ROOT

OUT = ROOT / "data/feature_effects.json"
M = 0.9144                                   # yards -> metres
BASE = dict(m=(9, 14), th=30)                # the patch every later comparison stays in


def shots():
    s = pd.read_parquet(ROOT / "data/shots_ep01.parquet")
    c = pd.read_parquet(ROOT / "data/shot_context.parquet")
    s = s[s.shot_type == "Open Play"].merge(c, on="id", how="inner")
    s["m"] = s.dist * M
    s["th"] = np.degrees(np.arctan2((s.y - 40).abs(), 120 - s.x))
    s["gk_near"] = np.hypot(s.gk_x - s.x, s.gk_y - s.y) * M   # keeper to shooter
    s["foot"] = s.body_part.isin(["Left Foot", "Right Foot"])
    return s


def _pref_foot():
    feet = pd.read_parquet(ROOT / "data/feet.parquet")
    tot = feet.groupby("player_id").passes.sum()
    top = feet.loc[feet.groupby("player_id").passes.idxmax()].set_index("player_id")
    return top.foot[(tot >= 200) & (top.passes / tot >= 0.7)]


def _rates(d, key, order):
    g = d.groupby(key, observed=True).goal.agg(["size", "mean"])
    return [(k, round(float(g.loc[k, "mean"]), 3), int(g.loc[k, "size"])) for k in order]


def build():
    s = shots()
    foot = s[s.foot]
    base = foot[foot.m.between(*BASE["m"]) & (foot.th < BASE["th"])]
    clear = base[base.lane == 0]
    dist_lbl = ["7 米内", "7–12 米", "12–17 米", "17–22 米", "22–27 米", "27 米外"]
    front = foot[foot.th < 20]
    ang = foot[foot.m.between(*BASE["m"])]
    ang_lbl = ["0–15°", "15–30°", "30–45°", "45–60°", "60° 以上"]
    gk_lbl = ["11 米以上", "8–11 米", "5–8 米", "5 米内"]
    # technique and header together (user, 2026-11-24), keeper in goal so lobs drop out
    wide = s[s.m.between(9, 20) & (s.th < BASE["th"]) & (s.lane == 0) & (s.gk_near > 6)]
    wide = wide.assign(kind=np.where(wide.body_part == "Head", "头球", wide.technique.map(
        {"Normal": "普通", "Volley": "凌空", "Half Volley": "半凌空", "Lob": "挑射"})))
    tech = _rates(wide, "kind", ["普通", "半凌空", "凌空", "头球"])
    allb = s[s.m.between(*BASE["m"]) & (s.th < BASE["th"]) & (s.lane == 0)]
    pref = clear.player_id.map(_pref_foot())
    known = clear[pref.notna()].assign(
        strong=np.where(clear.body_part[pref.notna()] == pref[pref.notna()], "惯用脚", "弱脚"))
    out = {
        "distance": _rates(front.assign(k=pd.cut(front.m, [0, 7, 12, 17, 22, 27, 200],
                                                 labels=dist_lbl)), "k", dist_lbl),
        "angle": _rates(ang.assign(k=pd.cut(ang.th, [0, 15, 30, 45, 60, 90.1], right=False,
                                            labels=ang_lbl)), "k", ang_lbl),
        "lane": _rates(base.assign(k=base.lane.clip(upper=2).map({0: "没人", 1: "1 个人",
                                                                  2: "2 个人以上"})),
                       "k", ["没人", "1 个人", "2 个人以上"]),
        "keeper": _rates(clear.assign(k=pd.cut(-clear.gk_near, [-200, -11, -8, -5, 0],
                                               labels=gk_lbl)), "k", gk_lbl),
        "technique": tech,
        "pressure": _rates(clear.assign(k=np.where(clear.under_pressure == True,  # noqa: E712
                                                   "有人逼抢", "没人逼抢")), "k",
                           ["没人逼抢", "有人逼抢"]),
        "assist": _rates(clear[clear.kp_player.notna()].assign(k=lambda d: np.select(
            [d.kp_through == True, d.kp_cross == True], ["直塞", "传中"], "其他传球")),  # noqa: E712
            "k", ["直塞", "其他传球", "传中"]),
        "head": _rates(allb.assign(k=np.where(allb.body_part == "Head", "头球", "用脚")), "k",
                       ["用脚", "头球"]),
        "strong": _rates(known, "strong", ["惯用脚", "弱脚"]),
    }
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=1))
    return out


def load():
    return json.loads(OUT.read_text()) if OUT.exists() else build()


if __name__ == "__main__":
    for k, v in build().items():
        print(k, v)

"""韦世豪 sequence (B站 BV1M24y137Jv, clean clip t = 3.0-11.0 s): China in their own half, Marseille turn, escape,
pass back, square pass at the D, back pass that the keeper lets through (own goal). No event data exists for
it, so the actions are entered by hand from the video (SPADL, metres, China attacking towards x = 105, own goal at x = 0)
and valued with the xFlow model. Prints, for each action, the chance that the opponents score in the next 10 actions."""
import sys, pickle, warnings
from pathlib import Path
import numpy as np, pandas as pd
warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "xflow"))
from vaep_xg import features_game
import socceraction.spadl.config as C
M = pickle.load(open(ROOT / "data/spadl/vaep_models.pkl", "rb"))
T = {n: i for i, n in enumerate(C.actiontypes)}; R = {n: i for i, n in enumerate(C.results)}; B = {n: i for i, n in enumerate(C.bodyparts)}
#        t      who        type      result     x0  y0  x1  y1     label
rows = [(1.0,  "队友",    "pass",    "success", 45, 20, 40, 36, None),
        (3.0,  "韦世豪",  "dribble", "success", 40, 36, 38, 38, None),
        (3.6,  "韦世豪",  "take_on", "success", 38, 38, 38, 38, "马赛回旋"),
        (5.2,  "韦世豪",  "dribble", "success", 38, 38, 30, 36, "被围，带球摆脱"),
        (7.0,  "韦世豪",  "pass",    "success", 30, 36, 19, 26, "回传"),
        (8.3,  "队友",    "pass",    "success", 19, 26, 21, 45, "禁区前横传"),
        (9.3,  "队友",    "pass",    "success", 21, 45, 4, 36, "回传门将")]
a = pd.DataFrame([dict(game_id=1, period_id=1, time_seconds=t, team_id=1, player_id=hash(w) % 1000, start_x=x0, start_y=y0,
                       end_x=x1, end_y=y1, type_id=T[k], result_id=R[r], bodypart_id=B["foot"], action_id=i,
                       type_name=k, result_name=r, bodypart_name="foot", player=w, label=l, home=True)
                  for i, (t, w, k, r, x0, y0, x1, y1, l) in enumerate(rows)])
# defenders around the ball, read off the frames (StatsBomb-360 style; only 'near' and counts are clear from the video)
ctx = {1: dict(near=1, n_opp=7, ahead=4), 2: dict(near=3, n_opp=7, ahead=4), 3: dict(near=3, n_opp=7, ahead=4),
       4: dict(near=1, n_opp=6, ahead=5), 5: dict(near=1, n_opp=5, ahead=5), 6: dict(near=1, n_opp=4, ahead=5)}
import os
if os.environ.get("CTX", "1") == "1":
    for c in ["ahead", "n_opp", "near", "cone", "kd", "vis_ahead"]: a[c] = np.nan
    for i, d in ctx.items():
        for c, v in d.items(): a.loc[i, c] = v
_, X = features_game((1, a.drop(columns=["label", "player"]), 1)); X = X.reindex(columns=M["cols"], fill_value=0)
a["F"], a["A"] = M["F"].predict(X), M["A"].predict(X)
a["dA"] = a.A.diff()
print(a[["time_seconds", "player", "label", "start_x", "end_x", "F", "A", "dA"]].round(4).to_string())
a.to_json(ROOT / "xflow/weishihao_value.json", orient="records", force_ascii=False, indent=1)

# what if each action had failed here: the same rows with this one's result set to fail (ball lost at its end point)
print("\nif this action had lost the ball:")
for i in range(2, len(a)):
    b = a.iloc[:i + 1].copy()
    b.loc[i, "result_id"], b.loc[i, "result_name"] = R["fail"], "fail"
    if b.loc[i, "type_name"] in ("take_on", "dribble"): b.loc[i, ["end_x", "end_y"]] = b.loc[i, ["start_x", "start_y"]].values
    _, Xb = features_game((1, b.drop(columns=["label", "player", "F", "A", "dA"]), 1)); Xb = Xb.reindex(columns=M["cols"], fill_value=0)
    print(f"  {a.label[i]:10s} opponents' xG next 10 actions: {M['A'].predict(Xb)[-1]:.3f}   (F {M['F'].predict(Xb)[-1]:.3f})")

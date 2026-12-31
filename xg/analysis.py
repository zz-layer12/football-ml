"""Episode 1 numbers: an xG model, a PSxG model, and the three limitations."""
from xg import ROOT
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.model_selection import cross_val_predict

GOAL_X, GOAL_Y, HALF_W, BAR = 120, 40, 3.66, 2.44  # StatsBomb yards; posts at y=36/44, bar 2.67yd
ON_TARGET = {"Goal", "Saved", "Saved to Post"}

shots = pd.read_parquet(ROOT / "data/shots.parquet")
feet = pd.read_parquet(ROOT / "data/feet.parquet")
shots["goal"] = (shots.outcome == "Goal").astype(int)
shots["dist"] = np.hypot(GOAL_X - shots.x, GOAL_Y - shots.y)
# angle subtended by the goal mouth from the shot location
a = np.arctan2(HALF_W * 2 * (GOAL_X - shots.x),
               (GOAL_X - shots.x) ** 2 + (shots.y - GOAL_Y) ** 2 - HALF_W ** 2)
shots["angle"] = np.where(a < 0, a + np.pi, a)
shots["header"] = (shots.body_part == "Head").astype(int)
print(f"{len(shots)} shots, {shots.goal.sum()} goals, {shots.match_id.nunique()} matches")

# --- 1. xG: logistic regression on non-penalty shots --------------------------------------
np_ = shots[shots.shot_type != "Penalty"].copy()
X = np_[["dist", "angle", "header"]]
np_["xg"] = cross_val_predict(LogisticRegression(max_iter=1000), X, np_.goal, cv=5,
                              method="predict_proba")[:, 1]
shots.loc[np_.index, "xg"] = np_.xg
pens = shots.shot_type == "Penalty"
shots.loc[pens, "xg"] = shots[pens].goal.mean()
print(f"\n[xG] penalties: {pens.sum()} taken, conversion {shots[pens].goal.mean():.3f}")
for name, col in [("ours", "xg"), ("StatsBomb", "sb_xg")]:
    print(f"[xG] {name:9s} AUC {roc_auc_score(np_.goal, np_[col]):.3f}  "
          f"Brier {brier_score_loss(np_.goal, np_[col]):.4f}  sum {np_[col].sum():.0f} vs goals {np_.goal.sum()}")
np_["bin"] = pd.cut(np_.xg, [0, .05, .1, .2, .3, .5, 1])
print(np_.groupby("bin", observed=True).agg(n=("goal", "size"), pred=("xg", "mean"), real=("goal", "mean")).round(3))

# --- 2. PSxG: on-target shots, placement projected onto the goal line ----------------------
ot = shots[shots.outcome.isin(ON_TARGET) & shots.end_z.notna()].copy()
# saved shots end where the keeper touched them, so extend the shot line to x=120
t = (GOAL_X - ot.x) / (ot.end_x - ot.x).where(lambda d: d > 0.5)
ot["gy"] = ot.y + (ot.end_y - ot.y) * t.clip(upper=3)
ot["gz"] = ot.end_z * t.clip(upper=3)
ot = ot[ot.gy.between(34, 46) & ot.gz.between(0, 3.5)]
ot["off_c"] = (ot.gy - GOAL_Y).abs()
# height as three bands (low / middle / high). Exact heights leak the outcome: a saved shot's end point is where the
# keeper touched it, recorded in 0.1-yard steps, so a model on exact z learns "these heights mean saved" (AUC 0.98).
ot["gz_band"] = np.select([ot.gz < 0.5, ot.gz < 1.5], [0, 1], 2)
F = ot[["off_c", "gz_band", "dist", "angle", "header", "xg"]]
ot["psxg"] = cross_val_predict(HistGradientBoostingClassifier(max_depth=4, learning_rate=.05, max_iter=300,
                               min_samples_leaf=100, monotonic_cst=[1, 0, -1, 0, 0, 1]),
                               F, ot.goal, cv=5, method="predict_proba")[:, 1]
print(f"\n[PSxG] {len(ot)} on-target shots, AUC {roc_auc_score(ot.goal, ot.psxg):.3f} "
      f"(xG alone on same shots {roc_auc_score(ot.goal, ot.xg):.3f})")
ot["zone"] = np.select([(ot.off_c > 2.2) & (ot.gz > 1.3), ot.off_c > 2.2, ot.gz > 1.3],
                       ["top corner", "low corner", "high middle"], "low middle")
print(ot[ot.shot_type != "Penalty"].groupby("zone").agg(n=("goal", "size"), xg=("xg", "mean"),
      psxg=("psxg", "mean"), real=("goal", "mean")).round(3))
shots.loc[ot.index, "psxg"] = ot.psxg
shots.to_parquet(ROOT / "data/shots_ep01.parquet")

# --- Limitation 1: weak foot ------------------------------------------------------------
f = feet.pivot_table(index="player_id", columns="foot", values="passes", aggfunc="sum").fillna(0)
f["share_r"] = f["Right Foot"] / (f["Right Foot"] + f["Left Foot"])
f = f[(f["Right Foot"] + f["Left Foot"]) >= 200]
f["pref"] = np.select([f.share_r >= .7, f.share_r <= .3], ["Right Foot", "Left Foot"], "both")
foot = np_[np_.body_part.isin(["Left Foot", "Right Foot"])].join(f.pref, on="player_id")
foot = foot[foot.pref.isin(["Left Foot", "Right Foot"])]
foot["which"] = np.where(foot.body_part == foot.pref, "strong", "weak")
print("\n[L1] goals / xG by foot (non-penalty foot shots, players with a clear preferred foot)")
print(foot.groupby("which").agg(n=("goal", "size"), goals=("goal", "sum"), xg=("xg", "sum"),
      sb_xg=("sb_xg", "sum"), mean_xg=("xg", "mean")).assign(
      ratio=lambda d: d.goals / d.xg, sb_ratio=lambda d: d.goals / d.sb_xg).round(3))
pos = np_.position.fillna("")
np_["role"] = np.select([pos.str.contains("Forward|Striker|Wing"), pos.str.contains("Midfield"),
                         pos.str.contains("Back")], ["forward", "midfielder", "defender"], "other")
print("\n[L1] goals / xG by role")
print(np_.groupby("role").agg(n=("goal", "size"), goals=("goal", "sum"), xg=("xg", "sum")).assign(
      ratio=lambda d: d.goals / d.xg).round(3))

# --- Limitation 2: shots in the same possession are not independent ------------------------
g = shots.groupby(["match_id", "possession"]).agg(
    n=("goal", "size"), goals=("goal", "sum"), sum_xg=("sb_xg", "sum"),
    p_any=("sb_xg", lambda p: 1 - np.prod(1 - p)), max_xg=("sb_xg", "max"))
multi = g[g.n >= 2]
print(f"\n[L2] possessions with a shot: {len(g)}, with 2+ shots: {len(multi)} ({len(multi)/len(g):.1%})")
print(multi[["sum_xg", "p_any", "goals"]].mean().round(3).to_string())
print(f"     2+ shot possessions with sum xG > 1: {(multi.sum_xg > 1).sum()}, "
      f"max goals in one possession: {g.goals.max()}")
big = multi[multi.sum_xg > 1]
print(f"     of those, goals scored per possession: {big.goals.mean():.3f}, mean sum xG {big.sum_xg.mean():.2f}")

# --- Limitation 3: the tap-in -----------------------------------------------------------
tap = np_[(np_.sb_xg > .5) & np_.kp_x.notna()].copy()
for c in ["kp_cutback", "kp_through", "kp_cross"]:
    tap[c] = tap[c].fillna(False).astype(bool)
print(f"\n[L3] assisted open-play shots with xG > 0.5: {len(tap)}, conversion {tap.goal.mean():.3f}")
print(tap.assign(kind=np.select([tap.kp_cutback, tap.kp_through, tap.kp_cross],
                                ["cutback", "through ball", "cross"], "other"))
      .kind.value_counts().to_string())
kdb = np_[(np_.kp_player == "Kevin De Bruyne") & (np_.sb_xg > .4)]
print(kdb[["competition", "season", "minute", "player", "sb_xg", "outcome", "kp_cutback",
           "kp_through", "kp_cross"]].to_string())

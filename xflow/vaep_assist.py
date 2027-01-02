"""Receiver shoots right away -> the pass ends in the situation that shot reveals.
The pass's after-value becomes the shot's xG (no positions needed: the shot's own location/type tells how good the
chance was). The passer gets the whole rise up to that xG; the shooter keeps only what the shot adds beyond it
(execution) plus the after-shot state. Applied after the receiver split, so the passer's share is not split.
Rows must be in action order within each game and period."""
import numpy as np
PASSES = ["pass", "cross", "freekick_crossed", "corner_crossed", "freekick_short", "corner_short", "throw_in"]

def assist_fix(b, pre, cols=("val", "val_ps"), gap=3.0):
    b = b.copy()
    P = b.shift(1); pre_p = pre.shift(1)
    m = ((b.type_name == "shot") & P.type_name.isin(PASSES) & (P.result_name == "success") & (P.team_id == b.team_id)
         & (P.player_id != b.player_id) & (P.period_id == b.period_id) & (b.time_seconds - P.time_seconds <= gap)
         & np.isfinite(b.xg.astype(float)))
    if "game_id" in b: m &= P.game_id == b.game_id
    idx = np.where(m.values)[0]
    want = pre_p.values[idx] + np.maximum(b.xg.values[idx] - P.F.values[idx], 0.0)
    for c in cols:
        if c not in b: continue
        j = b.columns.get_loc(c); v = b.iloc[:, j].values.astype(float).copy()
        d = want - v[idx - 1]; v[idx - 1] += d; v[idx] -= d; b.iloc[:, j] = v
    return b, len(idx)

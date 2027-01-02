"""Difficulty-based passer/receiver split. A completion model gives p for every pass; a completed pass's value v
goes (1-p)*v to the passer and p*v to the receiver (the next action by the same team, same player != passer).
Failed passes stay with the passer. Validated on StatsBomb with the same checks, then saved for other data."""
import sys, pickle, warnings
from pathlib import Path
import numpy as np, pandas as pd
warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parent.parent; sys.path.insert(0, str(ROOT / "xflow"))
from vaep_xg import own_xy
PASSES = ["pass", "cross", "corner_crossed", "corner_short", "freekick_crossed", "freekick_short", "throw_in", "goalkick"]
def pass_feats(a):
    x, y = own_xy(a)
    ex = np.where(a.home, a.end_x, 105 - a.end_x); ey = np.where(a.home, a.end_y, 68 - a.end_y)
    return pd.DataFrame({"x": x, "y": np.abs(y - 34), "ex": ex, "ey": np.abs(ey - 34), "dx": ex - x, "len": np.hypot(ex - x, ey - y),
                         "type": a.type_name.map({t: i for i, t in enumerate(PASSES)}).fillna(-1).values,
                         "head": (a.bodypart_name == "head").astype(int).values})
def fit_completion(a):
    from sklearn.ensemble import HistGradientBoostingClassifier
    p = a[a.type_name.isin(PASSES)]
    return HistGradientBoostingClassifier(max_iter=200, learning_rate=0.1, min_samples_leaf=300, random_state=0).fit(
        pass_feats(p), (p.result_name == "success").astype(int))
def split(a, model, col="val", k=1.0):
    a = a.reset_index(drop=True).copy()
    a["share_from"] = 0.0
    ip = np.where(a.type_name.isin(PASSES) & (a.result_name == "success"))[0]
    p = model.predict_proba(pass_feats(a.iloc[ip]))[:, 1]
    nxt = ip + 1
    ok = (nxt < len(a))
    ip, p, nxt = ip[ok], p[ok], nxt[ok]
    same = (a.team_id.values[nxt] == a.team_id.values[ip]) & (a.game_id.values[nxt] == a.game_id.values[ip]) & (a.player_id.values[nxt] != a.player_id.values[ip])
    ip, p, nxt = ip[same], p[same], nxt[same]
    v = a[col].values[ip]
    give = np.where(v > 0, k * p * v, 0.0)                    # only gains are shared; a pass that loses value stays with the passer
    a.loc[a.index[ip], col] = v - give
    np.add.at(a["share_from"].values, nxt, give)
    a[col] = a[col] + a.share_from
    return a, p
if __name__ == "__main__":
    a = pd.read_parquet(ROOT / "data/spadl/vaep_sb.parquet")
    m = fit_completion(a)
    b, p = split(a, m)
    print("completion model: mean p of completed passes %.2f" % p.mean())
    b.drop(columns=["share_from"]).to_parquet(ROOT / "data/spadl/vaep_sb_split.parquet")
    M = pickle.load(open(ROOT / "data/spadl/vaep_models.pkl", "rb")); M["completion"] = m
    pickle.dump(M, open(ROOT / "data/spadl/vaep_models.pkl", "wb"))
    print("saved")

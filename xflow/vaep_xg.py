"""VAEP-style possession value with xG labels, trained on all StatsBomb matches in SPADL.
State = last 3 actions (socceraction VAEP features). Labels: xG for / against in the next 10 actions
(xG from a metric logistic model on SPADL shots). Two HGB regressors, 3-fold cross-fit by game.
Credit = socceraction.vaep.formula.value (handles possession changes).
    python xflow/vaep_xg.py fit      -> data/spadl/vaep_sb.parquet (+ models)
"""
import sys, warnings, pickle
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np, pandas as pd
warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parent.parent
SP = ROOT / "data/spadl"
GX, GY, GW = 105.0, 34.0, 7.32

def undo_ltr(a):
    a = a.copy(); away = ~a.home
    for c, L in (("start_x", 105.0), ("end_x", 105.0), ("start_y", 68.0), ("end_y", 68.0)):
        a.loc[away, c] = L - a.loc[away, c]
    return a

def shot_geo(x, y):
    d = np.hypot(GX - x, GY - y)
    ang = np.arctan2(GW * (GX - x), (GX - x) ** 2 + (y - GY) ** 2 - (GW / 2) ** 2)
    return d, np.where(ang < 0, ang + np.pi, ang)

def own_xy(a):
    """coordinates from the acting team's attacking direction (home-LTR input)."""
    x = np.where(a.home, a.start_x, 105 - a.start_x); y = np.where(a.home, a.start_y, 68 - a.start_y)
    return x, y

def fit_xg(a):
    from sklearn.linear_model import LogisticRegression
    s = a[a.type_name.isin(["shot", "shot_freekick"])]
    x, y = own_xy(s); d, ang = shot_geo(x, y)
    X = np.c_[d, ang, (s.bodypart_name == "head").astype(int)]
    m = LogisticRegression(max_iter=1000).fit(X, (s.result_name == "success").astype(int))
    return m

def xg_of(m, a):
    x, y = own_xy(a); d, ang = shot_geo(x, y)
    out = np.zeros(len(a))
    shot = a.type_name.isin(["shot", "shot_freekick"]).values
    pen = (a.type_name == "shot_penalty").values
    if shot.any():
        out[shot] = m.predict_proba(np.c_[d[shot], ang[shot], (a.bodypart_name.values[shot] == "head").astype(int)])[:, 1]
    out[pen] = 0.783                                 # a penalty is worth its conversion rate
    return out

def labels(a, xg, n=10):
    """for_ / against: xG of shots by the acting team / the other team in the NEXT n actions i+1..i+n (same game & period).
    The action's own shot is excluded (added to its credit explicitly), otherwise a saved shot's xG is counted twice:
    once for the shooter and once more as 'defensive value' for the keeper who saved it."""
    f = np.zeros(len(a)); g = np.zeros(len(a))
    for _, idx in a.groupby(["game_id", "period_id"], sort=False).indices.items():
        t = a.team_id.values[idx]; v = xg[idx]
        for k in range(1, n + 1):
            tv = np.roll(t, -k); vv = np.roll(v, -k)
            valid = np.arange(len(idx)) + k < len(idx)
            same = (tv == t) & valid; other = (tv != t) & valid
            f[idx] += np.where(same, vv, 0); g[idx] += np.where(other, vv, 0)
    return f, g

FEATS = None
CTX360 = ["ahead", "n_opp", "near", "cone", "kd", "vis_ahead"]     # from StatsBomb 360 frames where available (else NaN)

def features_game(args):
    gid, g, home = args
    import socceraction.vaep.features as fs
    g = g.reset_index(drop=True)
    st = fs.gamestates(g, 3)
    st = fs.play_left_to_right(st, home)
    fns = [fs.actiontype_onehot, fs.result_onehot, fs.bodypart_onehot, fs.time, fs.startlocation, fs.endlocation,
           fs.startpolar, fs.endpolar, fs.movement, fs.team, fs.time_delta, fs.space_delta, fs.goalscore]
    X = pd.concat([fn(st) for fn in fns], axis=1)
    X = X.loc[:, ~X.columns.duplicated()].astype("float32")
    for c in CTX360:                               # defenders around the ball at this action (360), NaN without 360
        X[c + "_a0"] = g[c].values.astype("float32") if c in g else np.nan
        # the situation where this action ended = the next action's frame (same team): e.g. a cutback is judged by
        # the positions when the receiver shoots (shot freeze frame), not by whether the shot went in
        nxt = g[c].shift(-1) if c in g else pd.Series(np.nan, index=g.index)
        same = (g.team_id.shift(-1) == g.team_id) & (g.period_id.shift(-1) == g.period_id)
        X[c + "_end"] = np.where(same, nxt, np.nan).astype("float32")
    X.index = g.index
    return gid, X

def build_features(a):
    homes = a[a.home].groupby("game_id").team_id.first()
    jobs = [(gid, g, homes.get(gid)) for gid, g in a.groupby("game_id", sort=False)]
    out = {}
    with ProcessPoolExecutor(8) as ex:
        for gid, X in ex.map(features_game, jobs, chunksize=16):
            out[gid] = X
    return pd.concat([out[gid] for gid, _ in a.groupby("game_id", sort=False)], ignore_index=True)

def hgb():
    from sklearn.ensemble import HistGradientBoostingRegressor
    return HistGradientBoostingRegressor(max_iter=200, learning_rate=0.08, min_samples_leaf=400, random_state=0)

RESTARTS = ["goalkick", "throw_in", "corner_crossed", "corner_short", "freekick_crossed", "freekick_short", "shot_freekick"]

def restart_base(a, F, A):
    """Typical state value right after each restart type, by zone (team-own coordinates, 10 x 6 grid)."""
    r = a.type_name.isin(RESTARTS).values
    x, y = own_xy(a)
    key = pd.DataFrame({"t": a.type_name.values[r], "zx": (x[r] // 10.5).astype(int), "zy": (y[r] // 11.34).astype(int),
                        "F": F[r], "A": A[r]})
    return key.groupby(["t", "zx", "zy"])[["F", "A"]].mean().to_dict("index")

def credit(a, F, A, base=None):
    """value_i = (F_i - F_prev) - (A_i - A_prev) + own shot xG, where the previous state is the previous action's,
    seen from this team (swapped if the ball changed teams). No hard-coded priors (socceraction's 0.79 for
    penalties / 0.0465 for corners assume goal-probability labels) and no reset after stoppages."""
    out = np.zeros(len(a))
    for _, idx in a.groupby(["game_id", "period_id"], sort=False).indices.items():
        t = a.team_id.values[idx]; f, g = F[idx], A[idx]
        same = np.r_[True, t[1:] == t[:-1]]
        fp = np.r_[0.0, np.where(same[1:], f[:-1], g[:-1])]
        gp = np.r_[0.0, np.where(same[1:], g[:-1], f[:-1])]
        out[idx] = (f - fp) - (g - gp) + a.xg.values[idx]
    if base is not None:
        # a restart is judged against a typical restart of that type from that spot, not against the dead-ball
        # moment before it (that jump belongs to the play that went out, and is credited to nobody)
        r = np.where(a.type_name.isin(RESTARTS).values)[0]
        x, y = own_xy(a.iloc[r])
        for j, (k, zx, zy) in enumerate(zip(a.type_name.values[r], (x // 10.5).astype(int), (y // 11.34).astype(int))):
            b = base.get((k, zx, zy))
            if b is not None:
                i = r[j]; out[i] = (F[i] - b["F"]) - (A[i] - b["A"]) + a.xg.values[i]
    return out

if __name__ == "__main__" and sys.argv[1] == "fit":
    a = pd.read_parquet(SP / "sb_actions.parquet")
    a = undo_ltr(a).sort_values(["game_id", "period_id", "action_id"]).reset_index(drop=True)
    ctx = pd.read_parquet(ROOT / "data/actions.parquet", columns=["id"] + CTX360 + ["cone_s", "kd_s"]).drop_duplicates("id").set_index("id")
    ctx["cone"] = ctx.cone.fillna(ctx.cone_s); ctx["kd"] = ctx.kd.fillna(ctx.kd_s)     # shots: their own freeze frame
    a = a.join(ctx[CTX360], on="original_event_id")
    print("actions with 360 context:", int(a.ahead.notna().sum()), flush=True)
    xgm = fit_xg(a); xg = xg_of(xgm, a)
    a["xg"] = xg
    f, g = labels(a, xg); a["for_"], a["against"] = f, g
    print("labels done; mean for", f.mean().round(4), "against", g.mean().round(4), flush=True)
    X = build_features(a); print("features", X.shape, flush=True)
    games = a.game_id.unique(); rng = np.random.default_rng(0); fold = dict(zip(games, rng.integers(0, 3, len(games))))
    fo = a.game_id.map(fold).values
    F = np.zeros(len(a)); A = np.zeros(len(a))
    for k in range(3):
        tr, te = fo != k, fo == k
        F[te] = hgb().fit(X[tr], f[tr]).predict(X[te]); A[te] = hgb().fit(X[tr], g[tr]).predict(X[te])
        print("fold", k, "done", flush=True)
    r2 = lambda y, p: 1 - np.mean((y - p) ** 2) / np.var(y)
    print("R2 for %.3f against %.3f" % (r2(f, F), r2(g, A)), flush=True)
    a["F"], a["A"] = F, A
    a["val"] = credit(a, F, A)
    a.drop(columns=CTX360).to_parquet(SP / "vaep_sb.parquet")
    # final models on everything, for applying to other data (Opta)
    mF, mA = hgb().fit(X, f), hgb().fit(X, g)
    pickle.dump({"xg": xgm, "F": mF, "A": mA, "cols": list(X.columns)}, open(SP / "vaep_models.pkl", "wb"))
    print("saved", flush=True)

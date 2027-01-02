"""Apply the retrained VAEP-xG model to Chelsea 0-3 Bayern (Opta via SPADL, carries inserted), with the PSxG shot rule:
shot value += PSxG - xG (on target: PSxG from goal-mouth point; blocked: 0; wide/woodwork: -xG)."""
import sys, json, pickle, warnings
from pathlib import Path
import numpy as np, pandas as pd
warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "xflow"))
from vaep_xg import features_game, xg_of, credit
from xg.psxg import psxg as PSXG, xg as XG1
pd.set_option("display.width", 250); pd.set_option("display.max_rows", 300)
M = pickle.load(open(ROOT / "data/spadl/vaep_models.pkl", "rb"))
import os
GAME = int(os.environ.get("GAME", "1435988")); HOME = os.environ.get("HOME_TEAM", "Chelsea")
RAW = Path(os.environ.get("RAW", str(Path.home() / "soccerdata/data/WhoScored/events/INT-Champions League_1920/1435988.json")))
a = pd.read_parquet(ROOT / f"data/spadl/opta_{GAME}.parquet").sort_values(["period_id", "action_id"]).reset_index(drop=True)
a["home"] = a.team == HOME
# fix pass end points that the conversion mirrored or moved: take endX/endY straight from the raw WhoScored event
raw = json.load(open(RAW))["events"]
rawend = {e["id"]: (e.get("endX"), e.get("endY")) for e in raw if e.get("endX") is not None}
fixed = 0
for i, r in a[a.type_name.isin(["pass", "cross", "corner_crossed", "corner_short", "freekick_crossed", "freekick_short", "throw_in", "goalkick"])].iterrows():
    ex_ = rawend.get(int(r.original_event_id))
    if ex_ is None: continue
    ox, oy = ex_[0] * 1.05, ex_[1] * 0.68            # Opta 0-100 -> metres, own-team direction
    if r.team != HOME: ox, oy = 105 - ox, 68 - oy  # SPADL here is home left-to-right
    if abs(ox - r.end_x) > 5 or abs(oy - r.end_y) > 5:
        a.loc[i, "end_x"], a.loc[i, "end_y"] = ox, oy; fixed += 1
print("pass end points restored from raw Opta:", fixed)
# shot end points: the conversion mirrored some (a blocked header at x=7.8 'ended' at x=101). Rebuild from the raw event:
# blocked -> where it was blocked; otherwise the goal line at goalMouthY (own-team direction, Opta x=100 is the goal)
rawev = {e["id"]: e for e in raw}
sfix = 0
for i, r in a[a.type_name.str.startswith("shot")].iterrows():
    e = rawev.get(int(r.original_event_id))
    if e is None: continue
    if e.get("blockedX") is not None: ox, oy = e["blockedX"], e["blockedY"]
    elif e.get("goalMouthY") is not None: ox, oy = 100.0, e["goalMouthY"]
    else: ox, oy = e["x"], e["y"]
    ox, oy = ox * 1.05, oy * 0.68
    if r.team != HOME: ox, oy = 105 - ox, 68 - oy
    if abs(ox - r.end_x) > 5 or abs(oy - r.end_y) > 5: sfix += 1
    a.loc[i, "end_x"], a.loc[i, "end_y"] = ox, oy
print("shot end points rebuilt from raw Opta, changed:", sfix)
# optional context read off the video for games without positions (VIDEO=path to json, see xflow/video_ctx_*.json)
from vaep_xg import CTX360
VID = json.load(open(os.environ["VIDEO"])) if os.environ.get("VIDEO") else {"rows": []}
vrow = {}
for v in VID["rows"]:
    m = a.index[(a.time_seconds == v["t"]) & (a.player == v["player"]) & (a.type_name == v["type"])]
    assert len(m) == 1, v
    vrow[m[0]] = v
    for c in CTX360: a.loc[m[0], c] = v["ctx"][c]
if vrow: print("video context rows:", len(vrow))
home_id = a.loc[a.home, "team_id"].iloc[0]
_, X = features_game((GAME, a, home_id)); X = X.reindex(columns=M["cols"], fill_value=0)
a["xg"] = xg_of(M["xg"], a)
for i, v in vrow.items():
    if "xg" in v: a.loc[i, "xg"] = v["xg"]
F, A = M["F"].predict(X), M["A"].predict(X)
a["F"], a["A"] = F, A
a["val"] = credit(a, F, A, M.get("base"))
# PSxG execution term for shots, from the original Opta event with the same id
def head(e): return any(q["type"]["displayName"] == "Head" for q in e.get("qualifiers", []))
ex = []
for i, r in a[a.type_name.isin(["shot", "shot_freekick"])].iterrows():
    e = rawev.get(int(r.original_event_id))
    if e is None: ex.append((i, 0.0, np.nan)); continue
    typ = e["type"]["displayName"]; gy, gz = e.get("goalMouthY"), e.get("goalMouthZ")
    sx, sy = e["x"] * 1.2, (100 - e["y"]) * 0.8; h = int(head(e))
    pre = float(XG1([sx], [sy], [h])[0])
    # every Opta SavedShot carries a Blocked qualifier (where it was stopped); on target = it has a goal-mouth position
    if typ == "Goal" or (typ == "SavedShot" and gy is not None):
        ps = float(PSXG([sx], [sy], [h], [np.clip((100 - gy) * 0.8, 36, 44)], [np.clip((gz or 0) / 38 * 2.67, 0, 2.67)])[0])
    elif typ == "SavedShot":   # blocked
        ps = pre
    else:                      # missed, woodwork (counted as off target)
        ps = 0.0
    if i in vrow and "psxg" in vrow[i]: pre, ps = vrow[i]["xg"], vrow[i]["psxg"]
    ex.append((i, ps - pre, ps))
for i, d, ps in ex:
    a.loc[i, "exec"] = d; a.loc[i, "psxg"] = ps
a["exec"] = a["exec"].fillna(0.0) * float(__import__("os").environ.get("LAM", "1"))
a["val_ps"] = a.val + a["exec"]
# keeper side of the same rule: for every on-target shot faced, the defending keeper gets PSxG - goal (goals prevented)
keepers = a[a.type_name.str.startswith("keeper")].groupby("team").player.agg(lambda s: s.value_counts().index[0]).to_dict()
for i, r in a[a.psxg.notna() & a.type_name.isin(["shot", "shot_freekick"])].iterrows():
    if r.psxg <= 0 or (r.result_name != "success" and r.psxg == r.xg) or r.get("woodwork") is True: continue   # off target / blocked / post
    other = [t for t in keepers if t != r.team][0]; k = keepers[other]
    j = a.index[(a.player == k)]
    row = {c: np.nan for c in a.columns}; row.update(dict(team=other, player=k, type_name="shot_faced", period_id=r.period_id,
               time_seconds=r.time_seconds, val=0.0, val_ps=float(__import__("os").environ.get("LAM", "1")) * float(r.psxg - (1.0 if r.result_name == "success" else 0.0))))
    a = pd.concat([a, pd.DataFrame([row])], ignore_index=True)
# passer / receiver split (receiver gets 0.25 * p of a completed pass's gain; chosen on StatsBomb checks)
from vaep_split import split
b = a[a.type_name != "shot_faced"].reset_index(drop=True); extra = a[a.type_name == "shot_faced"]
pre = b.val.copy()
b, _ = split(b, M["completion"], "val", k=0.25); b = b.drop(columns=["share_from"])
b, _ = split(b, M["completion"], "val_ps", k=0.25); b = b.drop(columns=["share_from"])
if __import__("os").environ.get("ASSIST", "1") == "1":
    from vaep_assist import assist_fix
    b, nfix = assist_fix(b, pre); print("passes ending in an immediate shot:", nfix)
a = pd.concat([b, extra], ignore_index=True)
a.to_parquet(ROOT / f"data/spadl/opta_{GAME}_valued.parquet")
t = a.groupby(["team", "player"]).agg(actions=("val", "size"), xg_view=("val", "sum"), psxg_view=("val_ps", "sum")).reset_index()
t = t[t.actions >= 15].sort_values("psxg_view", ascending=False); t["rank"] = range(1, len(t) + 1)
print(t.round(3).to_string(index=False))
ts = a.groupby("team")[["val", "val_ps"]].sum()
AWAY = [x for x in a.team.dropna().unique() if x != HOME][0]
print("\nteam sums:", ts.round(2).to_dict(), "| net %s-%s xG view %.2f, PSxG view %.2f (xG %.2f : %.2f)" % (HOME, AWAY,
    ts.loc[HOME, "val"] - ts.loc[AWAY, "val"], ts.loc[HOME, "val_ps"] - ts.loc[AWAY, "val_ps"], a[a.team == HOME].xg.sum(), a[a.team == AWAY].xg.sum()))
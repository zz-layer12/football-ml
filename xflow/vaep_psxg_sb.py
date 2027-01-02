"""PSxG view on StatsBomb: shot += PSxG - xG (EP01 models; off target -> PSxG 0; blocked/woodwork neutral);
the defending keeper gets PSxG - goal for every on-target shot faced."""
from pathlib import Path
import os
LAM = float(os.environ.get("LAM", "1"))   # share of shot execution (PSxG - xG, and the keeper's PSxG - goal) that is credited
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parent.parent
a = pd.read_parquet(ROOT / "data/spadl/vaep_sb_split.parquet")
s = pd.read_parquet(ROOT / "data/shots_ep01.parquet")[["id", "outcome", "xg", "psxg", "shot_type"]].rename(columns={"xg": "xg1"})
s = s.merge(pd.read_parquet(ROOT / "data/shots_psxg2.parquet"), on="id", how="left")
s["psxg"] = s.psxg2.where(s.psxg2.notna(), s.psxg); s = s.drop(columns=["psxg2"])   # PSxG without the end_z leak (xg/psxg.py)
a = a.merge(s, left_on="original_event_id", right_on="id", how="left")
on_t = a.outcome.isin(["Goal", "Saved", "Saved to Post"]) & a.psxg.notna()
off_t = a.outcome.isin(["Off T", "Wayward", "Saved Off Target"])
a["exec"] = 0.0
# penalties: the state before the kick is worth the in-game conversion rate (0.739) by definition (the foul that conceded
# it already paid for that), so the taker's chance term is 0 and only execution counts: PSxG - 0.739.
# Penalty PSxG comes from penalties only (data/pen_psxg.parquet: placement band x height band, in-game kicks);
# the general PSxG model could not tell a scored penalty (0.716) from a saved one (0.689).
PEN_BASE = 0.739
pen = a.type_name == "shot_penalty"
a.loc[pen, "val"] = 0.0; a.loc[pen, "xg1"] = PEN_BASE
geo = pd.read_parquet(ROOT / "data/shots_ep01.parquet", columns=["id", "x", "y", "end_x", "end_y", "end_z"])
pt = pd.read_parquet(ROOT / "data/pen_psxg.parquet")
g = a.loc[pen, ["original_event_id"]].merge(geo, left_on="original_event_id", right_on="id", how="left")
tt = (120 - g.x) / (g.end_x - g.x).where(lambda d: d > 0.5)
cb = pd.cut((g.y + (g.end_y - g.y) * tt.clip(upper=3) - 40).abs(), [-1, 1, 2.5, 99], labels=["中路", "偏一点", "靠门柱"]).astype(str)
zb = pd.cut(g.end_z * tt.clip(upper=3), [-1, 0.5, 1.5, 99], labels=["低", "中", "高"]).astype(str)
look = {(r.cb, r.zb): r.ps for r in pt.itertuples()}
a.loc[pen, "psxg"] = [look.get((c, z), 0.794) for c, z in zip(cb, zb)]
a.loc[on_t, "exec"] = a.loc[on_t, "psxg"] - a.loc[on_t, "xg1"]
a.loc[off_t, "exec"] = -a.loc[off_t, "xg1"]
a["exec"] *= LAM
so = a.period_id == 5                                        # penalty shootouts are not part of the match: no credit
a.loc[so, ["val", "exec"]] = 0.0
a["val_ps"] = a.val + a["exec"]
if os.environ.get("ASSIST", "1") == "1":                    # receiver shoots right away: the pass gets the rise to the shot's xG
    import sys; sys.path.insert(0, str(ROOT / "xflow")); from vaep_assist import assist_fix
    pre = pd.read_parquet(ROOT / "data/spadl/vaep_sb.parquet", columns=["game_id", "period_id", "action_id", "val"]).rename(columns={"val": "pre"})
    a = a.merge(pre, on=["game_id", "period_id", "action_id"], how="left").sort_values(["game_id", "period_id", "action_id"]).reset_index(drop=True)
    a, nfix = assist_fix(a, a.pre.fillna(a.val)); a = a.drop(columns=["pre"]); print("passes ending in an immediate shot:", nfix)
# keeper side
kp = a[a.type_name.str.startswith("keeper")].groupby(["game_id", "team_id"]).player_id.agg(lambda x: x.value_counts().index[0])
teams = a.groupby("game_id").team_id.unique()
rows = []
for _, r in a[on_t & (a.period_id != 5)].iterrows():
    other = [t for t in teams[r.game_id] if t != r.team_id]
    if not other: continue
    k = kp.get((r.game_id, other[0]))
    if k is None: continue
    rows.append(dict(game_id=r.game_id, team_id=other[0], player_id=k, type_name="shot_faced", period_id=r.period_id,
                     val=0.0, val_ps=LAM * float(r.psxg - (r.outcome == "Goal")), result_name="", xg=0.0))
b = pd.concat([a, pd.DataFrame(rows)], ignore_index=True)
b.drop(columns=["id"]).to_parquet(ROOT / "data/spadl/vaep_sb_ps.parquet")
print("shots with PSxG view:", int(on_t.sum()), "on target,", int(off_t.sum()), "off target;", len(rows), "keeper rows")

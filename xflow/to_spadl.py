"""All cached StatsBomb matches -> SPADL actions (socceraction), left-to-right for every team."""
import json, warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import pandas as pd, requests
warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parent.parent
BASE = "https://raw.githubusercontent.com/statsbomb/open-data/master/data"
def home_ids():
    idx = json.loads((ROOT / "data/matches_ep02.json").read_text())
    pairs = {(v["comp"], v["season"]) for v in idx.values() if "comp" in v}
    out = {}
    for c, s in pairs:
        for m in requests.get(f"{BASE}/matches/{c}/{s}.json", timeout=60).json():
            out[m["match_id"]] = m["home_team"]["home_team_id"]
    return out
def one(args):
    gid, home = args
    from socceraction.data.statsbomb import StatsBombLoader
    import socceraction.spadl as spadl
    try:
        ev = StatsBombLoader(getter="local", root=str(ROOT / "data/sb_root")).events(gid)
        a = spadl.statsbomb.convert_to_actions(ev, home_team_id=home)
        a = spadl.add_names(spadl.play_left_to_right(a, home))
        a["home"] = a.team_id == home
        return a
    except Exception as e:
        return str(gid) + " " + repr(e)[:150]
if __name__ == "__main__":
    h = home_ids()
    files = [int(f.stem) for f in (ROOT / "data/events").glob("*.json")]
    jobs = [(g, h[g]) for g in files if g in h]
    print(len(files), "event files,", len(jobs), "with home team id")
    with ProcessPoolExecutor(8) as ex:
        res = list(ex.map(one, jobs, chunksize=8))
    ok = [r for r in res if isinstance(r, pd.DataFrame)]; bad = [r for r in res if not isinstance(r, pd.DataFrame)]
    df = pd.concat(ok, ignore_index=True)
    df.to_parquet(ROOT / "data/spadl/sb_actions.parquet")
    print(len(df), "actions in", df.game_id.nunique(), "games;", len(bad), "failed", bad[:3])
    print(df.type_name.value_counts().head(12).to_string())

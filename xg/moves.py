"""One pass over every cached StatsBomb match: ball moves (for xT) and passes into the six-yard box."""
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent


def one(path):
    moves = []
    for e in json.loads(path.read_text()):
        k = e["type"]["name"]
        if k not in ("Pass", "Carry", "Shot") or "location" not in e:
            continue
        x, y = e["location"][:2]
        if k == "Shot":
            moves.append((x, y, None, None, "shot", e["shot"]["outcome"]["name"] == "Goal", ""))
            continue
        p = e["pass"] if k == "Pass" else e["carry"]
        ex, ey = p["end_location"][:2]
        ok = "outcome" not in p if k == "Pass" else True
        kind = "pass" if k == "Pass" else "carry"
        if k == "Pass" and "type" in p:
            kind = "set_piece"
        sixyard = (k == "Pass" and "type" not in p and e["play_pattern"]["name"] == "Regular Play"
                   and ex >= 114 and 30 <= ey <= 50 and x >= 90)
        moves.append((x, y, ex, ey, kind, ok, "sixyard" if sixyard else ""))
    df = pd.DataFrame(moves, columns=["x", "y", "end_x", "end_y", "kind", "ok", "flag"])
    df["match_id"] = int(path.stem)
    return df


def main():
    files = sorted((ROOT / "data/events").glob("*.json"))
    with ProcessPoolExecutor(8) as ex:
        df = pd.concat(ex.map(one, files, chunksize=20), ignore_index=True)
    df.to_parquet(ROOT / "data/moves.parquet")
    s = df[df.flag == "sixyard"]
    print(len(df), "moves;", len(s), "passes into the six-yard box, completed", round(s.ok.mean(), 3))


if __name__ == "__main__":
    main()

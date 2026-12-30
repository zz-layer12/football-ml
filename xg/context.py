"""Per-shot context from StatsBomb freeze frames: defenders within 3 yards, defenders in the lane."""
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent


def in_lane(p, s):
    a, b, c = np.asarray(s), np.array([120.0, 36.0]), np.array([120.0, 44.0])
    v0, v1, v2 = c - a, b - a, np.asarray(p) - a
    d00, d01, d02, d11, d12 = v0 @ v0, v0 @ v1, v0 @ v2, v1 @ v1, v1 @ v2
    den = d00 * d11 - d01 * d01
    if den == 0:
        return False
    u, v = (d11 * d02 - d01 * d12) / den, (d00 * d12 - d01 * d02) / den
    return u >= 0 and v >= 0 and u + v <= 1


def one(path):
    out = []
    for e in json.loads(path.read_text()):
        if e["type"]["name"] != "Shot" or "freeze_frame" not in e["shot"]:
            continue
        s = e["location"][:2]
        opp = [q["location"][:2] for q in e["shot"]["freeze_frame"]
               if not q["teammate"] and q["position"]["name"] != "Goalkeeper"]
        near = sum(np.hypot(x - s[0], y - s[1]) < 3.0 for x, y in opp)
        lane = sum(in_lane((x, y), s) for x, y in opp)
        out.append((e["id"], int(near), int(lane)))
    return out


def main():
    files = sorted((ROOT / "data/events").glob("*.json"))
    with ProcessPoolExecutor(8) as ex:
        rows = [r for rs in ex.map(one, files, chunksize=20) for r in rs]
    df = pd.DataFrame(rows, columns=["id", "near", "lane"])
    df.to_parquet(ROOT / "data/shot_context.parquet")
    print(len(df), "shots with freeze frames")


if __name__ == "__main__":
    main()

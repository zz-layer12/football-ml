"""Download what EP02 needs on top of the EP01 cache: Barcelona's La Liga seasons with Xavi
(2004/05-2014/15), the Champions League finals of those years, and StatsBomb 360 freeze frames
for the competitions that have them (WC 2022, Euro 2020, Euro 2024, La Liga 2020/21).

    uv run python -m xg.fetch_ep02
"""
import json
from concurrent.futures import ThreadPoolExecutor

import requests

from xg import ROOT

BASE = "https://raw.githubusercontent.com/statsbomb/open-data/master/data"
XAVI = [(11, s) for s in (37, 38, 39, 40, 41, 21, 22, 23, 24, 25, 26)] + \
       [(16, s) for s in (37, 39, 41, 21, 22, 23, 24, 25, 26, 27, 2, 1, 4)]
WITH_360 = [(43, 106), (55, 43), (55, 282)]
EV, F360 = ROOT / "data/events", ROOT / "data/360"


def get(url):
    r = requests.get(url, timeout=120)
    r.raise_for_status()
    return r.content


def save(url, path):
    if not path.exists():
        path.write_bytes(get(url))


def main():
    EV.mkdir(exist_ok=True); F360.mkdir(exist_ok=True)
    index = {}
    for c, s in XAVI + WITH_360 + [(43, 3)]:
        for m in json.loads(get(f"{BASE}/matches/{c}/{s}.json")):
            index[m["match_id"]] = {"comp": c, "season": s, "date": m["match_date"],
                                    "home": m["home_team"]["home_team_name"],
                                    "away": m["away_team"]["away_team_name"],
                                    "score": f'{m["home_score"]}-{m["away_score"]}'}
    (ROOT / "data/matches_ep02.json").write_text(json.dumps(index, ensure_ascii=False))
    jobs = [(f"{BASE}/events/{m}.json", EV / f"{m}.json") for m in index]
    jobs += [(f"{BASE}/three-sixty/{m}.json", F360 / f"{m}.json")
             for m, v in index.items() if (v["comp"], v["season"]) in WITH_360]
    with ThreadPoolExecutor(8) as ex:
        list(ex.map(lambda j: save(*j), jobs))
    print(len(index), "matches,", len(list(F360.glob("*.json"))), "360 files")


if __name__ == "__main__":
    main()

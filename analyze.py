# /// script
# requires-python = ">=3.11"
# dependencies = ["pandas>=2.2,<4", "numpy>=1.26,<3"]
# ///
"""Собирает автономный отчёт о матчах Dota 2 и таблицу для Excel."""
import argparse
import json
import webbrowser
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parent
DATA = BASE / "data"


def load():
    with ZipFile(DATA / "games.zip") as archive:
        chunks = [pd.read_csv(archive.open(name), header=None, dtype="int16")
                  for name in ("dota2Train.csv", "dota2Test.csv")]
    games = pd.concat(chunks, ignore_index=True)
    names = json.loads((DATA / "heroes.json").read_text(encoding="utf-8"))
    return games, {int(k): v for k, v in names.items()}


def validate(frame):
    if frame.empty or frame.shape[1] != 117:
        raise ValueError("Нужны непустые данные UCI, 117 столбцов на матч")
    winner = frame.iloc[:, 0].to_numpy()
    draft = frame.iloc[:, 4:].to_numpy()
    if not np.isin(winner, [-1, 1]).all():
        raise ValueError("Неизвестная сторона победителя")
    if not np.isin(draft, [-1, 0, 1]).all():
        raise ValueError("Недопустимая метка стороны героя")
    for side in [1, -1]:
        if not ((draft == side).sum(axis=1) == 5).all():
            raise ValueError("В каждой команде должно быть ровно пять героев")
    return winner, draft


def team_counts(draft, winner, side):
    # На диагонали число игр героя, вне диагонали — игр двух союзников.
    # Каждая матрица содержит не больше 102 944 единиц в столбце.
    team = (draft == side).astype(np.float64)
    won = team[winner == side]
    return [(block.T @ block).astype(np.int64) for block in (team, won)]


def summarize(frame, names):
    winner, draft = validate(frame)
    active = np.flatnonzero(draft.any(axis=0))
    ids = (active + 1).tolist()
    if not set(ids).issubset(names):
        raise ValueError("В справочнике отсутствует имя выбранного героя")
    draft = draft[:, active]
    data = dict(matches=len(frame), heroes=[names[i] for i in ids], sides={})
    tables = []
    for side, label in [(1, "Radiant"), (-1, "Dire")]:
        picks, wins = team_counts(draft, winner, side)
        data["sides"][label] = dict(victories=int((winner == side).sum()),
                                     picks=picks.tolist(), wins=wins.tolist())
        tables.append(pd.DataFrame(dict(hero_id=ids, hero=data["heroes"], side=label,
                                        games=picks.diagonal(), wins=wins.diagonal())))
    by_side = pd.concat(tables, ignore_index=True)
    overall = by_side.groupby(["hero_id", "hero"], as_index=False)[["games", "wins"]].sum()
    overall["side"] = "All"
    result = pd.concat([overall, by_side], ignore_index=True)
    result["losses"] = result.games - result.wins
    result["pick_pct"] = (100 * result.games / len(frame)).round(2)
    result["win_pct"] = (100 * result.wins / result.games.replace(0, np.nan)).round(2)
    return data, result


def build(out):
    data, stats = summarize(*load())
    out.mkdir(parents=True, exist_ok=True)
    stats.to_csv(out / "heroes.csv", index=False, encoding="utf-8-sig")
    html = (BASE / "dashboard.html").read_text(encoding="utf-8")
    payload = json.dumps(data, ensure_ascii=False, separators=(",", ":")).replace("<", r"\u003c")
    report = out / "index.html"
    report.write_text(html.replace("/*__STATS__*/null", payload), encoding="utf-8")
    print(f"Матчей: {data['matches']}, героев: {len(data['heroes'])}")
    print(stats[stats.side == "All"].nlargest(5, "games").to_string(index=False))
    print(report.resolve())
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--no-open", action="store_true", help="Не открывать браузер")
    args = parser.parse_args()
    result = build(BASE / "out")
    if not args.no_open:
        webbrowser.open(result.resolve().as_uri())

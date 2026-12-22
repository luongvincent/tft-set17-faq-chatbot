"""
Collect Set 18 ranked TFT matches for Challenger and Emerald players from the Riot API.
Resumable: rerun the same command and it skips work already on disk. Run from chatbot/:

  tft-faq-bot/venv/Scripts/python grpo/collect.py --since 2026-11-01
  tft-faq-bot/venv/Scripts/python grpo/collect.py --selftest        # offline check, no API calls

Stages: players (rank lists) -> match ids per player -> full matches (raw JSON) -> parsed rows.
Output (git-ignored, contains player IDs): data/raw/riot/
  players.json            puuid -> tier for every listed player
  ids/<puuid>.json        that player's recent match ids
  matches/<match_id>.json raw match JSON
  participants.jsonl      one row per player per kept game (no Riot names)

Riot dev keys allow 20 req/s and 100 req/2 min and expire 24h after (re)generation.
"""

import argparse
import json
import os
import sys
import time
import urllib.error
import urllib.request
from collections import deque
from datetime import datetime, timezone

from dotenv import load_dotenv

OUT = os.path.join("data", "raw", "riot")
PLATFORM = "https://na1.api.riotgames.com"
REGION = "https://americas.api.riotgames.com"
RANKED_QUEUE = 1100
SET_NUMBER = 18


class RateLimiter:
    """Sliding windows for every (limit, seconds) pair; blocks until a request is allowed."""

    def __init__(self, windows=((20, 1), (100, 120))):
        self.windows = [(n, s, deque()) for n, s in windows]

    def wait(self):
        while True:
            now = time.monotonic()
            delay = 0.0
            for n, s, q in self.windows:
                while q and now - q[0] >= s:
                    q.popleft()
                if len(q) >= n:
                    delay = max(delay, s - (now - q[0]) + 0.05)
            if delay <= 0:
                for _, _, q in self.windows:
                    q.append(now)
                return
            time.sleep(delay)


class Riot:
    def __init__(self, key):
        self.key = key
        self.limiter = RateLimiter()
        self.calls = 0

    def get(self, url, tries=5):
        for attempt in range(tries):
            self.limiter.wait()
            self.calls += 1
            # Cloudflare rejects urllib's default User-Agent with 403 (error 1010)
            req = urllib.request.Request(url, headers={"X-Riot-Token": self.key,
                                                       "User-Agent": "tft-research-collector/1.0"})
            try:
                with urllib.request.urlopen(req, timeout=30) as r:
                    return json.load(r)
            except urllib.error.HTTPError as e:
                if e.code == 429:
                    wait = int(e.headers.get("Retry-After", "10"))
                    print(f"  429 rate limited, sleeping {wait}s", flush=True)
                    time.sleep(wait)
                elif e.code in (500, 502, 503, 504):
                    time.sleep(2 ** attempt)
                elif e.code in (401, 403):
                    body = e.read()[:200].decode("utf-8", "replace")
                    sys.exit(f"HTTP {e.code} from Riot ({body.strip()}): key expired or invalid? "
                             "Regenerate it, update .env, rerun.")
                elif e.code == 404:
                    return None
                else:
                    raise
            except (urllib.error.URLError, TimeoutError):
                time.sleep(2 ** attempt)
        raise RuntimeError(f"giving up on {url}")


def save(path, obj):
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f)
    os.replace(tmp, path)  # atomic, so an interrupted run never leaves a half-written file


def load(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def get_players(api, n_challenger, n_emerald, emerald_division):
    path = os.path.join(OUT, "players.json")
    if os.path.exists(path):
        return load(path)
    players = {}
    chal = api.get(f"{PLATFORM}/tft/league/v1/challenger?queue=RANKED_TFT")
    for e in sorted(chal["entries"], key=lambda e: -e["leaguePoints"])[:n_challenger]:
        players[e["puuid"]] = "CHALLENGER"
    page, emerald = 1, 0
    while emerald < n_emerald:
        rows = api.get(f"{PLATFORM}/tft/league/v1/entries/EMERALD/{emerald_division}?page={page}")
        if not rows:
            break
        for e in rows:
            if emerald < n_emerald and e["puuid"] not in players and not e.get("inactive"):
                players[e["puuid"]] = "EMERALD"
                emerald += 1
        page += 1
    save(path, players)
    return players


def get_match_ids(api, players, per_player, since_ts):
    os.makedirs(os.path.join(OUT, "ids"), exist_ok=True)
    for i, puuid in enumerate(players, 1):
        path = os.path.join(OUT, "ids", f"{puuid}.json")
        if os.path.exists(path):
            continue
        ids = api.get(f"{REGION}/tft/match/v1/matches/by-puuid/{puuid}/ids?count={per_player}&startTime={since_ts}")
        save(path, ids or [])
        if i % 25 == 0:
            print(f"  ids: {i}/{len(players)} players", flush=True)
    ids = set()
    for puuid in players:
        ids.update(load(os.path.join(OUT, "ids", f"{puuid}.json")))
    return sorted(ids)


def get_matches(api, match_ids, max_matches):
    os.makedirs(os.path.join(OUT, "matches"), exist_ok=True)
    todo = [m for m in match_ids if not os.path.exists(os.path.join(OUT, "matches", f"{m}.json"))]
    if max_matches:
        have = len(match_ids) - len(todo)
        todo = todo[:max(0, max_matches - have)]
    start = time.monotonic()
    for i, m in enumerate(todo, 1):
        data = api.get(f"{REGION}/tft/match/v1/matches/{m}")
        if data is not None:
            save(os.path.join(OUT, "matches", f"{m}.json"), data)
        if i % 50 == 0:
            rate = i / (time.monotonic() - start) * 3600
            print(f"  matches: {i}/{len(todo)} ({rate:.0f}/h, about {(len(todo) - i) / rate:.1f}h left)", flush=True)


def parse_match(match, players, since_ts):
    """Rows for one match, or [] if it is not a Set 18 ranked game after --since."""
    info = match.get("info", {})
    if info.get("queue_id") != RANKED_QUEUE or info.get("tft_set_number") != SET_NUMBER:
        return []
    if info.get("game_datetime", 0) < since_ts * 1000:  # game_datetime is ms; game_version is unreadable ("?.?.?.?")
        return []
    # Lobby rank = tier(s) of our listed players in this game; ranked lobbies are roughly rank-matched.
    listed = {players[p["puuid"]] for p in info.get("participants", []) if p["puuid"] in players}
    lobby = listed.pop() if len(listed) == 1 else ("MIXED" if listed else None)
    rows = []
    for p in info.get("participants", []):
        rows.append({
            "match_id": match["metadata"]["match_id"],
            "game_datetime": info["game_datetime"],
            "puuid": p["puuid"],
            "tier": players.get(p["puuid"]),  # None = lobby-mate not in our lists; rank unknown
            "lobby": lobby,
            "placement": p["placement"],
            "level": p.get("level"),
            "last_round": p.get("last_round"),
            "traits": [{"name": t["name"], "tier": t.get("tier_current", 0), "units": t.get("num_units", 0)}
                       for t in p.get("traits", []) if t.get("tier_current", 0) > 0],
            "units": [{"id": u["character_id"], "star": u.get("tier"), "rarity": u.get("rarity"),
                       "items": u.get("itemNames", [])} for u in p.get("units", [])],
        })
    return rows


def write_rows(players, since_ts):
    folder = os.path.join(OUT, "matches")
    kept = skipped = 0
    out = os.path.join(OUT, "participants.jsonl")
    with open(out + ".tmp", "w", encoding="utf-8") as f:
        for name in sorted(os.listdir(folder)):
            if not name.endswith(".json"):
                continue
            rows = parse_match(load(os.path.join(folder, name)), players, since_ts)
            kept, skipped = (kept + 1, skipped) if rows else (kept, skipped + 1)
            for r in rows:
                f.write(json.dumps(r) + "\n")
    os.replace(out + ".tmp", out)
    return kept, skipped, out


def selftest():
    players = {"a": "CHALLENGER"}
    unit = {"character_id": "DA_18_Zyra", "tier": 2, "rarity": 3, "itemNames": ["DA_VoidStaff"]}
    part = lambda puuid, place: {"puuid": puuid, "placement": place, "level": 9, "last_round": 30, "units": [unit],
                                 "traits": [{"name": "X", "tier_current": 1, "num_units": 3},
                                            {"name": "Off", "tier_current": 0, "num_units": 1}],
                                 "riotIdGameName": "secret"}
    good = {"metadata": {"match_id": "NA1_1"},
            "info": {"queue_id": 1100, "tft_set_number": 18, "game_datetime": 2_000_000_000_000,
                     "participants": [part("a", 1), part("b", 8)]}}
    rows = parse_match(good, players, since_ts=1_000_000_000)
    assert len(rows) == 2 and rows[0]["tier"] == "CHALLENGER" and rows[1]["tier"] is None
    assert rows[0]["lobby"] == rows[1]["lobby"] == "CHALLENGER"  # lobby-mate inherits the lobby rank
    mixed = parse_match(good, {"a": "CHALLENGER", "b": "EMERALD"}, since_ts=1_000_000_000)
    assert {r["lobby"] for r in mixed} == {"MIXED"}
    assert rows[0]["traits"] == [{"name": "X", "tier": 1, "units": 3}]  # inactive trait dropped
    assert rows[0]["units"][0]["items"] == ["DA_VoidStaff"]
    assert "secret" not in json.dumps(rows)  # Riot names never written
    for bad in ({"queue_id": 1090}, {"tft_set_number": 17}, {"game_datetime": 1}):
        m = json.loads(json.dumps(good)); m["info"].update(bad)
        assert parse_match(m, players, since_ts=1_000_000_000) == [], bad

    lim = RateLimiter(windows=((3, 0.3),))
    t = time.monotonic()
    for _ in range(4):
        lim.wait()
    assert time.monotonic() - t >= 0.29, "4th call should wait for the 0.3s window"
    print("selftest passed")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--since", help="keep games on/after this date (YYYY-MM-DD, UTC); use the latest patch date")
    ap.add_argument("--challenger", type=int, default=250, help="top Challenger players by LP")
    ap.add_argument("--emerald", type=int, default=250, help="active Emerald players")
    ap.add_argument("--emerald-division", default="I", choices=["I", "II", "III", "IV"])
    ap.add_argument("--ids-per-player", type=int, default=20)
    ap.add_argument("--max-matches", type=int, default=0, help="cap on stored matches (0 = no cap)")
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()

    if args.selftest:
        return selftest()
    if not args.since:
        ap.error("--since is required (latest patch date, so all games share one balance state)")
    since_ts = int(datetime.strptime(args.since, "%Y-%m-%d").replace(tzinfo=timezone.utc).timestamp())

    load_dotenv(".env")
    key = os.environ.get("RIOT_API_KEY")
    if not key:
        sys.exit("RIOT_API_KEY missing from .env")
    os.makedirs(OUT, exist_ok=True)
    api = Riot(key)

    players = get_players(api, args.challenger, args.emerald, args.emerald_division)
    tiers = {t: list(players.values()).count(t) for t in set(players.values())}
    print(f"players: {tiers}", flush=True)
    ids = get_match_ids(api, players, args.ids_per_player, since_ts)
    print(f"unique match ids: {len(ids)}", flush=True)
    get_matches(api, ids, args.max_matches)
    kept, skipped, out = write_rows(players, since_ts)
    print(f"done: {kept} matches kept, {skipped} skipped (wrong queue/set/date) -> {out} ({api.calls} API calls)")


if __name__ == "__main__":
    main()

# scripts/fetch_current.py

import os, sys, requests, time, json
from pathlib import Path

# Ensure src/ is importable if running directly
sys.path.append(os.path.dirname(os.path.dirname(__file__)))

from src.utils import save_json, DATA_DIR

BASE = "https://fantasy.premierleague.com/api/"

def get_json(endpoint):
    url = BASE + endpoint.lstrip("/")
    r = requests.get(url, timeout=30)
    r.raise_for_status()
    time.sleep(0.2) 
    return r.json()

def fetch_bootstrap():
    j = get_json("bootstrap-static/")
    save_json(j, DATA_DIR / "raw" / "bootstrap-static.json")
    return j

def fetch_element_summary(pid: int):
    j = get_json(f"element-summary/{pid}/")
    save_json(j, DATA_DIR / "raw" / "element-summary" / f"{pid}.json")
    return j

def main():
    print("Fetching bootstrap-static…")
    bootstrap = fetch_bootstrap()
    print("Saved bootstrap-static.json")

    players = bootstrap["elements"]
    print(f"Found {len(players)} players")

    # Fetch each player's summary 
    for p in players:
        pid = p["id"]
        name = p["web_name"]
        path = DATA_DIR / "raw" / "element-summary" / f"{pid}.json"
        if path.exists():
            continue  # skip if already saved
        print(f"Fetching {name} (id={pid})")
        fetch_element_summary(pid)

    print("Data Fetched")

if __name__ == "__main__":
    main()

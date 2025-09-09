import requests, time
from .utils import save_json, DATA_DIR

BASE = "https://fantasy.premierleague.com/api/"

def get_json(endpoint):
    r = requests.get(BASE+endpoint, timeout=30)
    r.raise_for_status()
    time.sleep(0.2)
    return r.json()

def fetch_bootstrap():
    j = get_json("bootstrap-static/"); save_json(j, DATA_DIR/"bootstrap-static.json"); return j

# scripts/optimise_squad.py
"""
Optimise a 15-man FPL squad to maximise predicted points under constraints:
- Budget (default: 100.0)
- 2 GK, 5 DEF, 5 MID, 3 FWD (element_type: 1,2,3,4)
- Max 3 players per real club/team

Outputs:
- data/optimised/squad.csv
"""

import os, sys, json, argparse
from pathlib import Path

# Make src/ importable when running directly
sys.path.append(os.path.dirname(os.path.dirname(__file__)))

import pandas as pd
import numpy as np
import joblib
import pulp

from src.utils import DATA_DIR, load_json

RAW_DIR = DATA_DIR / "raw"
OUT_DIR = DATA_DIR / "optimised"
OUT_DIR.mkdir(parents=True, exist_ok=True)

MODEL_PATH = DATA_DIR / "models" / "lgbm_baseline.pkl"
BOOTSTRAP_PATH = RAW_DIR / "bootstrap-static.json"
ELEM_DIR = RAW_DIR / "element-summary"

# Base features used at inference (must align with training; we’ll auto-align by reading model feature names)
BASE_FEATS = ["pts_l4", "min_l4", "now_cost", "element_type", "team", "was_home"]
FIXED_OPP_FEATS = [f"opp_{i}" for i in range(1, 21)]

def _require_paths():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Missing model at {MODEL_PATH}. Train first: python scripts/train_baseline.py")
    if not BOOTSTRAP_PATH.exists():
        raise FileNotFoundError(f"Missing {BOOTSTRAP_PATH}. Fetch first: python scripts/fetch_current.py")
    if not ELEM_DIR.exists() or len(list(ELEM_DIR.glob('*.json'))) == 0:
        raise FileNotFoundError(f"No per-player summaries in {ELEM_DIR}. Run scripts/fetch_current.py")

def load_players():
    j = load_json(BOOTSTRAP_PATH)
    return pd.DataFrame(j["elements"]), pd.DataFrame(j["teams"]), pd.DataFrame(j["events"])

def last4_mean(s: pd.Series) -> float:
    s = pd.to_numeric(s, errors="coerce").dropna()
    if s.empty: return 0.0
    return float(s.tail(4).mean())

def build_row_for_player(pid: int, players_df: pd.DataFrame) -> dict | None:
    pfile = ELEM_DIR / f"{pid}.json"
    if not pfile.exists(): return None
    j = json.loads(pfile.read_text())

    hist = pd.DataFrame(j.get("history", []))
    fut  = pd.DataFrame(j.get("fixtures", []))
    if hist.empty: return None

    pts_l4 = last4_mean(hist["total_points"])
    min_l4 = last4_mean(hist["minutes"])

    opp_team_id, was_home_next = None, None
    if not fut.empty:
        fut = fut.sort_values("event")
        f = fut.iloc[0]
        is_home = f.get("is_home")
        team_h, team_a = f.get("team_h"), f.get("team_a")
        if is_home is not None and team_h is not None and team_a is not None:
            opp_team_id = int(team_a) if bool(is_home) else int(team_h)
            was_home_next = 1 if bool(is_home) else 0

    if opp_team_id is None or was_home_next is None:
        last = hist.iloc[-1]
        opp_team_id = int(last.get("opponent_team") or 0)
        was_home_next = 1 if bool(last.get("was_home", False)) else 0

    p = players_df.loc[players_df["id"] == pid].iloc[0]
    row = {
        "player_id": int(pid),
        "web_name": str(p["web_name"]),
        "now_cost": float(p["now_cost"]),   # tenths of £m
        "element_type": int(p["element_type"]),  # 1 GK, 2 DEF, 3 MID, 4 FWD
        "team": int(p["team"]),
        "pts_l4": float(pts_l4),
        "min_l4": float(min_l4),
        "was_home": int(was_home_next),
    }
    for col in FIXED_OPP_FEATS:
        row[col] = 0
    if 1 <= int(opp_team_id) <= 20:
        row[f"opp_{int(opp_team_id)}"] = 1
    return row

def build_prediction_table(players_df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for pid in players_df["id"].tolist():
        try:
            r = build_row_for_player(int(pid), players_df)
            if r is not None:
                rows.append(r)
        except Exception:
            continue
    if not rows:
        return pd.DataFrame(columns=["player_id","web_name"] + BASE_FEATS + FIXED_OPP_FEATS)
    X = pd.DataFrame(rows)
    for c in BASE_FEATS + FIXED_OPP_FEATS:
        if c not in X.columns:
            X[c] = 0
    return X

def align_to_model_features(feats: pd.DataFrame, model) -> pd.DataFrame:
    model_features = None
    if hasattr(model, "booster_"):
        try:
            model_features = list(model.booster_.feature_name())
        except Exception:
            model_features = None
    if model_features is None:
        model_features = getattr(model, "feature_name_", None)
    if model_features is None:
        raise RuntimeError("Could not read feature names from model.")
    for col in model_features:
        if col not in feats.columns:
            feats[col] = 0
    feats = feats[model_features]
    return feats

def optimise_squad(df: pd.DataFrame, budget: float = 100.0):
    """
    df must contain: player_id, web_name, element_type, team, now_cost, pred_pts
    Budget in £m (e.g., 100.0). now_cost is in tenths (e.g., 45 = £4.5m).
    """
    df = df.copy()
    df["cost_m"] = df["now_cost"] / 10.0

    # Decision vars
    x = {i: pulp.LpVariable(f"x_{i}", lowBound=0, upBound=1, cat="Binary") for i in df.index}

    prob = pulp.LpProblem("FPL_Squad_Optimisation", pulp.LpMaximize)
    prob += pulp.lpSum(df.loc[i, "pred_pts"] * x[i] for i in df.index)

    # Constraints
    # Budget
    prob += pulp.lpSum(df.loc[i, "cost_m"] * x[i] for i in df.index) <= budget
    # Squad size 15
    prob += pulp.lpSum(x[i] for i in df.index) == 15
    # Positions: 2 GK, 5 DEF, 5 MID, 3 FWD
    pos_target = {1:2, 2:5, 3:5, 4:3}
    for p, cnt in pos_target.items():
        prob += pulp.lpSum(x[i] for i in df.index if int(df.loc[i, "element_type"]) == p) == cnt
    # Max 3 per club
    for t in df["team"].unique():
        prob += pulp.lpSum(x[i] for i in df.index if int(df.loc[i, "team"]) == int(t)) <= 3

    # Solve
    prob.solve(pulp.PULP_CBC_CMD(msg=False))

    chosen_idx = [i for i in df.index if x[i].value() == 1]
    chosen = df.loc[chosen_idx].copy()
    total_pts = float(sum(chosen["pred_pts"]))
    total_cost = float(round(chosen["cost_m"].sum(), 1))

    return chosen, total_pts, total_cost

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--budget", type=float, default=100.0, help="Budget in £m (e.g. 100.0)")
    args = ap.parse_args()

    _require_paths()
    players, teams, events = load_players()
    model = joblib.load(MODEL_PATH)

    # Build features + predict
    X = build_prediction_table(players)
    feats = X[BASE_FEATS + FIXED_OPP_FEATS].copy().fillna(0)
    feats = align_to_model_features(feats, model)
    X["pred_pts"] = model.predict(feats)

    # Optimise
    keep = X[["player_id","web_name","element_type","team","now_cost","pred_pts"]].copy()
    chosen, total_pts, total_cost = optimise_squad(keep, budget=args.budget)

    # Output
    pos_map = {1:"GK", 2:"DEF", 3:"MID", 4:"FWD"}
    chosen["pos"] = chosen["element_type"].map(pos_map)
    chosen["cost_m"] = chosen["now_cost"] / 10.0
    cols_out = ["web_name","pos","team","cost_m","pred_pts","player_id"]
    print(chosen.sort_values(["pos","pred_pts"], ascending=[True, False])[cols_out].to_string(index=False))
    print(f"\nTotal predicted points: {total_pts:.2f} | Cost: £{total_cost:.1f}m | Budget: £{args.budget:.1f}m")

    save_path = OUT_DIR / "squad.csv"
    chosen.sort_values(["pos","pred_pts"], ascending=[True, False]).to_csv(save_path, index=False)
    print(f"✅ Saved: {save_path}")

if __name__ == "__main__":
    main()

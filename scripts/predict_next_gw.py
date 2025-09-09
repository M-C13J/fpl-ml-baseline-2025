# scripts/predict_next_gw.py
"""
Predict next-GW points and rank best-value players (points per million).

Requires:
- data/models/lgbm_baseline.pkl  (from scripts/train_baseline.py)
- data/raw/bootstrap-static.json
- data/raw/element-summary/<player_id>.json  (fetched by scripts/fetch_current.py)

Outputs:
- data/preds/top_value_players.csv
- Prints the top 20 to console
"""

import os, sys, json
from pathlib import Path

# Make src/ importable when running directly
sys.path.append(os.path.dirname(os.path.dirname(__file__)))

import pandas as pd
import numpy as np
import joblib

from src.utils import DATA_DIR, load_json

RAW_DIR = DATA_DIR / "raw"
PRED_DIR = DATA_DIR / "preds"
PRED_DIR.mkdir(parents=True, exist_ok=True)

MODEL_PATH = DATA_DIR / "models" / "lgbm_baseline.pkl"
BOOTSTRAP_PATH = RAW_DIR / "bootstrap-static.json"
ELEM_DIR = RAW_DIR / "element-summary"

# Base features we (try to) build at inference
BASE_FEATS = ["pts_l4", "min_l4", "now_cost", "element_type", "team", "was_home"]
# A fixed set of opponent one-hots (1..20). If the model used a slightly different set,
# we will still align to the model's exact feature list before prediction.
FIXED_OPP_FEATS = [f"opp_{i}" for i in range(1, 21)]

def _require_paths():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Missing model at {MODEL_PATH}. Train first: python scripts/train_baseline.py")
    if not BOOTSTRAP_PATH.exists():
        raise FileNotFoundError(f"Missing {BOOTSTRAP_PATH}. Fetch first: python scripts/fetch_current.py")
    if not ELEM_DIR.exists() or len(list(ELEM_DIR.glob("*.json"))) == 0:
        raise FileNotFoundError(f"No per-player summaries in {ELEM_DIR}. Run scripts/fetch_current.py")

def load_players():
    j = load_json(BOOTSTRAP_PATH)
    return pd.DataFrame(j["elements"]), pd.DataFrame(j["teams"]), pd.DataFrame(j["events"])

def last4_mean(s: pd.Series) -> float:
    s = pd.to_numeric(s, errors="coerce").dropna()
    if s.empty:
        return 0.0
    tail = s.tail(4)
    return float(tail.mean()) if not tail.empty else 0.0

def build_row_for_player(pid: int, players_df: pd.DataFrame) -> dict | None:
    pfile = ELEM_DIR / f"{pid}.json"
    if not pfile.exists():
        return None
    j = json.loads(pfile.read_text())

    hist = pd.DataFrame(j.get("history", []))
    fut  = pd.DataFrame(j.get("fixtures", []))
    if hist.empty:
        return None

    # Rolling features from the most recent completed matches
    pts_l4 = last4_mean(hist["total_points"])
    min_l4 = last4_mean(hist["minutes"])

    # Upcoming opponent + home/away
    opp_team_id = None
    was_home_next = None
    if not fut.empty:
        fut = fut.sort_values("event")
        f = fut.iloc[0]
        is_home = f.get("is_home")
        team_h = f.get("team_h")
        team_a = f.get("team_a")
        if is_home is not None and team_h is not None and team_a is not None:
            opp_team_id = int(team_a) if bool(is_home) else int(team_h)
            was_home_next = 1 if bool(is_home) else 0

    # If no future fixture (edge cases), fallback to last played
    if opp_team_id is None or was_home_next is None:
        last = hist.iloc[-1]
        opp_team_id = int(last.get("opponent_team") or 0)
        was_home_next = 1 if bool(last.get("was_home", False)) else 0

    # Static player fields
    p = players_df.loc[players_df["id"] == pid].iloc[0]
    row = {
        "player_id": int(pid),
        "web_name": str(p["web_name"]),
        "now_cost": float(p["now_cost"]),
        "element_type": int(p["element_type"]),
        "team": int(p["team"]),
        "pts_l4": float(pts_l4),
        "min_l4": float(min_l4),
        "was_home": int(was_home_next),
    }

    # Opponent one-hots (1..20)
    for col in FIXED_OPP_FEATS:
        row[col] = 0
    if isinstance(opp_team_id, int) and 1 <= opp_team_id <= 20:
        row[f"opp_{opp_team_id}"] = 1
    else:
        # Unknown / out-of-range opponent → keep all zeros (neutral)
        pass

    return row

def build_prediction_table(players_df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for pid in players_df["id"].tolist():
        try:
            r = build_row_for_player(int(pid), players_df)
            if r is not None:
                rows.append(r)
        except Exception:
            # Be robust to odd player files
            continue
    if not rows:
        return pd.DataFrame(columns=["player_id","web_name"] + BASE_FEATS + FIXED_OPP_FEATS)
    X = pd.DataFrame(rows)
    # Ensure expected columns exist
    for c in BASE_FEATS + FIXED_OPP_FEATS:
        if c not in X.columns:
            X[c] = 0
    return X

def align_to_model_features(feats: pd.DataFrame, model) -> pd.DataFrame:
    """
    Ensure feats has exactly the same columns (order and names) as used in training.
    Adds any missing columns as zeros and drops any extras.
    """
    # Try both modern and older LightGBM attribute styles
    model_features = None
    if hasattr(model, "booster_"):
        try:
            model_features = list(model.booster_.feature_name())
        except Exception:
            model_features = None
    if model_features is None:
        model_features = getattr(model, "feature_name_", None)
    if model_features is None:
        raise RuntimeError("Could not read feature names from model; retrain the model with LightGBM >= 3.3.")

    # Add missing columns as zeros
    for col in model_features:
        if col not in feats.columns:
            feats[col] = 0

    # Drop extras and reorder to exact training order
    feats = feats[model_features]
    return feats

def main():
    _require_paths()
    players, teams, events = load_players()
    model = joblib.load(MODEL_PATH)

    X = build_prediction_table(players)
    if X.empty:
        raise RuntimeError("No prediction rows built. Check element-summary files.")

    # Build feature frame and align to model's training features
    feats = X[BASE_FEATS + FIXED_OPP_FEATS].copy().fillna(0)
    feats = align_to_model_features(feats, model)

    # Predict next-GW points
    X["pred_pts"] = model.predict(feats)

    # Value metric: points per million (FPL cost is stored as tenths)
    cost_m = (X["now_cost"] / 10.0).replace(0, np.nan)
    X["ppm"] = X["pred_pts"] / cost_m

    # Output
    cols_out = ["player_id", "web_name", "pred_pts", "ppm", "now_cost", "element_type", "team"]
    out = X[cols_out].sort_values(["ppm", "pred_pts"], ascending=False)

    save_path = PRED_DIR / "top_value_players.csv"
    out.to_csv(save_path, index=False)

    print(out.head(20).to_string(index=False))
    print(f"\n✅ Saved predictions to {save_path}")

if __name__ == "__main__":
    main()

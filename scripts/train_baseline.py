# scripts/train_baseline.py

import os, sys, json
from pathlib import Path

# Make src/ importable when running as a script
sys.path.append(os.path.dirname(os.path.dirname(__file__)))

import pandas as pd
import numpy as np
from tqdm import tqdm
from lightgbm import LGBMRegressor
from sklearn.metrics import mean_absolute_error
import joblib

from src.utils import DATA_DIR, load_json

RAW_DIR = DATA_DIR / "raw"
MODELS_DIR = DATA_DIR / "models"
MODELS_DIR.mkdir(parents=True, exist_ok=True)

BOOTSTRAP_PATH = RAW_DIR / "bootstrap-static.json"
ELEM_DIR = RAW_DIR / "element-summary"

def _require_paths():
    if not BOOTSTRAP_PATH.exists():
        raise FileNotFoundError(
            f"Missing {BOOTSTRAP_PATH}. Run: python scripts/fetch_current.py"
        )
    if not ELEM_DIR.exists() or len(list(ELEM_DIR.glob("*.json"))) == 0:
        raise FileNotFoundError(
            f"No per-player summaries found in {ELEM_DIR}. "
            "Run: python scripts/fetch_current.py (it fetches element summaries)."
        )

def load_players():
    j = load_json(BOOTSTRAP_PATH)
    return pd.DataFrame(j["elements"]), pd.DataFrame(j["teams"]), pd.DataFrame(j["events"])

def build_history_table(players_df: pd.DataFrame) -> pd.DataFrame:
    frames = []
    for pid in tqdm(players_df["id"].tolist(), desc="Loading player histories"):
        pfile = ELEM_DIR / f"{pid}.json"
        if not pfile.exists():
            continue
        j = json.loads(pfile.read_text())
        hist = pd.DataFrame(j.get("history", []))
        if hist.empty:
            continue
        hist["player_id"] = pid
        frames.append(hist)
    if not frames:
        return pd.DataFrame()
    hist_all = pd.concat(frames, ignore_index=True)
    hist_all = hist_all.sort_values(["player_id", "round"])
    return hist_all

def engineer_features(hist: pd.DataFrame, players: pd.DataFrame) -> pd.DataFrame:
    X = hist.copy()

    # Rolling last-4 for points and minutes (per player)
    X["pts_l4"] = (
        X.groupby("player_id")["total_points"]
        .rolling(4, min_periods=1)
        .mean()
        .reset_index(level=0, drop=True)
    )
    X["min_l4"] = (
        X.groupby("player_id")["minutes"]
        .rolling(4, min_periods=1)
        .mean()
        .reset_index(level=0, drop=True)
    )

    # Label: next GW points for that player
    X["label_next"] = X.groupby("player_id")["total_points"].shift(-1)

    # Attach static player info for features
    keep_cols = ["id","web_name","now_cost","element_type","team",
                 "chance_of_playing_next_round","status"]
    X = X.merge(players[keep_cols], left_on="player_id", right_on="id", how="left")

    # Very light "opponent difficulty" proxy:
    # The per-history row has opponent_team + was_home; map that to team strength via team strength fields if desired.
    # For the baseline, we'll use opponent_team as a categorical proxy (one-hot).
    X["opp_team"] = X["opponent_team"].astype("Int64")
    # One-hot encode opponent team (1..20) to avoid leakage from label into features.
    opp_dummies = pd.get_dummies(X["opp_team"], prefix="opp", dummy_na=False)
    X = pd.concat([X, opp_dummies], axis=1)

    return X

def time_aware_holdout(X: pd.DataFrame, feature_cols):
    # Sort by (round, player) to simulate chronological split
    X = X.sort_values(["round", "player_id"]).reset_index(drop=True)
    X = X.dropna(subset=feature_cols + ["label_next"])

    split_idx = int(len(X) * 0.8)
    X_train, X_test = X.iloc[:split_idx], X.iloc[split_idx:]

    y_train = X_train["label_next"].astype(float)
    y_test  = X_test["label_next"].astype(float)

    return X_train, y_train, X_test, y_test

def main():
    _require_paths()
    players, teams, events = load_players()
    hist = build_history_table(players)

    if hist.empty:
        raise RuntimeError("No player history rows loaded. Check your element-summary files.")

    X = engineer_features(hist, players)

    # Feature set (keep it simple for the baseline)
    base_feats = ["pts_l4", "min_l4", "now_cost", "element_type", "team", "was_home"]
    opp_feats = [c for c in X.columns if c.startswith("opp_")]
    feature_cols = base_feats + opp_feats

    # Fill very light NA (e.g., chance_of_playing not used in baseline yet)
    X[base_feats] = X[base_feats].fillna(0)

    X_train, y_train, X_test, y_test = time_aware_holdout(X, feature_cols)

    model = LGBMRegressor(
        n_estimators=600,
        learning_rate=0.05,
        subsample=0.9,
        colsample_bytree=0.8,
        random_state=42,
    )
    model.fit(X_train[feature_cols], y_train)

    preds = model.predict(X_test[feature_cols])
    mae = mean_absolute_error(y_test, preds)

    # Save model + eval
    model_path = MODELS_DIR / "lgbm_baseline.pkl"
    joblib.dump(model, model_path)

    eval_path = MODELS_DIR / "eval_holdout.csv"
    out_eval = X_test[["player_id","web_name","round"]].copy()
    out_eval["y_true"] = y_test.values
    out_eval["y_pred"] = preds
    out_eval.to_csv(eval_path, index=False)

    print(f"Trained baseline LightGBM. Holdout MAE = {mae:.3f}")
    print(f"Model saved to: {model_path}")
    print(f"Eval CSV saved to: {eval_path}")

if __name__ == "__main__":
    main()

# FPL ML Baseline 2025/26

This project is a **machine learning baseline** for Fantasy Premier League (FPL) 2025/26.  
It trains a lightweight model on FPL’s public API data to predict **next Gameweek (GW) points**, ranks players by **value (points per million)**, and even suggests **transfers** through a Streamlit web app.

---

## ✨ Features
- **Data ingestion** from FPL’s public API (`bootstrap-static`, `element-summary`, `fixtures`, etc.)
- **Feature engineering**: rolling last-4 averages, minutes, fixture difficulty, opponent one-hot encoding.
- **Model**: LightGBM regression to predict next-GW points.
- **Value ranking**: points per million (PPM) metric to highlight bargains.
- **Squad optimisation**: ILP solver to pick the best 15-man squad under budget & constraints (2 GK, 5 DEF, 5 MID, 3 FWD, ≤3 per club).
- **Streamlit web app**: explore top picks, upload/select your current squad, and get **transfer suggestions**.

---

## ⚙️ How to run
- **Fetch Data** first fetch the data from the FPL API, with all the player data, this only needs to be run once
- **Train the model** with the data we can train the model with the data we fetched
- **Predict the next GW** Now we can predict the next gw and the stats that could occur for each player
- **Optimise Squad** Here we can optimise the squad to the budget, although the budget should always be maxed out for best results.
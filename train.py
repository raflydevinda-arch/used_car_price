"""Train the used-car price model and save it to model.joblib."""
import re, json
import numpy as np, pandas as pd, joblib
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import RidgeCV
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import KFold, cross_val_predict, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

REF_YEAR = 2026
FEATURES_BIN = ["rear camera", "sun roof", "auto retract mirror", "electric parking brake",
                "map navigator", "vehicle stability control", "keyless push start",
                "sports mode", "360 camera view", "power sliding door", "auto cruise control"]
CAT = ["brand", "model", "car name", "location", "transmission", "plate type"]
NUM = ["age", "mileage_km", "engine_cc"] + FEATURES_BIN


def prepare(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    name = df["car name"].str.strip().str.upper()
    out["car name"] = name
    out["brand"] = df["brand"]
    out["model"] = name.str.split().str[0]
    out["engine_cc"] = name.str.extract(r"(\d\.\d)\s*$")[0].astype(float).fillna(1.3) * 1000
    out["age"] = REF_YEAR - df["year"]
    # CSV stores mileage like "10.508" meaning 10,508 km (dot = thousands separator)
    out["mileage_km"] = df["mileage (km)"] * 1000
    for c in ["location", "transmission", "plate type"]:
        out[c] = df[c]
    for c in FEATURES_BIN:
        out[c] = df[c]
    return out[CAT + NUM]


def make_pipe(model):
    pre = ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="ignore"), CAT),
        ("num", StandardScaler(), NUM)])
    return Pipeline([("pre", pre), ("m", model)])


if __name__ == "__main__":
    raw = pd.read_csv("used_car.csv")
    X = prepare(raw)
    y = np.log(raw["price (Rp)"])   # NOTE: 'instalment' is deliberately NOT used (it's ~2.04% of price = leakage)

    candidates = {
        "Ridge": make_pipe(RidgeCV(alphas=np.logspace(-2, 2, 20))),
        "RandomForest": make_pipe(RandomForestRegressor(500, min_samples_leaf=1, random_state=0, n_jobs=-1)),
        "GradientBoosting": make_pipe(GradientBoostingRegressor(n_estimators=600, learning_rate=0.03,
                                                                max_depth=3, subsample=0.8, random_state=0)),
    }
    kf = KFold(5, shuffle=True, random_state=0)
    results = {}
    for n, p in candidates.items():
        pred = cross_val_predict(p, X, y, cv=kf)
        results[n] = dict(MAE_Rp=float(mean_absolute_error(np.exp(y), np.exp(pred))),
                          R2=float(r2_score(np.exp(y), np.exp(pred))),
                          MAPE=float(np.mean(np.abs(np.exp(pred) / np.exp(y) - 1))))
        print(n, results[n])
    best = min(results, key=lambda k: results[k]["MAE_Rp"])
    print("best:", best)
    final = candidates[best].fit(X, y)
    # residual spread (log-space) for a price range shown in the app
    resid = y - cross_val_predict(candidates[best], X, y, cv=kf)
    meta = dict(best=best, results=results, resid_std=float(resid.std()),
                brands=sorted(raw.brand.unique()),
                cars=raw.groupby("brand")["car name"].apply(lambda s: sorted(s.unique())).to_dict(),
                locations=sorted(raw.location.unique()),
                year_min=int(raw.year.min()), year_max=int(raw.year.max()),
                n_rows=len(raw))
    joblib.dump(dict(model=final, meta=meta), "model.joblib")
    json.dump(results, open("metrics.json", "w"), indent=2)

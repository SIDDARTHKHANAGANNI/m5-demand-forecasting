import numpy as np
import pandas as pd
import lightgbm as lgb

from src.features import build_features
from src.metrics import wape, bias

H = 28
N_FOLDS = 4
TOP_N = 100  # same 100 items as the Prophet comparison

df = pd.read_parquet("results/clean_ca1.parquet")
df, FEATS, CATS = build_features(df)

LAST = int(df["d_num"].max())
cutoffs = [LAST - H * i for i in range(N_FOLDS, 0, -1)]
top_ids = set(df.groupby("id")["sales"].sum().nlargest(TOP_N).index)

PARAMS = dict(objective="regression", learning_rate=0.03, num_leaves=31,
              min_data_in_leaf=100, feature_fraction=0.8,
              bagging_fraction=0.8, bagging_freq=1, verbose=-1, seed=42)

parts = []
for c in cutoffs:
    tr = df[(df["d_num"] <= c) & df["lag_56"].notna()]
    fit = tr[tr["d_num"] <= c - H]
    val = tr[tr["d_num"] > c - H]
    te = df[(df["d_num"] > c) & (df["d_num"] <= c + H)]

    dtr = lgb.Dataset(fit[FEATS], fit["sales"], categorical_feature=CATS)
    dva = lgb.Dataset(val[FEATS], val["sales"], categorical_feature=CATS, reference=dtr)
    m = lgb.train(PARAMS, dtr, num_boost_round=2000, valid_sets=[dva],
                  callbacks=[lgb.early_stopping(50), lgb.log_evaluation(0)])

    out = te[["id", "d_num", "sales"]].rename(columns={"sales": "actual"}).copy()
    out["lgbm"] = np.clip(m.predict(te[FEATS], num_iteration=m.best_iteration), 0, None)

    hist = df[(df["d_num"] > c - 28) & (df["d_num"] <= c)]
    out["ma28"] = out["id"].map(hist.groupby("id")["sales"].mean())
    out["blend"] = 0.5 * out["lgbm"] + 0.5 * out["ma28"]
    out["fold"] = c
    parts.append(out)
    print("fold", c, "done, iters", m.best_iteration)

preds = pd.concat(parts, ignore_index=True)
preds = preds[preds["id"].isin(top_ids)]

rows = []
for model in ["lgbm", "ma28", "blend"]:
    for fold, x in preds.groupby("fold"):
        rows.append({"model": model, "fold": fold,
                     "wape": wape(x["actual"], x[model]),
                     "bias": bias(x["actual"], x[model])})
res = pd.DataFrame(rows)
res.to_csv("results/backtest_metrics.csv", index=False)
print(res.groupby("model")[["wape", "bias"]].mean().round(4))
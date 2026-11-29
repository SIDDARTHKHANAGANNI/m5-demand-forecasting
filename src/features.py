import pandas as pd


def build_features(df):
    df = df.copy()
    for c in ["id", "item_id", "dept_id", "cat_id"]:
        df[c] = df[c].astype(str)
    df = df.sort_values(["id", "d_num"]).reset_index(drop=True)

    g = df.groupby("id")["sales"]
    for L in [28, 35, 42, 49, 56, 364]:
        df[f"lag_{L}"] = g.shift(L)

    s28 = g.shift(28)
    for w in [7, 28, 56]:
        df[f"rmean_{w}"] = s28.groupby(df["id"]).transform(lambda x: x.rolling(w).mean())
    df["rstd_28"] = s28.groupby(df["id"]).transform(lambda x: x.rolling(28).std())
    df["rmean_wd"] = df[["lag_28", "lag_35", "lag_42", "lag_49"]].mean(axis=1)
    df["ratio_wd"] = df["rmean_wd"] / (df["rmean_28"] + 0.1)

    df["price_rel"] = df["sell_price"] / df.groupby("id")["sell_price"].transform("mean")
    df["price_chg"] = df["sell_price"] / df.groupby("id")["sell_price"].shift(7) - 1
    df["dom"] = df["date"].dt.day
    df["woy"] = df["date"].dt.isocalendar().week.astype(int)
    df["event"] = df["event_name_1"].fillna("none")
    for c in ["item_id", "dept_id", "cat_id", "event"]:
        df[c + "_c"] = df[c].astype("category").cat.codes

    cats = ["item_id_c", "dept_id_c", "cat_id_c", "event_c"]
    feats = cats + ["wday", "month", "dom", "woy", "snap_CA",
                    "sell_price", "price_rel", "price_chg",
                    "lag_28", "lag_35", "lag_42", "lag_49", "lag_56", "lag_364",
                    "rmean_7", "rmean_28", "rmean_56", "rstd_28",
                    "rmean_wd", "ratio_wd"]
    return df, feats, cats
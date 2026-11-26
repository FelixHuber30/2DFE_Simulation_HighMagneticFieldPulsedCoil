"""Material tables for the GUI: shipped values + the user's own rows (user folder), merge by key, save, check."""
import os

import pandas as pd

import coilsim.materials as M


def shipped_df(table):
    return pd.read_csv(os.path.join(M.DATA_DIR, table), dtype=str, keep_default_na=False)


def user_path(table):
    return os.path.join(M.USER_DATA_DIR, table)


def merged_df(table):
    ship = shipped_df(table)
    cols = list(ship.columns)
    rows = {r["key"]: dict(r, origin="shipped") for r in ship.to_dict("records")}
    if os.path.exists(user_path(table)):
        user = pd.read_csv(user_path(table), dtype=str, keep_default_na=False)
        for c in user.columns:
            if c not in cols:
                cols.append(c)
        for r in user.to_dict("records"):
            if r.get("key", "").strip():
                rows[r["key"]] = dict(r, origin="yours (changed)" if r["key"] in rows else "yours (new)")
    df = pd.DataFrame(list(rows.values())).reindex(columns=["origin"] + cols).fillna("")
    return df, cols


def save_user_rows(table, df, cols):
    """keep only the rows that differ from the shipped file (changed or new) -> user folder; check that the database loads"""
    ship = {r["key"]: r for r in shipped_df(table).to_dict("records")}
    keep = []
    for r in df.drop(columns=["origin"], errors="ignore").fillna("").astype(str).to_dict("records"):
        k = r.get("key", "").strip()
        if not k:
            continue
        r = {c: str(r.get(c, "")).strip() for c in cols}
        if k not in ship or any(str(ship[k].get(c, "")).strip() != r[c] for c in cols):
            keep.append(r)
    path = user_path(table)
    old = open(path, "rb").read() if os.path.exists(path) else None
    os.makedirs(M.USER_DATA_DIR, exist_ok=True)
    if keep:
        pd.DataFrame(keep, columns=cols).to_csv(path, index=False)
    elif os.path.exists(path):
        os.remove(path)
    try:
        M.load_database()
        return True, f"saved {len(keep)} row(s) to {path}"
    except Exception as e:                                     # restore the previous file
        if old is None:
            if os.path.exists(path):
                os.remove(path)
        else:
            open(path, "wb").write(old)
        M.load_database()
        return False, f"not saved, the table does not load: {e}"

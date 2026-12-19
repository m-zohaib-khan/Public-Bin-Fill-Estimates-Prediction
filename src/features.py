"""Cleaning + feature engineering shared by the Colab notebook and Streamlit app.

Dataset schema (capstone brief): date, bin_code, slot, fill_band, service_seen
Target: is_high = 1 if fill_band == "High" else 0

Leakage guard
-------------
`service_seen` of the *current* observation is deliberately NOT used as a
feature. A collection resets the bin, so knowing today's service would give
away today's fill band. Instead, the model only sees information that would
be known *before* an observation:

  * calendar features of the slot being predicted (slot, day of week, weekend)
  * bin identity (bin_code)
  * lagged history of the SAME bin from strictly earlier observations:
    previous fill bands, previous service events, rolling high-fill rates,
    slots since the last observed service, etc.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

RAW_COLS = ["date", "bin_code", "slot", "fill_band", "service_seen"]
SLOTS = ["Morning", "Midday", "Evening"]
SLOT_TO_NUM = {s: i for i, s in enumerate(SLOTS)}
BANDS = ["Low", "Medium", "High"]
BAND_TO_NUM = {"Low": 0, "Medium": 1, "High": 2}
WEEKDAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]

TARGET_COL = "is_high"

CAT_FEATURES = ["bin_code", "slot", "day_of_week"]
NUM_FEATURES = [
    "is_weekend",
    "lag1_fill_num",
    "lag2_fill_num",
    "fill_trend",
    "same_slot_prev_day_fill",
    "roll3_mean_fill",
    "roll3_high_rate",
    "roll6_high_rate",
    "prev_service_seen",
    "slots_since_last_service",
    "service_slots_recent",
]
FEATURE_COLS = CAT_FEATURES + NUM_FEATURES

# how many leading observations per bin are dropped because lags are incomplete
WARMUP_SLOTS = 3
SERVICE_GAP_CAP = 12  # "slots since last service" is capped at 12 (4 days)

_SERVICE_MAP = {
    "yes": "Yes",
    "y": "Yes",
    "1": "Yes",
    "true": "Yes",
    "no": "No",
    "n": "No",
    "0": "No",
    "false": "No",
}


def clean_logs(df: pd.DataFrame, verbose: bool = True) -> pd.DataFrame:
    """Validate, normalise, de-duplicate and sort raw observation logs.

    Returns a clean DataFrame with columns RAW_COLS; `date` stays a
    YYYY-MM-DD string and `slot` becomes an ordered categorical.
    """
    missing = [c for c in RAW_COLS if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}. Expected {RAW_COLS}.")

    out = df[RAW_COLS].copy()
    before = len(out)

    # --- normalise text values (handles stray spaces / casing from field sheets)
    for col in ["bin_code", "slot", "fill_band", "service_seen"]:
        out[col] = out[col].astype("string").str.strip()
    out["bin_code"] = out["bin_code"].str.upper()
    out["slot"] = out["slot"].str.title()
    out["fill_band"] = out["fill_band"].str.title()
    out["service_seen"] = out["service_seen"].str.lower().map(_SERVICE_MAP)

    # --- parse dates and drop rows that are invalid for modelling
    out["date"] = pd.to_datetime(out["date"], errors="coerce")
    valid = (
        out["date"].notna()
        & out["bin_code"].notna()
        & out["slot"].isin(SLOTS)
        & out["fill_band"].isin(BANDS)
        & out["service_seen"].notna()
    )
    out = out[valid].copy()

    # --- one observation per (date, bin, slot): keep the latest entry
    out = out.drop_duplicates(subset=["date", "bin_code", "slot"], keep="last")

    # --- sort chronologically per bin, then slot order
    out["_slot_order"] = out["slot"].map(SLOT_TO_NUM)
    out = out.sort_values(["bin_code", "date", "_slot_order"]).drop(columns="_slot_order")

    out["date"] = out["date"].dt.strftime("%Y-%m-%d")
    out["slot"] = pd.Categorical(out["slot"], categories=SLOTS, ordered=True)
    out["fill_band"] = out["fill_band"].astype(str)
    out["service_seen"] = out["service_seen"].astype(str)

    out = out.reset_index(drop=True)
    if verbose:
        dropped = before - len(out)
        print(f"[clean_logs] rows in: {before}, rows out: {len(out)}, dropped: {dropped}")
    return out


def _slots_since_last_service(
    abs_slots: np.ndarray, service_flags: np.ndarray, cap: int = SERVICE_GAP_CAP
) -> np.ndarray:
    """For each row: slots elapsed since the most recent service STRICTLY BEFORE it.

    `abs_slots` is the absolute slot index (day_offset * 3 + slot_order), so
    gaps in the log are handled correctly. Never-serviced bins (or gaps longer
    than `cap` slots) are capped at `cap`.
    """
    result = np.full(len(service_flags), float(cap))
    last_service_slot: float | None = None
    for i, (slot_idx, flag) in enumerate(zip(abs_slots, service_flags)):
        if last_service_slot is not None:
            result[i] = min(float(slot_idx - last_service_slot), float(cap))
        if flag == 1:
            last_service_slot = float(slot_idx)
    return result


def build_features(df: pd.DataFrame, drop_warmup: bool = True) -> pd.DataFrame:
    """Create calendar + history (lag/rolling) features and the binary target.

    Parameters
    ----------
    df : cleaned-style raw log (RAW_COLS). May also be a raw CSV frame; text
         columns are normalised first so this works directly on fresh input.
    drop_warmup : drop the first WARMUP_SLOTS observations of each bin where
          3-slot lags are not yet available.

    The returned frame keeps the raw columns for reference plus all engineered
    feature columns and TARGET_COL.
    """
    work = df.copy()
    for col in ["bin_code", "slot", "fill_band", "service_seen"]:
        work[col] = work[col].astype(str).str.strip()
    work["slot"] = work["slot"].str.title()
    work["fill_band"] = work["fill_band"].str.title()
    work["service_seen"] = work["service_seen"].str.lower().map(_SERVICE_MAP).astype(str)
    work["bin_code"] = work["bin_code"].str.upper()
    work["date"] = pd.to_datetime(work["date"])

    work["_slot_order"] = work["slot"].map(SLOT_TO_NUM)
    work = work.sort_values(["bin_code", "date", "_slot_order"]).reset_index(drop=True)
    # absolute slot index (0 = first Morning of the study): lets "slots since
    # last service" handle gaps / missing slots correctly
    work["_abs_slot"] = ((work["date"] - work["date"].min()).dt.days * 3 + work["_slot_order"]).astype(float)

    # ---------------- calendar features of the observation being predicted
    work["day_of_week"] = work["date"].dt.day_name()
    work["is_weekend"] = work["day_of_week"].isin(["Saturday", "Sunday"]).astype(int)

    # ---------------- target
    work["fill_num"] = work["fill_band"].map(BAND_TO_NUM).astype(float)
    work["is_high"] = (work["fill_band"] == "High").astype(int)
    work["service_flag"] = (work["service_seen"] == "Yes").astype(int)

    # ---------------- history features (strictly past observations, same bin)
    g = work.groupby("bin_code", sort=False)
    lag1 = g["fill_num"].shift(1)
    lag2 = g["fill_num"].shift(2)

    work["lag1_fill_num"] = lag1                     # previous slot's fill band (0/1/2)
    work["lag2_fill_num"] = lag2                     # two slots ago
    work["fill_trend"] = lag1 - lag2                 # rising / falling trend
    work["same_slot_prev_day_fill"] = g["fill_num"].shift(3)  # same slot yesterday
    work["roll3_mean_fill"] = g["fill_num"].transform(
        lambda s: s.shift(1).rolling(3, min_periods=1).mean()
    )
    work["roll3_high_rate"] = g["is_high"].transform(
        lambda s: s.shift(1).rolling(3, min_periods=1).mean()
    )
    work["roll6_high_rate"] = g["is_high"].transform(
        lambda s: s.shift(1).rolling(6, min_periods=1).mean()
    )
    work["prev_service_seen"] = g["service_flag"].shift(1)
    work["service_slots_recent"] = g["service_flag"].transform(
        lambda s: s.shift(1).rolling(3, min_periods=1).sum()
    )
    gaps = np.empty(len(work), dtype=float)
    for _, idx in work.groupby("bin_code", sort=False).groups.items():
        sub = work.loc[idx]
        gaps[sub.index.to_numpy()] = _slots_since_last_service(
            sub["_abs_slot"].to_numpy(), sub["service_flag"].to_numpy()
        )
    work["slots_since_last_service"] = gaps

    # ---------------- warm-up trimming
    work["_pos"] = g.cumcount()
    if drop_warmup:
        work = work[work["_pos"] >= WARMUP_SLOTS].copy()

    work = work.drop(columns=["_slot_order", "_abs_slot", "_pos"]).reset_index(drop=True)

    # keep a clean categorical dtype for slot (easier plots / encoders)
    work["slot"] = pd.Categorical(work["slot"], categories=SLOTS, ordered=True)
    return work


def make_prediction_frame(
    clean_df: pd.DataFrame,
    bin_code: str,
    date: str | pd.Timestamp,
    slot: str,
) -> pd.DataFrame:
    """Build the engineered feature row for a hypothetical future observation.

    Uses only the selected bin's observations STRICTLY BEFORE (date, slot).
    The placeholder fill_band/service_seen of the target row never enter its
    own features (only lags are used), so they cannot leak.
    """
    target_date = pd.Timestamp(date)
    target_slot_num = SLOT_TO_NUM[slot]

    hist = clean_df[clean_df["bin_code"] == bin_code].copy()
    hist["_date"] = pd.to_datetime(hist["date"])
    hist["_slot_num"] = hist["slot"].astype(str).map(SLOT_TO_NUM)
    before = hist[
        (hist["_date"] < target_date)
        | ((hist["_date"] == target_date) & (hist["_slot_num"] < target_slot_num))
    ]

    target_row = pd.DataFrame(
        [
            {
                "date": target_date.strftime("%Y-%m-%d"),
                "bin_code": bin_code,
                "slot": slot,
                "fill_band": "Low",      # placeholder, not used for this row's features
                "service_seen": "No",    # placeholder, not used for this row's features
            }
        ]
    )
    combined = pd.concat(
        [before[RAW_COLS].astype({"slot": "object"}), target_row], ignore_index=True
    )
    engineered = build_features(combined, drop_warmup=False)
    return engineered.iloc[[-1]].reset_index(drop=True)[FEATURE_COLS]

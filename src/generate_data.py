"""Synthetic data generator: Public Bin Fill Estimates (DSC293, Project 25/35).

Output schema (exactly the five fields listed in the capstone brief):
    date, bin_code, slot, fill_band, service_seen

Why synthetic data?
-------------------
The brief asks for a manual field collection over 14 days x 3 daylight slots
(approved, visible estimates from outside only).  Until that approved field
collection is available, this script generates realistic, reproducible
placeholder logs with the SAME schema so the whole pipeline (EDA, feature
engineering, 3 ML models, evaluation, Streamlit dashboard) can be built and
demonstrated end-to-end.  Swap in the real CSV (same columns) later.

Simulation logic
----------------
* 14 consecutive days, 3 daylight slots/day: Morning -> Midday -> Evening.
* 12 public bins (B-01..B-12) across zones (Market, Commercial, Bus Stop,
  Residential, Park, Mixed) with different waste accumulation speeds.
* Fill fraction of capacity accumulates between observations; visible bands:
      Low    < 0.35
      Medium 0.35 .. < 0.70
      High   >= 0.70
* service_seen = "Yes" when a collection emptied the bin in that slot
  (the bin is then near-empty, so the recorded visible band is Low).
* Weekends add slightly more waste in busy zones.

Safety note: this is synthetic data for modelling only.  The real SOP is
"no touching bins or handling waste; visible estimates only".
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

SLOTS = ["Morning", "Midday", "Evening"]
SLOT_SHARE = {"Morning": 0.30, "Midday": 0.34, "Evening": 0.36}
BAND_THRESHOLDS = (0.35, 0.70)

# bin_code -> (zone, low daily fill rate, high daily fill rate)
# daily fill rate = fraction of bin capacity gained per day (no collection).
BIN_SPECS = {
    "B-01": ("Market", 0.80, 0.95),
    "B-02": ("Market", 0.82, 0.98),
    "B-03": ("Market", 0.78, 0.92),
    "B-04": ("Commercial", 0.66, 0.82),
    "B-05": ("Commercial", 0.64, 0.80),
    "B-06": ("Bus Stop", 0.68, 0.86),
    "B-07": ("Residential", 0.48, 0.62),
    "B-08": ("Residential", 0.50, 0.64),
    "B-09": ("Park", 0.44, 0.60),
    "B-10": ("Mixed", 0.58, 0.74),
    "B-11": ("Mixed", 0.60, 0.76),
    "B-12": ("Residential", 0.52, 0.68),
}
WEEKEND_MULT = {
    "Market": 1.15,
    "Commercial": 1.12,
    "Bus Stop": 1.05,
    "Mixed": 1.05,
    "Residential": 1.00,
    "Park": 1.08,
}


def band_from_fill(fill: float) -> str:
    """Visible fill band from a fraction of capacity (0..1)."""
    lo, hi = BAND_THRESHOLDS
    if fill < lo:
        return "Low"
    if fill < hi:
        return "Medium"
    return "High"


def generate_logs(start_date: str = "2026-12-01", n_days: int = 14, seed: int = 42) -> pd.DataFrame:
    """Return a clean synthetic observation log with the capstone schema."""
    rng = np.random.default_rng(seed)
    dates = pd.date_range(start=start_date, periods=n_days, freq="D")

    # fixed (latent) daily fill rate for each bin, drawn once
    bin_rate = {b: rng.uniform(lo, hi) for b, (_, lo, hi) in BIN_SPECS.items()}
    # pre-existing waste at the start of the study
    fill = {b: rng.uniform(0.05, 0.50) for b in BIN_SPECS}

    rows: list[dict] = []
    for date in dates:
        day_name = date.day_name()
        is_weekend = day_name in ("Saturday", "Sunday")
        for slot in SLOTS:
            # one daily accumulation draw per day shared by its three slots
            daily_noise = rng.normal(1.0, 0.10)
            for bin_code, (zone, _, _) in BIN_SPECS.items():
                daily = float(np.clip(bin_rate[bin_code] * daily_noise, 0.25, 1.05))
                if is_weekend:
                    daily *= WEEKEND_MULT[zone]
                fill[bin_code] = min(fill[bin_code] + daily * SLOT_SHARE[slot], 1.15)

                # Was a collection observed in this slot?
                if fill[bin_code] >= 0.68:  # full enough for staff to act
                    p_service = 0.55 if slot in ("Morning", "Midday") else 0.30
                else:  # occasional scheduled / routine collection
                    p_service = 0.035 if slot in ("Morning", "Midday") else 0.012

                if rng.random() < p_service:
                    fill[bin_code] = rng.uniform(0.02, 0.08)  # emptied -> Low
                    service_seen = "Yes"
                else:
                    service_seen = "No"

                rows.append(
                    {
                        "date": date.strftime("%Y-%m-%d"),
                        "bin_code": bin_code,
                        "slot": slot,
                        "fill_band": band_from_fill(fill[bin_code]),
                        "service_seen": service_seen,
                    }
                )

    return pd.DataFrame(rows, columns=["date", "bin_code", "slot", "fill_band", "service_seen"])


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate synthetic bin fill logs.")
    parser.add_argument(
        "--out",
        default=str(Path(__file__).resolve().parents[1] / "data" / "raw" / "bin_fill_log.csv"),
        help="output CSV path",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--start-date", default="2026-12-01")
    parser.add_argument("--days", type=int, default=14)
    args = parser.parse_args()

    df = generate_logs(start_date=args.start_date, n_days=args.days, seed=args.seed)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)

    high_rate = (df["fill_band"] == "High").mean()
    print(f"Wrote {len(df)} rows -> {out}")
    print(df["fill_band"].value_counts().to_string())
    print(f"High-fill rate : {high_rate:.1%}")
    print(f"Service seen   : {(df['service_seen'] == 'Yes').mean():.1%}")


if __name__ == "__main__":
    main()

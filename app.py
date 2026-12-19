"""Streamlit dashboard - DSC293 Project 25/35: Public Bin Fill Estimates.

Run locally:
    streamlit run app.py

Tabs
----
1. Dashboard          - high-fill frequency, time-slot trend, service recommendation
2. Predict High-Fill  - interact with the trained model (best_model.joblib)
3. Model Comparison   - Logistic Regression vs Decision Tree vs Random Forest

The model pipeline includes preprocessing (scaling + one-hot encoding), and
`src.features.make_prediction_frame` builds the exact features used in training.
"""
from __future__ import annotations

import json
from pathlib import Path

import altair as alt
import joblib
import numpy as np
import pandas as pd
import streamlit as st

from src.features import (BANDS, SLOT_TO_NUM, SLOTS, build_features, clean_logs,
                          make_prediction_frame)

BASE_DIR = Path(__file__).resolve().parent
DATA_RAW = BASE_DIR / "data" / "raw" / "bin_fill_log.csv"
MODELS_DIR = BASE_DIR / "models"
FIG_DIR = BASE_DIR / "reports" / "figures"
BEST_MODEL_FILE = "best_model.joblib"

SLOT_COLORS = {"Morning": "#1e88e5", "Midday": "#fb8c00", "Evening": "#e53935"}
MODEL_COLORS = ["#1e88e5", "#43a047", "#fb8c00"]
RISK_HIGH = 0.60
RISK_MONITOR = 0.35
WEEKDAY_ORDER = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]

st.set_page_config(page_title="Public Bin Fill Estimates | DSC293", page_icon="🗑️", layout="wide")


# --------------------------------------------------------------------------- data
@st.cache_data(show_spinner=False)
def load_clean() -> pd.DataFrame:
    raw = pd.read_csv(DATA_RAW, dtype=str)
    return clean_logs(raw, verbose=False)


@st.cache_resource(show_spinner=False)
def load_model(file_name: str):
    return joblib.load(MODELS_DIR / file_name)


@st.cache_data(show_spinner=False)
def load_metrics() -> dict:
    return json.loads((MODELS_DIR / "metrics.json").read_text(encoding="utf-8"))


def risk_label(prob: float) -> tuple[str, str, str]:
    """Map P(high-fill) to (risk label, recommended action, colour)."""
    if prob >= RISK_HIGH:
        return ("High risk", "Schedule a collection before the next observation slot.", "#c62828")
    if prob >= RISK_MONITOR:
        return ("Monitor", "Re-check this bin at the next observation slot.", "#ef6c00")
    return ("Low risk", "Routine check only.", "#2e7d32")


def predict_high(model, clean: pd.DataFrame, bin_code: str, date: str, slot: str) -> tuple[float, pd.DataFrame]:
    """Return (P(high-fill), engineered feature row) for a hypothetical observation."""
    X_row = make_prediction_frame(clean, bin_code, date, slot)
    prob = float(model.predict_proba(X_row)[0, 1])
    return prob, X_row


# --------------------------------------------------------------------------- checks
missing = [str(p.relative_to(BASE_DIR)) for p in [DATA_RAW, MODELS_DIR / BEST_MODEL_FILE, MODELS_DIR / "metrics.json"] if not p.exists()]
if missing:
    st.error(
        "Required project files are missing:\n\n- " + "\n- ".join(missing)
        + "\n\nRun `python src/generate_data.py` for the data and execute "
        "`notebooks/DSC293_BinFill_Colab.ipynb` (locally or in Colab) to create the model files, "
        "or unzip `bin_fill_artifacts.zip` into the project root."
    )
    st.stop()

clean = load_clean()
model = load_model(BEST_MODEL_FILE)
metrics = load_metrics()
best_model_name = metrics.get("best_model", "Random Forest")

clean["is_high"] = (clean["fill_band"] == "High").astype(int)
clean["day_of_week"] = pd.to_datetime(clean["date"]).dt.day_name()
bin_codes = sorted(clean["bin_code"].unique())
last_date = pd.to_datetime(clean["date"]).max().normalize()
next_date = last_date + pd.Timedelta(days=1)


# --------------------------------------------------------------------------- sidebar
with st.sidebar:
    st.header("Project info")
    st.markdown(
        "**DSC293 / Pakistan Field Capstone**  \n"
        "**Project 25/35 — Public Bin Fill Estimates**"
    )
    st.markdown(
        "- **Decision question:** is a bin in the **high-fill band**?\n"
        "- **Task:** classification — high / not\n"
        "- **Fields:** `date`, `bin_code`, `slot`, `fill_band`, `service_seen`\n"
        "- **Models:** Logistic Regression, Decision Tree, Random Forest\n"
        f"- **Deployed model:** {best_model_name} (selected by CV F1)"
    )
    st.divider()
    st.caption(
        "**Data source:** synthetic placeholder logs with the exact 5-field schema. "
        "Replace `data/raw/bin_fill_log.csv` with approved field logs and retrain — no code change needed."
    )
    st.caption(
        "**Safety / fallback:** visible estimates only — never touch bins or handle waste. "
        "Predictions are decision support for staff, not collection orders."
    )
    st.divider()
    st.caption(
        f"Observations: **{len(clean):,}** · Bins: **{clean['bin_code'].nunique()}** · "
        f"Days: **{clean['date'].nunique()}** · Slots/day: **{len(SLOTS)}**"
    )
    st.caption(f"Last logged day: **{last_date.date()}**")

st.title("🗑️ Public Bin Fill Estimates")
st.caption(
    "Predict whether a public bin is in the **high-fill band** from visible fill estimates — "
    "high-fill frequency, time-slot trend and service recommendations in one place."
)

tab_dash, tab_predict, tab_models = st.tabs(["📊 Dashboard", "🔮 Predict High-Fill", "🧠 Model Comparison"])


# =========================================================================== Dashboard
with tab_dash:
    high_rate = clean["is_high"].mean()
    service_rate = (clean["service_seen"] == "Yes").mean()
    by_bin = (
        clean.groupby("bin_code")
        .agg(high_rate=("is_high", "mean"), high_count=("is_high", "sum"), observations=("is_high", "size"))
        .sort_values("high_rate", ascending=False)
    )

    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("Observations", f"{len(clean):,}", f"{clean['date'].nunique()} days × {len(SLOTS)} slots × {len(bin_codes)} bins", delta_color="off")
    k2.metric("High-fill frequency", f"{high_rate:.1%}", f"{int(clean['is_high'].sum())} high-fill observations", delta_color="off")
    k3.metric("Most at-risk bin", f"{by_bin.index[0]}", f"{by_bin['high_rate'].iloc[0]:.0%} high-fill rate", delta_color="off")
    k4.metric("Least at-risk bin", f"{by_bin.index[-1]}", f"{by_bin['high_rate'].iloc[-1]:.0%} high-fill rate", delta_color="off")
    k5.metric("Services seen", f"{int((clean['service_seen'] == 'Yes').sum())}", f"{service_rate:.1%} of observations", delta_color="off")

    st.divider()

    # ---------------- high-fill frequency by bin
    st.subheader("High-fill frequency by bin")
    bar_df = by_bin.reset_index()
    mean_high = float(bar_df["high_rate"].mean())
    bar_df["bar_color"] = np.where(bar_df["high_rate"] >= mean_high, "#c62828", "#90a4ae")
    bars = (
        alt.Chart(bar_df)
        .mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4)
        .encode(
            x=alt.X("bin_code:N", sort="-y", title="Bin code"),
            y=alt.Y("high_rate:Q", title="High-fill rate", axis=alt.Axis(format="%"), scale=alt.Scale(domain=[0, min(1.0, float(bar_df["high_rate"].max()) + 0.15)])),
            color=alt.Color("bar_color:N", scale=None, legend=None),
            tooltip=[
                alt.Tooltip("bin_code:N", title="Bin"),
                alt.Tooltip("high_rate:Q", title="High-fill rate", format=".1%"),
                alt.Tooltip("high_count:Q", title="High observations"),
                alt.Tooltip("observations:Q", title="Observations"),
            ],
        )
    )
    labels = (
        alt.Chart(bar_df)
        .mark_text(dy=-8, fontSize=11)
        .encode(x=alt.X("bin_code:N", sort="-y"), y="high_rate:Q", text=alt.Text("high_rate:Q", format=".0%"))
    )
    mean_rule = (
        alt.Chart(pd.DataFrame({"mean_rate": [mean_high]}))
        .mark_rule(color="black", strokeDash=[4, 4], strokeWidth=1)
        .encode(y="mean_rate:Q")
    )
    mean_text = (
        alt.Chart(pd.DataFrame({"mean_rate": [mean_high], "label": [f"Mean {mean_high:.1%}"]}))
        .mark_text(align="left", dx=4, dy=-6, fontSize=10, color="black")
        .encode(y="mean_rate:Q", text="label:N")
    )
    st.altair_chart((bars + labels + mean_rule + mean_text).properties(height=340), width="stretch")

    # ---------------- time-slot trend
    st.subheader("Time-slot trend — high-fill rate across the 14 days")
    trend = (
        clean.groupby(["date", "slot"], observed=True)["is_high"].mean().reset_index()
    )
    trend["slot"] = trend["slot"].astype(str)
    trend["date"] = pd.to_datetime(trend["date"])
    daily = clean.groupby("date", as_index=False)["is_high"].mean()
    daily["date"] = pd.to_datetime(daily["date"])
    slot_lines = (
        alt.Chart(trend)
        .mark_line(point=True, strokeWidth=2.2)
        .encode(
            x=alt.X("date:T", title="Date", axis=alt.Axis(format="%b %d", labelAngle=-35)),
            y=alt.Y("is_high:Q", title="High-fill rate", axis=alt.Axis(format="%"), scale=alt.Scale(domain=[0, 1])),
            color=alt.Color("slot:N", title="Slot", scale=alt.Scale(domain=SLOTS, range=[SLOT_COLORS[s] for s in SLOTS])),
            tooltip=[alt.Tooltip("date:T", title="Date", format="%Y-%m-%d"), alt.Tooltip("slot:N", title="Slot"), alt.Tooltip("is_high:Q", title="High-fill rate", format=".0%")],
        )
    )
    overall_line = (
        alt.Chart(daily)
        .mark_line(strokeDash=[5, 4], strokeWidth=1.6, color="#555555")
        .encode(
            x="date:T",
            y="is_high:Q",
            tooltip=[alt.Tooltip("date:T", title="Date", format="%Y-%m-%d"), alt.Tooltip("is_high:Q", title="All slots", format=".1%")],
        )
    )
    st.altair_chart((slot_lines + overall_line).properties(height=330), width="stretch")
    st.caption("Dashed grey line = all slots combined. Each point = share of bins observed in the high-fill band in that slot on that day.")

    # ---------------- slot & weekday
    col_left, col_right = st.columns(2)
    with col_left:
        st.subheader("High-fill rate by slot")
        slot_df = (
            clean.groupby("slot", observed=True)["is_high"].agg(high_rate="mean", observations="size")
            .reindex(SLOTS).reset_index()
        )
        slot_df["slot"] = slot_df["slot"].astype(str)
        slot_bars = (
            alt.Chart(slot_df)
            .mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4)
            .encode(
                x=alt.X("slot:N", sort=SLOTS, title=None),
                y=alt.Y("high_rate:Q", title="High-fill rate", axis=alt.Axis(format="%"), scale=alt.Scale(domain=[0, 1])),
                color=alt.Color("slot:N", scale=alt.Scale(domain=SLOTS, range=[SLOT_COLORS[s] for s in SLOTS]), legend=None),
                tooltip=[alt.Tooltip("slot:N"), alt.Tooltip("high_rate:Q", format=".1%"), alt.Tooltip("observations:Q")],
            )
        )
        slot_labels = (
            alt.Chart(slot_df)
            .mark_text(dy=-8, fontSize=12)
            .encode(x=alt.X("slot:N", sort=SLOTS), y="high_rate:Q", text=alt.Text("high_rate:Q", format=".1%"))
        )
        st.altair_chart((slot_bars + slot_labels).properties(height=300), width="stretch")

    with col_right:
        st.subheader("High-fill rate by day of week")
        dow_df = (
            clean.groupby("day_of_week")["is_high"].agg(high_rate="mean", observations="size")
            .reindex(WEEKDAY_ORDER).reset_index()
        )
        dow_df["day_color"] = np.where(dow_df["day_of_week"].isin(["Saturday", "Sunday"]), "#ef9a9a", "#90a4ae")
        dow_bars = (
            alt.Chart(dow_df)
            .mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4)
            .encode(
                x=alt.X("day_of_week:N", sort=WEEKDAY_ORDER, title=None, axis=alt.Axis(labelAngle=-30)),
                y=alt.Y("high_rate:Q", title="High-fill rate", axis=alt.Axis(format="%"), scale=alt.Scale(domain=[0, 1])),
                color=alt.Color("day_color:N", scale=None, legend=None),
                tooltip=[alt.Tooltip("day_of_week:N", title="Day"), alt.Tooltip("high_rate:Q", format=".1%"), alt.Tooltip("observations:Q")],
            )
        )
        dow_labels = (
            alt.Chart(dow_df)
            .mark_text(dy=-8, fontSize=11)
            .encode(x=alt.X("day_of_week:N", sort=WEEKDAY_ORDER), y="high_rate:Q", text=alt.Text("high_rate:Q", format=".0%"))
        )
        st.altair_chart((dow_bars + dow_labels).properties(height=300), width="stretch")

    # ---------------- heatmap + fill band mix
    col_left, col_right = st.columns([1.35, 1])
    with col_left:
        st.subheader("High-fill rate by bin × slot")
        pivot = (
            clean.pivot_table(index="bin_code", columns="slot", values="is_high", aggfunc="mean", observed=True)
            .reindex(columns=SLOTS)
        )
        heat = pivot.reset_index().melt(id_vars="bin_code", var_name="slot", value_name="high_rate")
        heat["slot"] = heat["slot"].astype(str)
        heat["bin_code"] = heat["bin_code"].astype(str)
        max_rate = float(np.nanmax(heat["high_rate"].values)) if len(heat) else 1.0
        heatmap = (
            alt.Chart(heat)
            .mark_rect(stroke="white", strokeWidth=1)
            .encode(
                x=alt.X("slot:N", sort=SLOTS, title="Slot"),
                y=alt.Y("bin_code:N", title="Bin", sort=sorted(heat["bin_code"].unique())),
                color=alt.Color(
                    "high_rate:Q", title="High-fill rate",
                    scale=alt.Scale(scheme="reds", domain=[0, max(0.6, max_rate)]),
                    legend=alt.Legend(format="%"),
                ),
                tooltip=[alt.Tooltip("bin_code:N", title="Bin"), alt.Tooltip("slot:N", title="Slot"), alt.Tooltip("high_rate:Q", title="High-fill rate", format=".1%")],
            )
        )
        heat_text = (
            alt.Chart(heat)
            .mark_text(fontSize=10)
            .encode(
                x=alt.X("slot:N", sort=SLOTS), y=alt.Y("bin_code:N", sort=sorted(heat["bin_code"].unique())),
                text=alt.Text("high_rate:Q", format=".0%"),
                color=alt.condition(alt.datum.high_rate > max(0.6, max_rate) * 0.55, alt.value("white"), alt.value("#222222")),
            )
        )
        st.altair_chart((heatmap + heat_text).properties(height=430), width="stretch")

    with col_right:
        st.subheader("Fill-band mix by slot")
        mix = (
            pd.crosstab(clean["slot"], clean["fill_band"], normalize="index")[BANDS]
            .reindex(SLOTS).reset_index().melt(id_vars="slot", var_name="fill_band", value_name="share")
        )
        mix["slot"] = mix["slot"].astype(str)
        stack = (
            alt.Chart(mix)
            .mark_bar()
            .encode(
                x=alt.X("slot:N", sort=SLOTS, title=None),
                y=alt.Y("share:Q", title="Share of observations", axis=alt.Axis(format="%"), stack="normalize"),
                color=alt.Color("fill_band:N", title="Fill band", scale=alt.Scale(domain=BANDS, range=["#2e7d32", "#f9a825", "#c62828"])),
                tooltip=[alt.Tooltip("slot:N"), alt.Tooltip("fill_band:N"), alt.Tooltip("share:Q", format=".1%")],
            )
        )
        st.altair_chart(stack.properties(height=270), width="stretch")
        st.markdown("**Service seen by slot**")
        svc = (
            clean.assign(service=(clean["service_seen"] == "Yes").astype(int))
            .groupby("slot", observed=True)["service"].mean().reindex(SLOTS).reset_index()
        )
        svc["slot"] = svc["slot"].astype(str)
        svc_chart = (
            alt.Chart(svc)
            .mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4, color="#78909c")
            .encode(
                x=alt.X("slot:N", sort=SLOTS, title=None),
                y=alt.Y("service:Q", title="Service-seen rate", axis=alt.Axis(format="%"), scale=alt.Scale(domain=[0, 1])),
                tooltip=[alt.Tooltip("slot:N"), alt.Tooltip("service:Q", title="Service-seen rate", format=".1%")],
            )
        )
        st.altair_chart(svc_chart.properties(height=220), width="stretch")

    st.divider()

    # ---------------- service recommendation table for the next observation
    st.subheader(f"Service recommendation — next observation ({next_date.date()} · Morning)")
    st.caption(
        f"Each bin's latest history is passed through the trained **{best_model_name}** model to estimate "
        "P(high-fill) for the next observation slot. Risk bands: ≥60% high risk · 35–60% monitor · <35% low risk."
    )
    recs = []
    for b in bin_codes:
        prob, _ = predict_high(model, clean, b, next_date.strftime("%Y-%m-%d"), "Morning")
        risk, action, _ = risk_label(prob)
        recs.append({"bin_code": b, "P(high-fill)": prob, "risk": risk, "recommended action": action})
    rec_df = pd.DataFrame(recs).sort_values("P(high-fill)", ascending=False).reset_index(drop=True)
    rec_df["priority"] = range(1, len(rec_df) + 1)
    rec_df["risk"] = rec_df["risk"].map({"High risk": "🔴 High risk", "Monitor": "🟠 Monitor", "Low risk": "🟢 Low risk"})
    rec_df["P(high-fill) %"] = (rec_df["P(high-fill)"] * 100).round(1)
    st.dataframe(
        rec_df[["priority", "bin_code", "P(high-fill)", "P(high-fill) %", "risk", "recommended action"]],
        hide_index=True,
        width="stretch",
        column_config={
            "priority": st.column_config.NumberColumn("Priority", width="small"),
            "bin_code": st.column_config.TextColumn("Bin"),
            "P(high-fill)": st.column_config.ProgressColumn("P(high-fill)", min_value=0.0, max_value=1.0, format="%.2f"),
            "P(high-fill) %": st.column_config.NumberColumn("P(high-fill) %", format="%.1f%%"),
            "risk": st.column_config.TextColumn("Risk"),
            "recommended action": st.column_config.TextColumn("Recommended action", width="large"),
        },
    )
    high_risk = rec_df[rec_df["risk"].str.contains("High")]["bin_code"].tolist()
    if high_risk:
        st.error(f"Priority bins to collect before the next slot: **{', '.join(high_risk)}**. Confirm visibly in the field — never touch bins or handle waste.")
    else:
        st.success("No bin is predicted as high risk for the next observation slot. Routine checks only.")


# =========================================================================== Predict
with tab_predict:
    st.subheader("Predict high-fill band for a bin and slot")
    st.caption(
        "The prediction uses the selected bin's logged observations **strictly before** the chosen date/slot. "
        f"Model: **{best_model_name}** (deployed `models/best_model.joblib`). "
        f"Pick a date after **{last_date.date()}** to forecast the next slot, or an earlier date/slot to replay a logged observation."
    )

    c1, c2, c3 = st.columns([1, 1, 1])
    with c1:
        default_bin_idx = bin_codes.index("B-02") if "B-02" in bin_codes else 0
        bin_sel = st.selectbox("Bin code", bin_codes, index=default_bin_idx)
    with c2:
        first_date = pd.to_datetime(clean["date"]).min().date()
        pred_date = st.date_input(
            "Observation date",
            value=next_date.date(),
            min_value=first_date,
            max_value=(next_date + pd.Timedelta(days=60)).date(),
            help="Date of the observation you want to predict.",
        )
    with c3:
        pred_slot = st.selectbox("Observation slot", SLOTS, index=0, help="Daylight observation slot (Morning / Midday / Evening).")

    pred_date_str = pd.Timestamp(pred_date).strftime("%Y-%m-%d")
    weekday = pd.Timestamp(pred_date).day_name()

    # enough history is needed for lag features (at least ~4 earlier observations of this bin)
    bin_hist = clean[clean["bin_code"] == bin_sel].copy()
    bin_hist["_date"] = pd.to_datetime(bin_hist["date"])
    bin_hist["_slot"] = bin_hist["slot"].astype(str).map(SLOT_TO_NUM)
    prior = bin_hist[
        (bin_hist["_date"] < pd.Timestamp(pred_date))
        | ((bin_hist["_date"] == pd.Timestamp(pred_date)) & (bin_hist["_slot"] < SLOT_TO_NUM[pred_slot]))
    ].sort_values(["_date", "_slot"])

    if len(prior) < 4:
        st.warning(
            f"Only {len(prior)} earlier observation(s) found for {bin_sel} before {pred_date_str} {pred_slot}. "
            "The history features need at least 4 earlier observations — choose a later date/slot."
        )
    else:
        prob, X_row = predict_high(model, clean, bin_sel, pred_date_str, pred_slot)
        predicted_high = prob >= 0.5
        risk, action, _ = risk_label(prob)
        risk_icon = {"High risk": "🔴", "Monitor": "🟠", "Low risk": "🟢"}[risk]

        m1, m2, m3 = st.columns(3)
        m1.metric("P(high-fill)", f"{prob:.1%}", f"for {bin_sel} · {weekday} · {pred_slot}", delta_color="off")
        m2.metric("Predicted class (threshold 0.50)", "High (1)" if predicted_high else "Not high (0)", "high-fill band" if predicted_high else "Low / Medium band", delta_color="off")
        m3.metric("Service risk", f"{risk_icon} {risk}", f"high ≥ {RISK_HIGH:.0%} · monitor ≥ {RISK_MONITOR:.0%}", delta_color="off")

        st.progress(min(max(prob, 0.0), 1.0), text=f"P(high-fill) = {prob:.1%}")
        if risk == "High risk":
            st.error(f"**{action}**  \n{bin_sel} is predicted to be in the high-fill band at {pred_date_str} ({weekday}) {pred_slot}. Confirm visibly — do not touch bins or handle waste.")
        elif risk == "Monitor":
            st.warning(f"**{action}**  \n{bin_sel} has a moderate risk of being in the high-fill band at {pred_date_str} ({weekday}) {pred_slot}.")
        else:
            st.success(f"**{action}**  \n{bin_sel} is likely below the high-fill band at {pred_date_str} ({weekday}) {pred_slot}.")

        st.divider()
        col_hist, col_feat = st.columns([1.15, 1])
        with col_hist:
            st.markdown(f"**Recent observations of {bin_sel} before this prediction** (latest 9)")
            hist_show = prior[["date", "slot", "fill_band", "service_seen"]].tail(9).iloc[::-1].copy()
            hist_show["slot"] = hist_show["slot"].astype(str)
            st.dataframe(hist_show, hide_index=True, width="stretch")
            st.caption(
                "These past rows feed the lag features (previous fill bands, rolling high-fill rates, "
                "slots since last observed service). The current-row `service_seen` is never used as a feature."
            )

            # small chart: last up to 18 observations of fill band (numeric 0/1/2)
            plot_hist = prior.tail(18).copy()
            plot_hist["slot"] = plot_hist["slot"].astype(str)
            plot_hist["fill_level"] = plot_hist["fill_band"].map({"Low": 0, "Medium": 1, "High": 2})
            plot_hist["label"] = plot_hist["date"].astype(str).str[5:] + " " + plot_hist["slot"]
            chart = (
                alt.Chart(plot_hist)
                .mark_line(point=True, color="#546e7a", strokeWidth=2)
                .encode(
                    x=alt.X("label:N", title="Observation (date · slot)", sort=None, axis=alt.Axis(labelAngle=-45)),
                    y=alt.Y("fill_level:Q", title="Observed fill band", scale=alt.Scale(domain=[-0.2, 2.2]), axis=alt.Axis(values=[0, 1, 2], labelExpr="datum.value == 0 ? 'Low' : datum.value == 1 ? 'Medium' : 'High'")),
                    tooltip=[alt.Tooltip("date:N"), alt.Tooltip("slot:N"), alt.Tooltip("fill_band:N"), alt.Tooltip("service_seen:N")],
                )
            )
            st.altair_chart(chart.properties(height=220), width="stretch")

        with col_feat:
            st.markdown("**Engineered feature row sent to the model**")
            feat_show = X_row.T.reset_index()
            feat_show.columns = ["feature", "value"]
            feat_show["value"] = feat_show["value"].apply(lambda v: f"{v:.2f}" if isinstance(v, (float, np.floating)) else str(v))
            st.dataframe(feat_show, hide_index=True, width="stretch", height=420)
            st.caption("Read-only inputs: calendar (slot, weekday, weekend), bin identity and past-only history of this bin.")


# =========================================================================== Model comparison
with tab_models:
    st.subheader("Model comparison — Logistic Regression · Decision Tree · Random Forest")
    st.caption(
        f"Holdout test set: **{metrics['test_dates'][0]} → {metrics['test_dates'][1]}** "
        f"({metrics['n_test']} rows, never used for training). Training: {metrics['n_train']} rows "
        f"({metrics['train_dates'][0]} → {metrics['train_dates'][1]}). "
        f"Best model selected by **{metrics['best_model_selection']}**: **{best_model_name}**."
    )

    comp = pd.DataFrame(metrics["metrics"]).T
    test_cols = ["accuracy_test", "precision_test", "recall_test", "f1_test", "roc_auc_test"]
    cv_cols = ["cv_accuracy", "cv_precision", "cv_recall", "cv_f1", "cv_roc_auc"]
    comp = comp[test_cols + cv_cols]
    comp_display = comp.copy()
    comp_display.columns = [
        "Accuracy (test)", "Precision (test)", "Recall (test)", "F1 (test)", "ROC-AUC (test)",
        "Accuracy (CV)", "Precision (CV)", "Recall (CV)", "F1 (CV)", "ROC-AUC (CV)",
    ]
    st.markdown("#### Holdout test scores and 5-fold cross-validation scores")
    st.dataframe(
        comp_display.style.format("{:.3f}").background_gradient(cmap="Greens", axis=0),
        width="stretch",
    )
    st.caption(
        "Cautious metrics: high-fill cases are the minority (~21–23%), so accuracy alone is misleading. "
        "Precision / recall / F1 / ROC-AUC and the confusion matrices tell the real story. "
        "CV scores are computed on the training period only."
    )

    # bar comparison
    plot_df = comp.reset_index().rename(columns={"index": "model"})
    melted = plot_df.melt(id_vars="model", value_vars=test_cols, var_name="metric", value_name="score")
    metric_labels = {"accuracy_test": "Accuracy", "precision_test": "Precision", "recall_test": "Recall", "f1_test": "F1", "roc_auc_test": "ROC-AUC"}
    metric_order = list(metric_labels.values())
    melted["metric"] = melted["metric"].map(metric_labels)
    model_order = list(comp.index)
    group_bars = (
        alt.Chart(melted)
        .mark_bar(cornerRadiusTopLeft=3, cornerRadiusTopRight=3)
        .encode(
            x=alt.X("metric:N", title=None, sort=metric_order),
            y=alt.Y("score:Q", title="Score", axis=alt.Axis(format="%"), scale=alt.Scale(domain=[0, 1.0])),
            xOffset=alt.XOffset("model:N", sort=model_order),
            color=alt.Color("model:N", title="Model", scale=alt.Scale(domain=model_order, range=MODEL_COLORS)),
            tooltip=[alt.Tooltip("model:N", title="Model"), alt.Tooltip("metric:N", title="Metric"), alt.Tooltip("score:Q", format=".3f")],
        )
    )
    group_labels = (
        alt.Chart(melted)
        .mark_text(dy=-6, fontSize=9)
        .encode(
            x=alt.X("metric:N", sort=metric_order),
            y="score:Q",
            xOffset=alt.XOffset("model:N", sort=model_order),
            text=alt.Text("score:Q", format=".2f"),
        )
    )
    st.markdown("#### Test-set metric comparison")
    st.altair_chart((group_bars + group_labels).properties(height=340), width="stretch")

    # confusion matrices and ROC
    col_left, col_right = st.columns([1.5, 1])
    with col_left:
        st.markdown("#### Confusion matrices (holdout test set)")
        cm_path = FIG_DIR / "10_confusion_matrices.png"
        if cm_path.exists():
            st.image(str(cm_path), width="stretch")
        else:
            st.info("Run the notebook to generate `reports/figures/10_confusion_matrices.png`.")
    with col_right:
        st.markdown("#### ROC curves (holdout test set)")
        roc_path = FIG_DIR / "09_roc_curves.png"
        if roc_path.exists():
            st.image(str(roc_path), width="stretch")
        else:
            st.info("Run the notebook to generate `reports/figures/09_roc_curves.png`.")

    # feature importance of deployed model
    st.markdown(f"#### What drives the deployed model's predictions ({best_model_name})")
    clf = model.named_steps["clf"]
    names = [n.split("__", 1)[1] for n in model.named_steps["prep"].get_feature_names_out()]
    if hasattr(clf, "feature_importances_"):
        imp_series = pd.Series(clf.feature_importances_, index=names)
        imp_label = "Feature importance"
    else:
        imp_series = pd.Series(np.abs(clf.coef_[0]), index=names)
        imp_label = "|Coefficient|"
    imp_df = imp_series.sort_values(ascending=False).head(12).reset_index()
    imp_df.columns = ["feature", "importance"]
    imp_chart = (
        alt.Chart(imp_df)
        .mark_bar(color="#2e7d32", cornerRadiusTopRight=4, cornerRadiusBottomRight=4)
        .encode(
            x=alt.X("importance:Q", title=imp_label),
            y=alt.Y("feature:N", title=None, sort="-x"),
            tooltip=[alt.Tooltip("feature:N", title="Feature"), alt.Tooltip("importance:Q", format=".3f")],
        )
    )
    st.altair_chart(imp_chart.properties(height=330), width="stretch")

    with st.expander("Dataset & training details"):
        st.markdown(
            f"- **Data source:** {metrics.get('data_source', '')}\n"
            f"- **Observations (clean):** {len(clean)} · **Bins:** {clean['bin_code'].nunique()} · **Days:** {clean['date'].nunique()} · **Slots/day:** {len(SLOTS)}\n"
            f"- **Rows used for modelling:** {metrics['n_train']} train · {metrics['n_test']} test (first 3 observations per bin are warm-up and dropped)\n"
            f"- **High-fill rate (test):** {metrics['test_high_rate']:.1%}\n"
            f"- **Class imbalance handling:** `class_weight='balanced'` · training-only random oversampling: {metrics['use_oversampling']}\n"
            f"- **Random state:** {metrics['random_state']} · **CV folds:** {metrics['cv_folds']}\n"
            f"- **Prediction threshold:** {metrics['decision_threshold']} · **Risk bands:** high ≥ {RISK_HIGH}, monitor ≥ {RISK_MONITOR}"
        )

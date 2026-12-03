import json
import time
from pathlib import Path
from typing import Any, Dict, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.graph_objects as go


class ENV02PipelineError(Exception):
    """Raised when the ENV-02 dataset pipeline encounters an expected data or file issue."""


def _sample_skewness_numpy(values: np.ndarray) -> float:
    """Compute adjusted sample skewness (Fisher-Pearson with sample correction) using NumPy."""
    arr = np.asarray(values, dtype=float)
    n = arr.size
    if n < 3:
        return float("nan")
    mean_val = float(np.mean(arr))
    std_val = float(np.std(arr, ddof=1))
    if std_val == 0.0:
        return 0.0
    z = (arr - mean_val) / std_val
    return float((n / ((n - 1) * (n - 2))) * np.sum(z ** 3))


def load_env02_dataset(csv_path: Path, required_columns: list[str] | None = None) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Stage 1: Load the approved CSV dataset and verify required columns exist."""
    if required_columns is None:
        required_columns = [
            "city",
            "country",
            "african_region",
            "date",
            "year",
            "month",
            "aod_mean",
            "humidity_mean_pct",
        ]

    if not csv_path.exists():
        raise ENV02PipelineError(f"Dataset file not found at '{csv_path}'. Place daily_merged.csv in data/.")

    try:
        raw_df = pd.read_csv(csv_path)
    except Exception as exc:
        raise ENV02PipelineError(f"Failed to read CSV '{csv_path}': {exc}") from exc

    if raw_df.empty:
        raise ENV02PipelineError("Loaded dataset is empty (0 rows).")

    missing_cols = [col for col in required_columns if col not in raw_df.columns]
    if missing_cols:
        raise ENV02PipelineError(f"Missing required columns for ENV-02: {missing_cols}")

    meta = {
        "raw_rows": int(len(raw_df)),
        "raw_columns": int(len(raw_df.columns)),
        "verified_columns": required_columns,
    }
    return raw_df, meta


def standardize_and_filter_env02(
    df: pd.DataFrame,
    target_region: str = "West",
    rh_threshold: float = 70.0,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """
    Stages 2 & 3: Standardize numeric and date fields, normalize units/labels,
    apply the unique West Africa filter, and assign two humidity comparison groups.
    """
    work = df.copy()
    conversion_failures = 0

    parsed_dates = pd.to_datetime(work["date"], errors="coerce")
    conversion_failures += int(parsed_dates.isna().sum() - work["date"].isna().sum())
    work["date_parsed"] = parsed_dates

    aod_num = pd.to_numeric(work["aod_mean"], errors="coerce")
    rh_num = pd.to_numeric(work["humidity_mean_pct"], errors="coerce")
    conversion_failures += int(aod_num.isna().sum() - work["aod_mean"].isna().sum())
    conversion_failures += int(rh_num.isna().sum() - work["humidity_mean_pct"].isna().sum())

    work["aod_550"] = aod_num
    work["rh_pct"] = rh_num
    work["city_clean"] = work["city"].astype(str).str.strip()
    work["region_clean"] = work["african_region"].astype(str).str.strip()

    region_mask = work["region_clean"].str.lower() == target_region.strip().lower()
    filtered = work[region_mask].copy()

    if filtered.empty:
        raise ENV02PipelineError(
            f"Unique filter for african_region='{target_region}' returned 0 rows."
        )

    filtered["humidity_group"] = np.where(
        filtered["rh_pct"].to_numpy(dtype=float) >= float(rh_threshold),
        f"Humid Regime (RH >= {rh_threshold:.0f}%)",
        f"Dry/Transitional Regime (RH < {rh_threshold:.0f}%)",
    )
    filtered["year_month"] = filtered["date_parsed"].dt.to_period("M").astype(str)

    filter_info = {
        "unique_filter": f"african_region == '{target_region}'",
        "rh_threshold_pct": float(rh_threshold),
        "rows_after_region_filter": int(len(filtered)),
        "filtered_cities": sorted(filtered["city_clean"].dropna().unique().tolist()),
        "conversion_failures_detected": int(max(0, conversion_failures)),
    }
    return filtered, filter_info


def clean_and_flag_outliers_env02(df: pd.DataFrame) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """
    Stage 4: Remove genuine duplicates on (city_clean, date_parsed), drop rows with
    missing or physically out-of-range AOD/RH/date values, and flag IQR outliers
    without silently deleting valid extreme observations.
    """
    initial_rows = int(len(df))
    working = df.copy()

    dup_mask = working.duplicated(subset=["city_clean", "date_parsed"], keep="first")
    duplicates_removed = int(dup_mask.sum())
    working = working[~dup_mask].copy()

    valid_mask = (
        working["date_parsed"].notna()
        & working["aod_550"].notna()
        & working["rh_pct"].notna()
        & np.isfinite(working["aod_550"].to_numpy(dtype=float))
        & np.isfinite(working["rh_pct"].to_numpy(dtype=float))
        & (working["aod_550"].to_numpy(dtype=float) >= 0.0)
        & (working["rh_pct"].to_numpy(dtype=float) >= 0.0)
        & (working["rh_pct"].to_numpy(dtype=float) <= 100.0)
    )
    excluded_invalid_or_missing = int((~valid_mask).sum())
    cleaned = working[valid_mask].sort_values(["date_parsed", "city_clean"]).reset_index(drop=True)

    if len(cleaned) < 5:
        raise ENV02PipelineError(
            f"Insufficient valid observations after cleaning ({len(cleaned)} rows). At least 5 required."
        )

    aod_arr = cleaned["aod_550"].to_numpy(dtype=float)
    q1_aod, q3_aod = np.percentile(aod_arr, [25.0, 75.0])
    iqr_aod = float(q3_aod - q1_aod)
    lower_fence = float(q1_aod - 1.5 * iqr_aod)
    upper_fence = float(q3_aod + 1.5 * iqr_aod)

    outlier_mask = (aod_arr < lower_fence) | (aod_arr > upper_fence)
    cleaned["aod_iqr_outlier"] = outlier_mask
    cleaned["outlier_flag_label"] = np.where(outlier_mask, "IQR Outlier", "Within 1.5x IQR")

    cleaning_summary = {
        "input_filtered_rows": initial_rows,
        "duplicates_removed": duplicates_removed,
        "missing_or_out_of_range_excluded": excluded_invalid_or_missing,
        "final_cleaned_rows": int(len(cleaned)),
        "date_range_start": str(cleaned["date_parsed"].min().date()),
        "date_range_end": str(cleaned["date_parsed"].max().date()),
        "aod_iqr_rule": {
            "q1": float(q1_aod),
            "q3": float(q3_aod),
            "iqr": iqr_aod,
            "lower_fence": lower_fence,
            "upper_fence": upper_fence,
            "flagged_outlier_count": int(np.sum(outlier_mask)),
            "flagged_outlier_pct": float(np.mean(outlier_mask) * 100.0),
        },
    }
    return cleaned, cleaning_summary


def analyze_env02_statistics(cleaned_df: pd.DataFrame) -> Dict[str, Any]:
    """
    Stage 5: Compute sample statistics (ddof=1) using NumPy for AOD at 550 nm
    and Relative Humidity (%), distribution metrics, correlation, and group comparisons.
    """
    aod = cleaned_df["aod_550"].to_numpy(dtype=float)
    rh = cleaned_df["rh_pct"].to_numpy(dtype=float)

    aod_q1, aod_q3 = np.percentile(aod, [25.0, 75.0])
    rh_q1, rh_q3 = np.percentile(rh, [25.0, 75.0])

    aod_stats = {
        "variable": "aod_mean (AOD at 550 nm)",
        "unit": "dimensionless (unitless)",
        "ddof": 1,
        "count": int(aod.size),
        "mean": float(np.mean(aod)),
        "median": float(np.median(aod)),
        "std_dev": float(np.std(aod, ddof=1)),
        "variance": float(np.var(aod, ddof=1)),
        "min": float(np.min(aod)),
        "max": float(np.max(aod)),
        "range": float(np.max(aod) - np.min(aod)),
        "q1": float(aod_q1),
        "q3": float(aod_q3),
        "iqr": float(aod_q3 - aod_q1),
        "skewness": _sample_skewness_numpy(aod),
    }

    rh_stats = {
        "variable": "humidity_mean_pct (Mean Relative Humidity)",
        "unit": "%",
        "ddof": 1,
        "count": int(rh.size),
        "mean": float(np.mean(rh)),
        "median": float(np.median(rh)),
        "std_dev": float(np.std(rh, ddof=1)),
        "variance": float(np.var(rh, ddof=1)),
        "min": float(np.min(rh)),
        "max": float(np.max(rh)),
        "range": float(np.max(rh) - np.min(rh)),
        "q1": float(rh_q1),
        "q3": float(rh_q3),
        "iqr": float(rh_q3 - rh_q1),
        "skewness": _sample_skewness_numpy(rh),
    }

    pearson_r = float(np.corrcoef(rh, aod)[0, 1]) if (np.std(rh) > 0 and np.std(aod) > 0) else float("nan")
    spearman_rho = float(
        pd.Series(rh).rank().corr(pd.Series(aod).rank(), method="pearson")
    ) if (np.std(rh) > 0 and np.std(aod) > 0) else float("nan")

    group_comparison = []
    for grp_name, grp_df in cleaned_df.groupby("humidity_group", sort=True):
        g_aod = grp_df["aod_550"].to_numpy(dtype=float)
        g_rh = grp_df["rh_pct"].to_numpy(dtype=float)
        g_q1, g_q3 = np.percentile(g_aod, [25.0, 75.0])
        group_comparison.append(
            {
                "group": str(grp_name),
                "count": int(g_aod.size),
                "aod_mean": float(np.mean(g_aod)),
                "aod_median": float(np.median(g_aod)),
                "aod_std": float(np.std(g_aod, ddof=1)),
                "aod_var": float(np.var(g_aod, ddof=1)),
                "aod_iqr": float(g_q3 - g_q1),
                "rh_mean_pct": float(np.mean(g_rh)),
                "rh_median_pct": float(np.median(g_rh)),
            }
        )

    return {
        "aod_stats": aod_stats,
        "rh_stats": rh_stats,
        "correlation": {
            "pearson_r": pearson_r,
            "spearman_rho": spearman_rho,
            "interpretation": (
                "Weak positive linear and rank association between daily mean relative humidity (%) "
                "and column AOD at 550 nm across matched West African city-day observations; "
                "correlation alone does not establish causation or hygroscopic growth mechanism without "
                "aerosol speciation and vertical profile controls."
            ),
        },
        "group_comparison": group_comparison,
    }


def generate_visualizations_env02(
    cleaned_df: pd.DataFrame,
    stats_summary: Dict[str, Any],
    static_dir: Path,
    animations_dir: Path,
) -> Dict[str, str]:
    """
    Stages 6 & 8: Generate 3 distinct static graphs (PNG) and 2 playable
    Plotly HTML data animations with Play/Pause controls from the same cleaned subset.
    """
    static_dir.mkdir(parents=True, exist_ok=True)
    animations_dir.mkdir(parents=True, exist_ok=True)

    plt.style.use("seaborn-v0_8-whitegrid")

    scatter_path = static_dir / "env02_scatter_aod_rh.png"
    fig, ax = plt.subplots(figsize=(8.5, 5.2), dpi=150)
    for grp_name, grp_df in cleaned_df.groupby("humidity_group", sort=True):
        ax.scatter(
            grp_df["rh_pct"],
            grp_df["aod_550"],
            alpha=0.35,
            s=14,
            label=f"{grp_name} (n={len(grp_df)})",
        )

    rh_all = cleaned_df["rh_pct"].to_numpy(dtype=float)
    aod_all = cleaned_df["aod_550"].to_numpy(dtype=float)
    slope, intercept = np.polyfit(rh_all, aod_all, 1)
    x_line = np.linspace(float(np.min(rh_all)), float(np.max(rh_all)), 100)
    ax.plot(x_line, slope * x_line + intercept, color="#111827", linewidth=2.0, label="Linear fit")

    r_val = stats_summary["correlation"]["pearson_r"]
    ax.set_title(f"ENV-02: AOD (550 nm) vs. Mean Relative Humidity - West Africa (r = {r_val:.3f})")
    ax.set_xlabel("Mean Relative Humidity (%)")
    ax.set_ylabel("Aerosol Optical Depth at 550 nm (unitless)")
    ax.legend(loc="upper left", frameon=True, fontsize=8.5)
    fig.tight_layout()
    fig.savefig(scatter_path)
    plt.close(fig)

    boxplot_path = static_dir / "env02_boxplot_humidity_groups.png"
    fig, ax = plt.subplots(figsize=(8.0, 5.0), dpi=150)
    groups = [grp_name for grp_name, _ in cleaned_df.groupby("humidity_group", sort=True)]
    data_by_group = [grp_df["aod_550"].to_numpy(dtype=float) for _, grp_df in cleaned_df.groupby("humidity_group", sort=True)]
    ax.boxplot(data_by_group, tick_labels=groups, patch_artist=True, showfliers=True)
    ax.set_title("ENV-02: AOD (550 nm) Distribution Across Humidity Comparison Groups")
    ax.set_xlabel("Humidity Comparison Group")
    ax.set_ylabel("Aerosol Optical Depth at 550 nm (unitless)")
    fig.tight_layout()
    fig.savefig(boxplot_path)
    plt.close(fig)

    hist_path = static_dir / "env02_histogram_aod_iqr.png"
    fig, ax = plt.subplots(figsize=(8.0, 5.0), dpi=150)
    upper_fence = stats_summary["aod_stats"]["q3"] + 1.5 * stats_summary["aod_stats"]["iqr"]
    ax.hist(aod_all, bins=40, color="#2563EB", alpha=0.80, edgecolor="white")
    ax.axvline(upper_fence, color="#DC2626", linestyle="--", linewidth=1.8, label=f"IQR Upper Fence ({upper_fence:.3f})")
    ax.set_title("ENV-02: Distribution of AOD (550 nm) and 1.5x IQR Outlier Threshold")
    ax.set_xlabel("Aerosol Optical Depth at 550 nm (unitless)")
    ax.set_ylabel("Observation Count (City-Days)")
    ax.legend(loc="upper right", frameon=True)
    fig.tight_layout()
    fig.savefig(hist_path)
    plt.close(fig)

    monthly_city = (
        cleaned_df.groupby(["year_month", "city_clean", "humidity_group"], as_index=False)
        .agg(
            mean_rh_pct=("rh_pct", "mean"),
            mean_aod_550=("aod_550", "mean"),
            obs_count=("aod_550", "count"),
        )
        .sort_values(["year_month", "city_clean"])
    )
    months = sorted(monthly_city["year_month"].unique().tolist())
    x_max = float(np.ceil(monthly_city["mean_rh_pct"].max() / 5.0) * 5.0)
    y_max = float(np.ceil(monthly_city["mean_aod_550"].max() * 10.0) / 10.0)

    common_controls = dict(
        updatemenus=[
            dict(
                type="buttons",
                direction="left",
                showactive=False,
                y=1.16,
                x=0.0,
                xanchor="left",
                yanchor="top",
                buttons=[
                    dict(label="Play", method="animate", args=[None, {"frame": {"duration": 600, "redraw": True}, "fromcurrent": True}]),
                    dict(label="Pause", method="animate", args=[[None], {"frame": {"duration": 0, "redraw": False}, "mode": "immediate"}]),
                ],
            )
        ],
        sliders=[
            dict(
                y=-0.18,
                len=1.0,
                x=0.0,
                pad=dict(t=20, b=10),
                steps=[
                    dict(method="animate", args=[[m], {"frame": {"duration": 600, "redraw": True}, "mode": "immediate"}], label=m)
                    for m in months
                ],
                active=0,
            )
        ],
        margin=dict(l=75, r=30, t=95, b=115),
    )

    frames_1 = []
    for m in months:
        sub = monthly_city[monthly_city["year_month"] == m]
        frames_1.append(
            go.Frame(
                name=m,
                data=[
                    go.Scatter(
                        x=sub["mean_rh_pct"],
                        y=sub["mean_aod_550"],
                        mode="markers+text",
                        text=sub["city_clean"],
                        textposition="top center",
                        textfont=dict(size=10),
                        marker=dict(size=11, opacity=0.88),
                    )
                ],
                layout=go.Layout(title_text=f"ENV-02 Paired Monthly City Progression ({m})"),
            )
        )

    first_sub = monthly_city[monthly_city["year_month"] == months[0]] if months else monthly_city
    fig_anim1 = go.Figure(
        data=[
            go.Scatter(
                x=first_sub["mean_rh_pct"],
                y=first_sub["mean_aod_550"],
                mode="markers+text",
                text=first_sub["city_clean"],
                textposition="top center",
                textfont=dict(size=10),
                marker=dict(size=11, opacity=0.88),
            )
        ],
        layout=go.Layout(
            title=dict(text=f"ENV-02 Paired Monthly City Progression ({months[0] if months else ''})", y=0.96),
            xaxis=dict(title="Monthly Mean Relative Humidity (%)", range=[0, max(100.0, x_max)]),
            yaxis=dict(title="Monthly Mean AOD at 550 nm (unitless)", range=[0, max(0.5, y_max)]),
            **common_controls,
        ),
        frames=frames_1,
    )
    anim1_path = animations_dir / "env02_anim_paired_monthly.html"
    fig_anim1.write_html(str(anim1_path), include_plotlyjs="cdn", full_html=True)

    monthly_city_bar = (
        cleaned_df.groupby(["year_month", "city_clean"], as_index=False)
        .agg(mean_aod_550=("aod_550", "mean"))
        .sort_values(["year_month", "city_clean"])
    )
    cities_sorted = sorted(monthly_city_bar["city_clean"].unique().tolist())
    frames_2 = []
    for m in months:
        sub = monthly_city_bar[monthly_city_bar["year_month"] == m].set_index("city_clean").reindex(cities_sorted).reset_index()
        frames_2.append(
            go.Frame(
                name=m,
                data=[go.Bar(x=sub["city_clean"], y=sub["mean_aod_550"])],
                layout=go.Layout(title_text=f"ENV-02 Monthly Mean AOD (550 nm) by City ({m})"),
            )
        )

    first_bar = monthly_city_bar[monthly_city_bar["year_month"] == months[0]].set_index("city_clean").reindex(cities_sorted).reset_index() if months else monthly_city_bar
    fig_anim2 = go.Figure(
        data=[go.Bar(x=first_bar["city_clean"], y=first_bar["mean_aod_550"])],
        layout=go.Layout(
            title=dict(text=f"ENV-02 Monthly Mean AOD (550 nm) by City ({months[0] if months else ''})", y=0.96),
            xaxis=dict(title="West African City", tickangle=-25),
            yaxis=dict(title="Monthly Mean AOD at 550 nm (unitless)", range=[0, max(0.5, y_max)]),
            **common_controls,
        ),
        frames=frames_2,
    )
    anim2_path = animations_dir / "env02_anim_city_aod_progression.html"
    fig_anim2.write_html(str(anim2_path), include_plotlyjs="cdn", full_html=True)

    return {
        "scatter_png": str(scatter_path.relative_to(static_dir.parent.parent)),
        "boxplot_png": str(boxplot_path.relative_to(static_dir.parent.parent)),
        "histogram_png": str(hist_path.relative_to(static_dir.parent.parent)),
        "anim_paired_html": str(anim1_path.relative_to(animations_dir.parent.parent)),
        "anim_city_html": str(anim2_path.relative_to(animations_dir.parent.parent)),
    }


def run_env02_pipeline(project_root: Path | None = None, target_region: str = "West", rh_threshold: float = 70.0) -> Dict[str, Any]:
    """Orchestrate Stages 1 through 8 and save cleaned dataset, tables, graphs, and animations."""
    start_perf = time.perf_counter()
    root = Path(project_root) if project_root is not None else Path(__file__).resolve().parent.parent
    raw_csv = root / "data" / "daily_merged.csv"
    cleaned_csv = root / "data" / "env02_west_africa_cleaned.csv"
    static_dir = root / "outputs" / "static"
    animations_dir = root / "outputs" / "animations"
    tables_dir = root / "outputs" / "tables"
    tables_dir.mkdir(parents=True, exist_ok=True)

    raw_df, load_meta = load_env02_dataset(raw_csv)
    filtered_df, filter_info = standardize_and_filter_env02(
        raw_df, target_region=target_region, rh_threshold=rh_threshold
    )
    cleaned_df, cleaning_summary = clean_and_flag_outliers_env02(filtered_df)
    stats_summary = analyze_env02_statistics(cleaned_df)
    outputs = generate_visualizations_env02(cleaned_df, stats_summary, static_dir, animations_dir)

    cleaned_df.to_csv(cleaned_csv, index=False)

    elapsed_ms = float((time.perf_counter() - start_perf) * 1000.0)
    report = {
        "topic_id": "ENV-02",
        "topic_title": "Aerosol Optical Depth versus Humidity",
        "student_id": "TUPM-26-1131",
        "student_surname": "Jerusalem",
        "dataset_source": "African Cities Air Quality & Weather 2025-2026 (Kaggle / Open-Meteo CAMS + ERA5, CC BY 4.0)",
        "load_meta": load_meta,
        "filter_info": filter_info,
        "cleaning_summary": cleaning_summary,
        "statistics": stats_summary,
        "outputs": {
            **outputs,
            "cleaned_csv": str(cleaned_csv.relative_to(root)),
        },
        "execution_time_ms": round(elapsed_ms, 2),
    }

    report_path = tables_dir / "env02_pipeline_results.json"
    with report_path.open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    return report


if __name__ == "__main__":
    summary = run_env02_pipeline()
    print(f"ENV-02 pipeline completed in {summary['execution_time_ms']} ms")
    print(f"Final cleaned rows: {summary['cleaning_summary']['final_cleaned_rows']}")

#!/usr/bin/env python3
"""Compare synchronized PSBGA/GPGGA data with SAFIRE AIPOV data."""

from __future__ import annotations

import argparse
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd


COMMON_NUMERIC_COLUMNS = [
    "latitude",
    "longitude",
    "altitude_m",
    "heading_deg",
    "roll_deg",
    "pitch_deg",
]


def read_layer(path: Path, layer: str) -> gpd.GeoDataFrame:
    gdf = gpd.read_file(path, layer=layer)
    if "datetime_utc" not in gdf.columns:
        raise ValueError(f"{path}:{layer} has no datetime_utc column")

    gdf["datetime_utc"] = pd.to_datetime(gdf["datetime_utc"], utc=True)
    gdf = gdf.dropna(subset=["datetime_utc"]).sort_values("datetime_utc").reset_index(drop=True)
    return gdf


def add_prefix(frame: gpd.GeoDataFrame, prefix: str) -> pd.DataFrame:
    table = pd.DataFrame(frame.drop(columns="geometry", errors="ignore"))
    return table.rename(columns={column: f"{prefix}_{column}" for column in table.columns})


def horizontal_distance_m(
    lat_a: pd.Series,
    lon_a: pd.Series,
    lat_b: pd.Series,
    lon_b: pd.Series,
) -> pd.Series:
    """Approximate horizontal distance with the haversine formula."""
    radius_m = 6_371_000.0
    lat1 = np.radians(lat_a.astype(float))
    lat2 = np.radians(lat_b.astype(float))
    dlat = lat2 - lat1
    dlon = np.radians(lon_b.astype(float) - lon_a.astype(float))

    a = np.sin(dlat / 2.0) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2.0) ** 2
    return pd.Series(2.0 * radius_m * np.arcsin(np.sqrt(a)), index=lat_a.index)


def angular_delta_deg(a: pd.Series, b: pd.Series) -> pd.Series:
    """Return a - b wrapped to [-180, 180] degrees."""
    return (a - b + 180.0) % 360.0 - 180.0


def compare(
    psbga: gpd.GeoDataFrame,
    safire: gpd.GeoDataFrame,
    tolerance: pd.Timedelta | None,
) -> gpd.GeoDataFrame:
    psbga_prefixed = add_prefix(psbga, "psbga")
    safire_prefixed = add_prefix(safire, "safire")

    matched = pd.merge_asof(
        safire_prefixed,
        psbga_prefixed,
        left_on="safire_datetime_utc",
        right_on="psbga_datetime_utc",
        direction="nearest",
        tolerance=tolerance,
    )

    matched["time_delta_s"] = (
        matched["safire_datetime_utc"] - matched["psbga_datetime_utc"]
    ).dt.total_seconds()

    for column in COMMON_NUMERIC_COLUMNS:
        safire_column = f"safire_{column}"
        psbga_column = f"psbga_{column}"
        if safire_column in matched.columns and psbga_column in matched.columns:
            if column == "heading_deg":
                matched[f"delta_{column}"] = angular_delta_deg(matched[safire_column], matched[psbga_column])
            else:
                matched[f"delta_{column}"] = matched[safire_column] - matched[psbga_column]

    matched["horizontal_distance_m"] = horizontal_distance_m(
        matched["safire_latitude"],
        matched["safire_longitude"],
        matched["psbga_latitude"],
        matched["psbga_longitude"],
    )

    geometry = gpd.points_from_xy(matched["safire_longitude"], matched["safire_latitude"])
    return gpd.GeoDataFrame(matched, geometry=geometry, crs="EPSG:4326")


def print_range(name: str, gdf: gpd.GeoDataFrame) -> None:
    print(
        f"{name}: {len(gdf)} rows, "
        f"{gdf['datetime_utc'].min()} to {gdf['datetime_utc'].max()}"
    )


def print_summary(compared: gpd.GeoDataFrame) -> None:
    matched = compared.dropna(subset=["psbga_datetime_utc"])
    print(f"matched rows: {len(matched)} / {len(compared)}")

    summary_columns = [
        "time_delta_s",
        "horizontal_distance_m",
        "delta_latitude",
        "delta_longitude",
        "delta_altitude_m",
        "delta_heading_deg",
        "delta_roll_deg",
        "delta_pitch_deg",
    ]
    available = [column for column in summary_columns if column in matched.columns]
    if not available:
        return

    summary = matched[available].agg(["count", "mean", "std", "min", "median", "max"])
    print(summary.to_string(float_format=lambda value: f"{value:.6f}"))


def plot_comparison(compared: gpd.GeoDataFrame, output: Path) -> None:
    import matplotlib.pyplot as plt

    matched = compared.dropna(subset=["psbga_datetime_utc"]).copy()
    if matched.empty:
        raise ValueError("Cannot plot comparison: no matched rows.")

    time_min = matched["safire_datetime_utc"].min()
    elapsed_min = (matched["safire_datetime_utc"] - time_min).dt.total_seconds() / 60.0

    fig, axes = plt.subplots(4, 1, figsize=(12, 10), sharex=True)

    axes[0].plot(elapsed_min, matched["time_delta_s"] * 1000.0, linewidth=0.8)
    axes[0].set_ylabel("time offset\n(ms)")
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(elapsed_min, matched["horizontal_distance_m"], linewidth=0.8)
    axes[1].set_ylabel("horizontal\nerror (m)")
    axes[1].grid(True, alpha=0.3)

    axes[2].plot(elapsed_min, matched["delta_altitude_m"], linewidth=0.8)
    axes[2].set_ylabel("altitude\nSAFIRE-PSBGA (m)")
    axes[2].grid(True, alpha=0.3)

    for column, label in [
        ("delta_heading_deg", "heading"),
        ("delta_roll_deg", "roll"),
        ("delta_pitch_deg", "pitch"),
    ]:
        if column in matched.columns:
            axes[3].plot(elapsed_min, matched[column], linewidth=0.8, label=label)
    axes[3].set_ylabel("attitude\nSAFIRE-PSBGA (deg)")
    axes[3].set_xlabel(f"minutes since {time_min}")
    axes[3].grid(True, alpha=0.3)
    axes[3].legend(loc="best")

    fig.suptitle("PSBGA/GPGGA vs SAFIRE comparison")
    fig.tight_layout()
    fig.savefig(output, dpi=150)
    plt.close(fig)
    print(f"wrote comparison figure to {output}")


def plot_heading_difference(compared: gpd.GeoDataFrame, output: Path, ylim: tuple[float, float]) -> None:
    import matplotlib.pyplot as plt

    matched = compared.dropna(subset=["psbga_datetime_utc", "delta_heading_deg"]).copy()
    if matched.empty:
        raise ValueError("Cannot plot heading difference: no matched heading rows.")

    time_min = matched["safire_datetime_utc"].min()
    elapsed_min = (matched["safire_datetime_utc"] - time_min).dt.total_seconds() / 60.0
    delta = matched["delta_heading_deg"]
    rolling_delta = delta.rolling(1000, center=True, min_periods=1).median()

    fig, (ax, hist_ax) = plt.subplots(
        1,
        2,
        figsize=(13, 5),
        width_ratios=[4, 1],
        sharey=True,
    )
    ax.plot(elapsed_min, delta, color="0.55", linewidth=0.35, alpha=0.35, label="samples")
    ax.plot(elapsed_min, rolling_delta, color="tab:blue", linewidth=1.6, label="rolling median")
    ax.axhline(0.0, color="black", linewidth=0.8, alpha=0.6)
    ax.axhline(delta.median(), color="tab:red", linewidth=1.0, linestyle="--", label=f"median {delta.median():.2f} deg")
    ax.set_xlabel(f"minutes since {time_min}")
    ax.set_ylabel("heading difference SAFIRE-PSBGA (deg)")
    ax.set_ylim(*ylim)
    ax.set_title("Heading difference over time")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="lower right")

    hist_ax.hist(delta, bins=120, orientation="horizontal", color="tab:blue", alpha=0.75)
    hist_ax.axhline(0.0, color="black", linewidth=0.8, alpha=0.6)
    hist_ax.axhline(delta.median(), color="tab:red", linewidth=1.0, linestyle="--")
    hist_ax.set_xlabel("count")
    hist_ax.set_title("distribution")
    hist_ax.grid(True, axis="y", alpha=0.3)

    fig.suptitle(
        "Heading difference "
        f"(mean {delta.mean():.2f} deg, median {delta.median():.2f} deg, "
        f"min {delta.min():.2f} deg, max {delta.max():.2f} deg)"
    )
    fig.tight_layout()
    fig.savefig(output, dpi=150)
    plt.close(fig)
    print(f"wrote heading difference figure to {output}")


def write_output(compared: gpd.GeoDataFrame, output: Path) -> None:
    if output.suffix.lower() == ".gpkg":
        compared.to_file(output, layer="psbga_safire_compare", driver="GPKG")
    elif output.suffix.lower() == ".csv":
        table = compared.drop(columns="geometry").copy()
        table.to_csv(output, index=False)
    else:
        raise ValueError("Output must end with .gpkg or .csv")
    print(f"wrote {len(compared)} comparison rows to {output}")


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--psbga",
        type=Path,
        default=Path("piper01_psbga_gpgga_sync.gpkg"),
        help="PSBGA/GPGGA synchronized GeoPackage",
    )
    parser.add_argument(
        "--safire",
        type=Path,
        default=Path("/home/paugam/Data/ATR_test/flight01/safire/piper01_safire.gpkg"),
        help="SAFIRE AIPOV GeoPackage",
    )
    parser.add_argument("--psbga-layer", default="psbga_gpgga_sync")
    parser.add_argument("--safire-layer", default="aipov")
    parser.add_argument(
        "--tolerance-ms",
        type=float,
        default=20.0,
        help="Nearest-time match tolerance in milliseconds. Use a negative value for no tolerance.",
    )
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=Path("piper01_psbga_safire_compare.gpkg"),
        help="Output comparison file, .gpkg or .csv",
    )
    parser.add_argument("--no-output", action="store_true", help="Only print the summary")
    parser.add_argument(
        "--figure",
        type=Path,
        default=Path("piper01_psbga_safire_compare.png"),
        help="Output comparison figure. Use --no-figure to skip.",
    )
    parser.add_argument("--no-figure", action="store_true", help="Do not write a comparison figure")
    parser.add_argument(
        "--heading-figure",
        type=Path,
        default=Path("piper01_heading_difference.png"),
        help="Output heading-difference figure. Use --no-heading-figure to skip.",
    )
    parser.add_argument(
        "--heading-ymin",
        type=float,
        default=-90.0,
        help="Minimum y-axis value for heading-difference figure.",
    )
    parser.add_argument(
        "--heading-ymax",
        type=float,
        default=0.0,
        help="Maximum y-axis value for heading-difference figure.",
    )
    parser.add_argument("--no-heading-figure", action="store_true", help="Do not write the heading-difference figure")
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    tolerance = None if args.tolerance_ms < 0 else pd.Timedelta(milliseconds=args.tolerance_ms)

    psbga = read_layer(args.psbga, args.psbga_layer)
    safire = read_layer(args.safire, args.safire_layer)
    print_range("PSBGA/GPGGA", psbga)
    print_range("SAFIRE", safire)

    compared = compare(psbga, safire, tolerance)
    print_summary(compared)

    if not args.no_output:
        write_output(compared, args.output)
    if not args.no_figure:
        plot_comparison(compared, args.figure)
    if not args.no_heading_figure:
        plot_heading_difference(compared, args.heading_figure, (args.heading_ymin, args.heading_ymax))


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Synchronize PSBGA attitude records with interpolated GPGGA GNSS positions.

The input log may contain binary packets mixed with ASCII NMEA sentences. This
script scans the raw bytes for $PSBGA and $GPGGA sentences, parses them, and
creates a GeoDataFrame at the PSBGA frequency by default.
"""

from __future__ import annotations

import argparse
from datetime import date, datetime, time, timedelta, timezone
import re
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
from shapely.geometry import Point


SENTENCE_START_RE = re.compile(rb"\$(?:PSBGA|GPGGA),")
CHECKSUM_RE = re.compile(rb"\*[0-9A-Fa-f]{2}")
MAX_SENTENCE_LEN = 160


def nmea_time_to_seconds(value: str) -> float:
    """Convert an NMEA hhmmss.sss time string to seconds since midnight."""
    if not value:
        return np.nan

    try:
        raw = float(value)
    except ValueError:
        return np.nan

    hours = int(raw // 10000)
    minutes = int((raw - hours * 10000) // 100)
    seconds = raw - hours * 10000 - minutes * 100
    return hours * 3600 + minutes * 60 + seconds


def unwrap_seconds_of_day(seconds: pd.Series) -> pd.Series:
    """Make seconds-of-day monotonic if the log crosses midnight."""
    values = seconds.to_numpy(dtype=float)
    if len(values) == 0:
        return seconds

    unwrapped = values.copy()
    offset = 0.0
    previous = values[0]
    for i, current in enumerate(values):
        if i == 0 or np.isnan(current):
            continue
        if not np.isnan(previous) and current + offset < previous - 12 * 3600:
            offset += 24 * 3600
        unwrapped[i] = current + offset
        previous = unwrapped[i]
    return pd.Series(unwrapped, index=seconds.index)


def seconds_to_datetime(seconds: pd.Series, base_date: date) -> pd.Series:
    """Convert unwrapped seconds to timezone-aware UTC datetimes."""
    start = datetime.combine(base_date, time.min, tzinfo=timezone.utc)
    values = [
        start + timedelta(seconds=float(value)) if pd.notna(value) else pd.NaT
        for value in seconds
    ]
    return pd.Series(pd.to_datetime(values, utc=True), index=seconds.index)


def dm_to_decimal_degrees(value: str, hemisphere: str) -> float:
    """Convert NMEA ddmm.mmmm or dddmm.mmmm coordinates to decimal degrees."""
    if not value:
        return np.nan

    try:
        raw = float(value)
    except ValueError:
        return np.nan

    degrees = int(raw // 100)
    minutes = raw - degrees * 100
    decimal = degrees + minutes / 60.0
    if hemisphere in {"S", "W"}:
        decimal *= -1.0
    return decimal


def strip_checksum(sentence: str) -> str:
    return sentence.split("*", 1)[0]


def parse_psbga(sentence: str) -> dict[str, object] | None:
    parts = strip_checksum(sentence).split(",")
    if len(parts) < 12 or parts[0] != "$PSBGA":
        return None

    row: dict[str, object] = {
        "psbga_sentence": sentence,
        "time_raw": parts[1],
        "seconds_of_day": nmea_time_to_seconds(parts[1]),
        "psbga_status": parts[2],
        "roll_deg": pd.to_numeric(parts[3], errors="coerce"),
        "pitch_deg": pd.to_numeric(parts[4], errors="coerce"),
        "heading_deg": pd.to_numeric(parts[5], errors="coerce"),
        "psbga_value_4": pd.to_numeric(parts[6], errors="coerce"),
        "psbga_value_5": pd.to_numeric(parts[7], errors="coerce"),
        "psbga_value_6": pd.to_numeric(parts[8], errors="coerce"),
        "psbga_mode": parts[9],
        "psbga_flag_1": parts[10],
        "psbga_flag_2": parts[11],
    }
    return row


def parse_gpgga(sentence: str) -> dict[str, object] | None:
    parts = strip_checksum(sentence).split(",")
    if len(parts) < 15 or parts[0] != "$GPGGA":
        return None

    row: dict[str, object] = {
        "gpgga_sentence": sentence,
        "time_raw": parts[1],
        "seconds_of_day": nmea_time_to_seconds(parts[1]),
        "latitude": dm_to_decimal_degrees(parts[2], parts[3]),
        "longitude": dm_to_decimal_degrees(parts[4], parts[5]),
        "fix_quality": pd.to_numeric(parts[6], errors="coerce"),
        "num_satellites": pd.to_numeric(parts[7], errors="coerce"),
        "hdop": pd.to_numeric(parts[8], errors="coerce"),
        "altitude_m": pd.to_numeric(parts[9], errors="coerce"),
        "altitude_unit": parts[10],
        "geoid_separation_m": pd.to_numeric(parts[11], errors="coerce"),
        "geoid_unit": parts[12],
        "dgps_age_s": pd.to_numeric(parts[13], errors="coerce"),
        "dgps_station_id": parts[14],
    }
    return row


def iter_nmea_sentences(data: bytes) -> tuple[list[str], int]:
    """Extract PSBGA/GPGGA sentences from arbitrary byte offsets.

    The log can contain binary packets before or after an ASCII sentence, so this
    does not use line starts. It closes each sentence on its checksum marker.
    """
    sentences: list[str] = []
    incomplete = 0

    for start_match in SENTENCE_START_RE.finditer(data):
        start = start_match.start()
        window = data[start : start + MAX_SENTENCE_LEN]
        checksum_match = CHECKSUM_RE.search(window)
        if checksum_match is None:
            incomplete += 1
            continue

        end = start + checksum_match.end()
        sentence = data[start:end].decode("ascii", errors="ignore")
        sentences.append(sentence)

    return sentences, incomplete


def extract_sentences(path: Path, base_date: date) -> tuple[pd.DataFrame, pd.DataFrame]:
    data = path.read_bytes()
    psbga_rows: list[dict[str, object]] = []
    gpgga_rows: list[dict[str, object]] = []

    sentences, incomplete = iter_nmea_sentences(data)
    if incomplete:
        print(f"Warning: skipped {incomplete} PSBGA/GPGGA starts without a checksum within {MAX_SENTENCE_LEN} bytes.")
    print(f"Complete PSBGA/GPGGA sentences found: {len(sentences)}")

    for sentence in sentences:
        if sentence.startswith("$PSBGA"):
            row = parse_psbga(sentence)
            if row is not None:
                psbga_rows.append(row)
        elif sentence.startswith("$GPGGA"):
            row = parse_gpgga(sentence)
            if row is not None:
                gpgga_rows.append(row)

    psbga = pd.DataFrame(psbga_rows)
    gpgga = pd.DataFrame(gpgga_rows)

    for frame in (psbga, gpgga):
        if frame.empty:
            continue
        frame["time_s"] = unwrap_seconds_of_day(frame["seconds_of_day"])
        frame["datetime_utc"] = seconds_to_datetime(frame["time_s"], base_date)
        frame.dropna(subset=["time_s"], inplace=True)
        frame.sort_values("time_s", inplace=True)
        frame.drop_duplicates(subset=["time_s"], keep="first", inplace=True)
        frame.reset_index(drop=True, inplace=True)

    return psbga, gpgga


def nearest_series(source: pd.DataFrame, target_time: np.ndarray, column: str) -> pd.Series:
    right = source[["time_s", column]].dropna(subset=["time_s"]).sort_values("time_s")
    left = pd.DataFrame({"time_s": target_time})
    matched = pd.merge_asof(
        left,
        right,
        on="time_s",
        direction="nearest",
    )
    return matched[column]


def output_path_with_suffix(path: Path, suffix: str) -> Path:
    return path.with_name(f"{path.stem}{suffix}{path.suffix}")


def interpolate_gnss_to_psbga(psbga: pd.DataFrame, gpgga: pd.DataFrame) -> gpd.GeoDataFrame:
    if psbga.empty:
        raise ValueError("No PSBGA sentences were found.")
    if gpgga.empty:
        raise ValueError("No GPGGA sentences were found.")

    target = psbga.copy()
    target_time = target["time_s"].to_numpy(dtype=float)

    for column in ["latitude", "longitude", "altitude_m", "geoid_separation_m", "hdop", "dgps_age_s"]:
        valid = gpgga[["time_s", column]].dropna()
        if len(valid) < 2:
            target[column] = np.nan
            continue
        target[column] = np.interp(
            target_time,
            valid["time_s"].to_numpy(dtype=float),
            valid[column].to_numpy(dtype=float),
            left=np.nan,
            right=np.nan,
        )

    for column in ["fix_quality", "num_satellites"]:
        target[column] = nearest_series(gpgga, target_time, column).to_numpy()

    target["gnss_interpolated"] = target[["latitude", "longitude"]].notna().all(axis=1)
    target["gnss_source"] = "GPGGA_interpolated_to_PSBGA_time"

    geometry = [
        Point(lon, lat) if pd.notna(lon) and pd.notna(lat) else None
        for lon, lat in zip(target["longitude"], target["latitude"], strict=True)
    ]
    return gpd.GeoDataFrame(target, geometry=geometry, crs="EPSG:4326")


def interpolate_psbga_to_gnss(psbga: pd.DataFrame, gpgga: pd.DataFrame) -> gpd.GeoDataFrame:
    if psbga.empty:
        raise ValueError("No PSBGA sentences were found.")
    if gpgga.empty:
        raise ValueError("No GPGGA sentences were found.")

    target = gpgga.copy()
    target_time = target["time_s"].to_numpy(dtype=float)

    for column in [
        "roll_deg",
        "pitch_deg",
        "heading_deg",
        "psbga_value_4",
        "psbga_value_5",
        "psbga_value_6",
    ]:
        valid = psbga[["time_s", column]].dropna()
        if len(valid) < 2:
            target[column] = np.nan
            continue
        target[column] = np.interp(
            target_time,
            valid["time_s"].to_numpy(dtype=float),
            valid[column].to_numpy(dtype=float),
            left=np.nan,
            right=np.nan,
        )

    for column in ["psbga_status", "psbga_mode", "psbga_flag_1", "psbga_flag_2"]:
        target[column] = nearest_series(psbga, target_time, column).to_numpy()

    target["psbga_interpolated"] = target[["roll_deg", "pitch_deg", "heading_deg"]].notna().all(axis=1)
    target["psbga_source"] = "PSBGA_interpolated_to_GPGGA_time"

    geometry = [
        Point(lon, lat) if pd.notna(lon) and pd.notna(lat) else None
        for lon, lat in zip(target["longitude"], target["latitude"], strict=True)
    ]
    return gpd.GeoDataFrame(target, geometry=geometry, crs="EPSG:4326")


def write_output(gdf: gpd.GeoDataFrame, output: Path) -> None:
    suffix = output.suffix.lower()
    if suffix == ".gpkg":
        gdf.to_file(output, layer="psbga_gpgga_sync", driver="GPKG")
    elif suffix in {".geojson", ".json"}:
        gdf.to_file(output, driver="GeoJSON")
    elif suffix == ".parquet":
        gdf.to_parquet(output)
    elif suffix == ".csv":
        table = gdf.drop(columns="geometry").copy()
        table["wkt"] = gdf.geometry.to_wkt()
        table.to_csv(output, index=False)
    else:
        raise ValueError("Output must end with .gpkg, .geojson, .parquet, or .csv")


def plot_frequency(mm: gpd.GeoDataFrame, title: str, output: Path | None = None) -> None:
    if "datetime_utc" not in mm.columns:
        raise ValueError("Cannot plot frequency: datetime_utc column is missing.")
    if len(mm) < 2:
        raise ValueError("Cannot plot frequency: at least two datetime rows are required.")

    import matplotlib.pyplot as plt

    datetimes = pd.to_datetime(mm["datetime_utc"], utc=True).sort_values()
    diffmm = datetimes.diff().dropna()
    diffmmss = [xx.total_seconds() for xx in diffmm]
    diffmmss_array = np.array(diffmmss)
    valid_diffmmss = diffmmss_array[diffmmss_array > 0]

    if len(valid_diffmmss) == 0:
        raise ValueError("Cannot plot frequency: all datetime intervals are zero or invalid.")

    ax = plt.subplot(111)
    ax.plot(1.0 / valid_diffmmss)
    ax.set_xlabel("sample")
    ax.set_ylabel("frequency (Hz)")
    ax.set_title(title)
    plt.tight_layout()

    if output is not None:
        plt.savefig(output, dpi=150)
        print(f"Wrote frequency plot: {output}")
    else:
        plt.show()


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Read PSBGA and GPGGA sentences and build a synchronized GeoDataFrame.",
    )
    parser.add_argument("input", type=Path, help="Input mixed binary/NMEA log, e.g. test01.TXT")
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=Path("psbga_gpgga_sync.gpkg"),
        help="PSBGA-frequency output file: .gpkg, .geojson, .parquet, or .csv",
    )
    parser.add_argument(
        "--gga-output",
        type=Path,
        default=None,
        help="GPGGA-frequency output file. Default: add _gga_freq before --output suffix.",
    )
    parser.add_argument(
        "--drop-outside-gnss",
        action="store_true",
        help="Drop PSBGA rows outside the GPGGA interpolation time range.",
    )
    parser.add_argument(
        "--date",
        type=date.fromisoformat,
        default=date.today(),
        help="UTC date to combine with NMEA time-of-day, formatted YYYY-MM-DD. Default: today.",
    )
    parser.add_argument(
        "--plot-frequency",
        action="store_true",
        help="Plot the frequency from datetime_utc after writing the GeoPackage outputs.",
    )
    parser.add_argument(
        "--plot-target",
        choices=["psbga", "gga"],
        default="gga",
        help="Which final GeoPackage frequency to plot. Default: gga.",
    )
    parser.add_argument(
        "--frequency-plot-output",
        type=Path,
        default=None,
        help="Optional image output path for the frequency plot, e.g. frequency.png. If omitted, show the plot window.",
    )
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()

    psbga, gpgga = extract_sentences(args.input, args.date)
    gdf = interpolate_gnss_to_psbga(psbga, gpgga)
    if args.drop_outside_gnss:
        gdf = gdf[gdf["gnss_interpolated"]].copy()

    gga_gdf = interpolate_psbga_to_gnss(psbga, gpgga)
    gga_output = args.gga_output or output_path_with_suffix(args.output, "_gga_freq")

    write_output(gdf, args.output)
    write_output(gga_gdf, gga_output)

    print(f"PSBGA records: {len(psbga)}")
    print(f"GPGGA records: {len(gpgga)}")
    print(f"PSBGA-frequency output records: {len(gdf)}")
    print(f"GNSS interpolated records: {int(gdf['gnss_interpolated'].sum())}")
    print(f"GPGGA-frequency output records: {len(gga_gdf)}")
    print(f"PSBGA interpolated records: {int(gga_gdf['psbga_interpolated'].sum())}")
    print(f"Wrote PSBGA-frequency file: {args.output}")
    print(f"Wrote GPGGA-frequency file: {gga_output}")

    if args.plot_frequency:
        plot_gdf = gdf if args.plot_target == "psbga" else gga_gdf
        plot_label = "PSBGA-frequency output" if args.plot_target == "psbga" else "GPGGA-frequency output"
        plot_frequency(plot_gdf, plot_label, args.frequency_plot_output)


if __name__ == "__main__":
    main()

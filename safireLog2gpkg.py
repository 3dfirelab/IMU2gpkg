import pandas as pd
import geopandas as gpd
from shapely.geometry import Point
from pathlib import Path
import re

infile = "/home/paugam/Data/ATR_test/flight01/safire/az260002_PH-579_C_AIPOV_2026-05-20_083548.log"
outfile = "/home/paugam/Data/ATR_test/flight01/safire/piper01_safire.gpkg"

date_match = re.search(r"_(\d{4}-\d{2}-\d{2})_", Path(infile).name)
if not date_match:
    raise ValueError(f"Could not find YYYY-MM-DD date in input filename: {infile}")
log_date = pd.Timestamp(date_match.group(1), tz="UTC")

cols = [
    "datetime_utc", "heading_deg", "roll_deg", "pitch_deg",
    "rot_rate_xv1", "rot_rate_xv2", "rot_rate_xv3",
    "lin_acc_xv1", "lin_acc_xv2", "lin_acc_xv3",
    "latitude", "longitude", "altitude_m",
    "north_velocity", "east_velocity", "vertical_velocity",
    "along_velocity_xv1", "across_velocity_xv2", "down_velocity_xv3",
    "true_course", "status"
]

rows = []

with open(infile, "r", encoding="utf-8") as f:
    for line in f:
        line = line.strip()
        if not line or not line.startswith("$AIPOV"):
            continue

        body = line.split("*")[0]
        parts = body.split(",")

        values = parts[1:]
        row = dict(zip(cols, values))

        for k, v in row.items():
            if k != "datetime_utc":
                row[k] = pd.to_numeric(v)

        rows.append(row)

df = pd.DataFrame(rows)

time_parts = df["datetime_utc"].astype(str).str.split(".", n=1, expand=True)
time_whole = time_parts[0].str.zfill(6)
time_fraction = time_parts[1].fillna("0") if time_parts.shape[1] > 1 else pd.Series("0", index=df.index)
seconds_since_midnight = (
    pd.to_numeric(time_whole.str[0:2]) * 3600
    + pd.to_numeric(time_whole.str[2:4]) * 60
    + pd.to_numeric(time_whole.str[4:6])
    + pd.to_numeric("0." + time_fraction)
)
df["datetime_utc"] = log_date + pd.to_timedelta(seconds_since_midnight, unit="s")

gdf = gpd.GeoDataFrame(
    df,
    geometry=[
        Point(lon, lat)
        for lon, lat in zip(df["longitude"], df["latitude"])
    ],
    crs="EPSG:4326"
)

gdf.to_file(outfile, layer="aipov", driver="GPKG")

print(f"Wrote {len(gdf)} points to {outfile}")

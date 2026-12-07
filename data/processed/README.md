# Processed data – NYC taxi-demand MLFE project

Clean, hourly data built from the NYC TLC trip records (Dec 2022 – Dec 2024).
Every data needed for the models and predictions is in this folder

## Files

| File | What it is |
|---|---|
| `zone_hour_{service}_{year}.parquet` (9 files) | Pickups and drop-offs per taxi zone per hour. One file per service (`yellow`, `green`, `fhvhv`) per year (`2022`, `2023`, `2024`). |
| `weather_nyc_hourly.parquet` | Hourly weather for New York City during timeline |
| `zone_neighbors.parquet` | Which taxi zones border each other by less than or equal 50 ft |

`fhvhv` = high-volume for-hire vehicles (Uber, Lyft).
The 2022 files only contain December 2022, so that there is data for the 168 hour predictions for January 2023.

## How to load everything as one table

```python
import pandas as pd
from pathlib import Path

out = Path("../data/processed")

# All trip files (3 services x 3 years) combined into one table
df = pd.concat([pd.read_parquet(f) for f in sorted(out.glob("zone_hour_*.parquet"))], ignore_index=True)

# Add weather (same for every zone in a given hour)
weather = pd.read_parquet(out / "weather_nyc_hourly.parquet")
df = df.merge(weather, on="date_hour", how="left")

# Sort so each zone's hours are in order 
df = df.sort_values(["service", "LocationID", "date_hour"]).reset_index(drop=True)

# Neighbor list 
neighbors = pd.read_parquet(out / "zone_neighbors.parquet")
```

The full table is about 14.4 million rows, load one service each if laptop runs out of memory.

## Columns

### `zone_hour_*` files

| Column | Meaning |
|---|---|
| `LocationID` | Taxi zone number (1–263). It's a label, not a quantity – nearby numbers are **not** nearby zones. |
| `Borough` | e.g. Manhattan, Brooklyn |
| `Zone` | Zone name, e.g. Midtown Center |
| `date_hour` | Start of the hour, New York local time (e.g. 2023-01-05 08:00 = 8:00–8:59) |
| `pickups` | Number of pickups in this zone during this hour (0 if none) |
| `dropoffs` | Number of drop-offs in this zone during this hour (0 if none) |
| `avg_trip_mins` | Average trip length in minutes, for trips picked up this hour. Empty (NaN) if no usable trips. |
| `avg_trip_dist` | Average trip distance in miles, for trips picked up this hour. Empty (NaN) if no usable trips. |
| `service` | `yellow`, `green` or `fhvhv` |


### `weather_nyc_hourly.parquet`

| Column | Meaning |
|---|---|
| `date_hour` | Same as above|
| `temperature` | in °F |
| `precipitation` | Inches of rain/snow in that hour |
| `wind_speed` | mph |

Source: Open-Meteo archive API with New York City (40.7128, -74.0060).

### `zone_neighbors.parquet`

| Column | Meaning |
|---|---|
| `LocationID` | taxi zone |
| `neighbor_id` | zone whose border touches it (within 50 ft) |

Each pair is listed both ways (A→B and B→A). Some zones do not have neighbors(for example if they're islands)

## Cleaning rules

1. Pickups only count if the pickup time is inside the month the file covers and the pickup zone is 1–263.
2. Drop-offs count if the drop-off time is valid and the drop-off zone is 1–263(no out of state drop-offs counted).
3. Trips under 1 minute with zero distance were removed.
4. Trips with durations outside more than 3 hours or distances more than 100 miles still count as pickups and drop-offs, but are left out of the averages to avoid small number of trips skewing the stats.
5. Zones 264 (unknown location) and 265 (outside NYC) are excluded – they aren't real taxi zones and we are doing NYC taxi predictions.

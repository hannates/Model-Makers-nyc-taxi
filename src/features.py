from __future__ import annotations
from pathlib import Path
import numpy as np
import pandas as pd
from pandas.tseries.holiday import USFederalHolidayCalendar
REPO = Path(__file__).resolve().parents[1]
PROCESSED = REPO / "data" / "processed"
FEATURES_DIR = REPO / "data" / "features"
SERVICES = ("yellow", "green", "fhvhv")
FIRST_TARGET_HOUR = pd.Timestamp("2023-01-01 00:00")
SPRING_FORWARD = pd.to_datetime(["2023-03-12 02:00", "2024-03-10 02:00"])
FALL_BACK = pd.to_datetime(["2023-11-05 01:00", "2024-11-03 01:00"])
FEATURE_GROUPS: dict[str, list[str]] = {
    "categorical": ["LocationID", "Borough"],
    "calendar": [
        "hour", "dow", "month", "is_weekend", "is_holiday",
        "hour_sin", "hour_cos", "dow_sin", "dow_cos",
    ],
    "lags": ["lag_1", "lag_2", "lag_3", "lag_24", "lag_168"],
    "rolling": [
        "roll_mean_3", "roll_mean_24", "roll_mean_168",
        "roll_std_24", "same_hour_mean_4w",
    ],
    "trend": ["trend_3", "trend_24"],
    "neighbors": ["nbr_lag_1", "nbr_roll_mean_3", "nbr_lag_168", "has_neighbors"],
    "weather": ["temp_lag_1", "precip_lag_1", "wind_lag_1", "precip_sum_3", "is_rain_lag_1"],
    "dropoffs": ["drop_lag_1", "drop_sum_3"],
    "congestion": ["zone_speed_3", "zone_trip_mins_3", "city_speed_1", "city_trip_mins_1"],
    "cross_service": [
        f"xs_{s}_{f}" for s in SERVICES for f in ("lag_1", "lag_24", "roll_mean_24")
    ],
}
ID_COLS = ["service", "LocationID", "Borough", "Zone", "date_hour"]
TARGET_COLS = ["pickups", "y", "valid_target", "dst_fallback_hour"]
BASE_FEATURES = [
    c for g in ("calendar", "lags", "rolling", "trend", "neighbors",
                "weather", "dropoffs", "congestion")
    for c in FEATURE_GROUPS[g]
]
def shift(x: np.ndarray, k: int) -> np.ndarray:
    """out[t] = x[t-k]; the first k rows are NaN."""
    out = np.full_like(x, np.nan, dtype=np.float64)
    out[k:] = x[:-k]
    return out
def past_sum(x: np.ndarray, w: int, start_lag: int = 1) -> np.ndarray:
    """Sum of x over hours t-start_lag-w+1 .. t-start_lag (a w-hour window ending start_lag hours ago).
    NaN until enough history exists. NaNs in x are treated as 0."""
    x0 = np.nan_to_num(x.astype(np.float64))
    c = np.vstack([np.zeros((1, x.shape[1])), np.cumsum(x0, axis=0)]) 
    T = x.shape[0]
    out = np.full((T, x.shape[1]), np.nan)
    hi = np.arange(T) - start_lag + 1       
    lo = hi - w
    ok = lo >= 0
    out[ok] = c[hi[ok]] - c[lo[ok]]
    return out
def past_mean(x: np.ndarray, w: int, start_lag: int = 1) -> np.ndarray:
    return past_sum(x, w, start_lag) / w
def to_matrix(df: pd.DataFrame, col: str, hours: pd.DatetimeIndex, zones: np.ndarray) -> np.ndarray:
    m = df.pivot(index="date_hour", columns="LocationID", values=col)
    return m.reindex(index=hours, columns=zones).to_numpy(dtype=np.float64)
def _load_service(service: str) -> pd.DataFrame:
    files = sorted(PROCESSED.glob(f"zone_hour_{service}_*.parquet"))
    return pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
def _calendar(hours: pd.DatetimeIndex) -> pd.DataFrame:
    hol = USFederalHolidayCalendar().holidays(hours.min().normalize(), hours.max())
    cal = pd.DataFrame(index=hours)
    cal["hour"] = hours.hour.astype(np.int8)
    cal["dow"] = hours.dayofweek.astype(np.int8)  
    cal["month"] = hours.month.astype(np.int8)
    cal["is_weekend"] = (cal["dow"] >= 5).astype(np.int8)
    cal["is_holiday"] = hours.normalize().isin(hol).astype(np.int8)
    cal["hour_sin"] = np.sin(2 * np.pi * cal["hour"] / 24)
    cal["hour_cos"] = np.cos(2 * np.pi * cal["hour"] / 24)
    cal["dow_sin"] = np.sin(2 * np.pi * cal["dow"] / 7)
    cal["dow_cos"] = np.cos(2 * np.pi * cal["dow"] / 7)
    return cal
def _weather(hours: pd.DatetimeIndex) -> pd.DataFrame:
    w = pd.read_parquet(PROCESSED / "weather_nyc_hourly.parquet").set_index("date_hour").reindex(hours)
    wind_col = "windspeed" if "windspeed" in w else "wind_speed"
    out = pd.DataFrame(index=hours)
    out["temp_lag_1"] = w["temperature"].shift(1)
    out["precip_lag_1"] = w["precipitation"].shift(1)
    out["wind_lag_1"] = w[wind_col].shift(1)
    out["precip_sum_3"] = w["precipitation"].shift(1).rolling(3, min_periods=3).sum()
    out["is_rain_lag_1"] = (out["precip_lag_1"] > 0).astype(np.int8)
    return out

def _adjacency(zones: np.ndarray) -> np.ndarray:
    nb = pd.read_parquet(PROCESSED / "zone_neighbors.parquet")
    pos = {z: i for i, z in enumerate(zones)}
    A = np.zeros((len(zones), len(zones)))
    for a, b in nb[["LocationID", "neighbor_id"]].itertuples(index=False):
        if a in pos and b in pos and a != b:
            A[pos[a], pos[b]] = 1.0
    return A
def _service_matrices(service: str, hours, zones) -> dict[str, np.ndarray]:
    df = _load_service(service)
    P = to_matrix(df, "pickups", hours, zones)
    D = to_matrix(df, "dropoffs", hours, zones)
    mins = to_matrix(df, "avg_trip_mins", hours, zones)
    dist = to_matrix(df, "avg_trip_dist", hours, zones)
    assert not np.isnan(P).any(), f"{service}: hourly grid has gaps"
    zone_info = df.drop_duplicates("LocationID").set_index("LocationID").loc[zones, ["Borough", "Zone"]]
    return {"P": P, "D": D, "mins": mins, "dist": dist, "zone_info": zone_info}

def _service_features(m: dict, A: np.ndarray) -> dict[str, np.ndarray]:
    P, D, mins, dist = m["P"], m["D"], m["mins"], m["dist"]
    lp = np.log1p
    f: dict[str, np.ndarray] = {}
    for k in (1, 2, 3, 24, 168):
        f[f"lag_{k}"] = lp(shift(P, k))

    r3, r24, r168 = past_mean(P, 3), past_mean(P, 24), past_mean(P, 168)
    f["roll_mean_3"], f["roll_mean_24"], f["roll_mean_168"] = lp(r3), lp(r24), lp(r168)
    lP = lp(P)
    m1 = past_mean(lP, 24)
    m2 = past_mean(lP ** 2, 24)
    f["roll_std_24"] = np.sqrt(np.clip(m2 - m1 ** 2, 0, None))
    f["same_hour_mean_4w"] = lp(np.mean([shift(P, 168 * k) for k in (1, 2, 3, 4)], axis=0))

    f["trend_3"] = lp(r3) - lp(past_mean(P, 3, start_lag=4))
    f["trend_24"] = lp(r24) - lp(past_mean(P, 24, start_lag=25))
    deg = A.sum(axis=1)
    has_nb = deg > 0
    safe = np.where(has_nb, deg, 1.0)
    def nbr_mean(x):
        out = (np.nan_to_num(x) @ A.T) / safe
        out[np.isnan(x).any(axis=1)] = np.nan   
        out[:, ~has_nb] = 0.0
        return out
    f["nbr_lag_1"] = lp(nbr_mean(shift(P, 1)))
    f["nbr_roll_mean_3"] = lp(nbr_mean(r3))
    f["nbr_lag_168"] = lp(nbr_mean(shift(P, 168)))
    f["has_neighbors"] = np.broadcast_to(has_nb.astype(np.float64), P.shape)

    f["drop_lag_1"] = lp(shift(D, 1))
    f["drop_sum_3"] = lp(past_sum(D, 3))
    valid = ~np.isnan(mins) & ~np.isnan(dist) & (mins > 0)
    w_n = np.where(valid, P, 0.0)
    w_min = np.where(valid, mins * P, 0.0)
    w_dist = np.where(valid, dist * P, 0.0)
    n3, min3, dist3 = past_sum(w_n, 3), past_sum(w_min, 3), past_sum(w_dist, 3)
    city_n, city_min, city_dist = (shift(x.sum(axis=1, keepdims=True), 1) for x in (w_n, w_min, w_dist))
    with np.errstate(divide="ignore", invalid="ignore"):
        city_speed = 60 * city_dist / city_min
        city_mins = city_min / city_n
        zone_speed = np.where(min3 > 0, 60 * dist3 / min3, np.nan)
        zone_mins = np.where(n3 > 0, min3 / n3, np.nan)
    city_speed = pd.Series(city_speed.ravel()).ffill().to_numpy()[:, None]
    city_mins = pd.Series(city_mins.ravel()).ffill().to_numpy()[:, None]
    zone_speed = np.clip(zone_speed, 0, 60)
    zone_speed = np.where(np.isnan(zone_speed), city_speed, zone_speed)
    zone_mins = np.where(np.isnan(zone_mins), city_mins, zone_mins)
    f["zone_speed_3"] = zone_speed
    f["zone_trip_mins_3"] = zone_mins
    f["city_speed_1"] = np.broadcast_to(city_speed, P.shape)
    f["city_trip_mins_1"] = np.broadcast_to(city_mins, P.shape)
    return f


def build_all(services=SERVICES, out_dir: Path = FEATURES_DIR, verbose: bool = True) -> None:
    """Build and save data/features/features_{service}.parquet for each service."""
    out_dir.mkdir(parents=True, exist_ok=True)
    ref = pd.read_parquet(PROCESSED / "zone_hour_yellow_2023.parquet", columns=["LocationID"])
    zones = np.sort(ref["LocationID"].unique())
    w = pd.read_parquet(PROCESSED / "weather_nyc_hourly.parquet", columns=["date_hour"])
    hours = pd.date_range(w["date_hour"].min(), w["date_hour"].max(), freq="h")
    A = _adjacency(zones)
    cal = _calendar(hours)
    wx = _weather(hours)
    mats = {s: _service_matrices(s, hours, zones) for s in SERVICES}
    xs = {}
    for s in SERVICES:
        P = mats[s]["P"]
        xs[f"xs_{s}_lag_1"] = np.log1p(shift(P, 1))
        xs[f"xs_{s}_lag_24"] = np.log1p(shift(P, 24))
        xs[f"xs_{s}_roll_mean_24"] = np.log1p(past_mean(P, 24))

    t0 = hours.get_loc(FIRST_TARGET_HOUR)
    keep_hours = hours[t0:]
    Tn, Z = len(keep_hours), len(zones)
    def long(x):  
        return np.ascontiguousarray(np.asarray(x)[t0:].T).ravel()
    for s in services:
        m = mats[s]
        feats = _service_features(m, A)
        zi = m["zone_info"]
        out = pd.DataFrame({
            "service": pd.Categorical([s] * (Tn * Z), categories=list(SERVICES)),
            "LocationID": np.repeat(zones, Tn).astype(np.int16),
            "Borough": pd.Categorical(np.repeat(zi["Borough"].to_numpy(), Tn)),
            "Zone": pd.Categorical(np.repeat(zi["Zone"].to_numpy(), Tn)),
            "date_hour": np.tile(keep_hours.to_numpy(), Z),
        })
        P_long = long(m["P"])
        out["pickups"] = P_long.astype(np.int32)
        out["y"] = np.log1p(P_long).astype(np.float32)
        out["valid_target"] = (~out["date_hour"].isin(SPRING_FORWARD)).astype(np.int8)
        out["dst_fallback_hour"] = out["date_hour"].isin(FALL_BACK).astype(np.int8)

        for c in FEATURE_GROUPS["calendar"]:
            v = np.tile(cal[c].to_numpy()[t0:], Z)
            out[c] = v if c in ("hour", "dow", "month", "is_weekend", "is_holiday") else v.astype(np.float32)
        for c in FEATURE_GROUPS["weather"]:
            v = np.tile(wx[c].to_numpy()[t0:], Z)
            out[c] = v.astype(np.int8 if c == "is_rain_lag_1" else np.float32)
        for c, x in feats.items():
            out[c] = long(x).astype(np.int8 if c == "has_neighbors" else np.float32)
        for c, x in xs.items():
            out[c] = long(x).astype(np.float32)
        path = out_dir / f"features_{s}.parquet"
        out.to_parquet(path, index=False, compression="zstd")
        if verbose:
            print(f"{s}: {len(out):,} rows x {out.shape[1]} cols -> {path.relative_to(REPO)}")

def load_features(service: str, columns: list[str] | None = None,
                  start: str | None = None, end: str | None = None) -> pd.DataFrame:
    """Load the feature table for one service (optionally a subset of columns / dates)."""
    path = FEATURES_DIR / f"features_{service}.parquet"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found: run build_all() first")
    filters = []
    if start:
        filters.append(("date_hour", ">=", pd.Timestamp(start)))
    if end:
        filters.append(("date_hour", "<", pd.Timestamp(end)))
    cols = None if columns is None else list(dict.fromkeys(ID_COLS + TARGET_COLS + columns))
    return pd.read_parquet(path, columns=cols, filters=filters or None)
if __name__ == "__main__":
    build_all()

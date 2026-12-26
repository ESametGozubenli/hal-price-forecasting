"""Derive fixed HAL direction classes from validated, as-of regression forecasts."""
import numpy as np
import pandas as pd

from common.training.selection import proposed_price_correction

LIMITS = {"short_term": 7, "weekly": 4, "monthly": 6}
THRESHOLDS = {"short_term": 3, "weekly": 3, "monthly": 5}
KEY = ["series_id", "forecast_origin"]
DAY = pd.Timedelta(np.timedelta64(1, "D"))


def calculate_percentage_change(reference, midpoint):
    ref, mid = np.broadcast_arrays(np.asarray(reference, float), np.asarray(midpoint, float))
    valid = np.isfinite(ref) & (ref > 0) & np.isfinite(mid)
    return np.divide(100 * (mid - ref), ref, out=np.full(ref.shape, np.nan), where=valid)


def classify_price_direction(reference, midpoint, task):
    ref, mid = np.broadcast_arrays(np.asarray(reference, float), np.asarray(midpoint, float))
    valid = np.isfinite(ref) & (ref > 0) & np.isfinite(mid)
    # Protect inclusive equality from a few floating operations on prices.
    distance = mid - ref
    boundary = ref * (THRESHOLDS[task] / 100)
    with np.errstate(invalid="ignore"):
        tolerance = 4 * np.spacing(np.maximum(np.abs(mid), np.abs(ref)))
    return np.where(valid, np.select([distance < -boundary-tolerance, distance > boundary+tolerance],
                                    [0., 2.], default=1.), np.nan)


def corrected_prices(low, high):
    fixed = proposed_price_correction(low, high)
    return fixed.corrected_min.to_numpy(), fixed.corrected_max.to_numpy()


def derive(forecasts, references, task, *, regression_model_versions, data_snapshot_date):
    """Forecast rows contain only prices and keys; references contain observed history evidence."""
    cols = KEY + ["horizon", "target_start", "target_end", "raw_min", "raw_max"]
    refcols = KEY + ["reference_period_start", "reference_period_end", "reference_mid_price",
                     "reference_observations", "reference_sections"]
    f, r = forecasts[cols].copy(), references[refcols].copy()
    for frame, fields in ((f, ("forecast_origin", "target_start", "target_end")),
                          (r, ("forecast_origin", "reference_period_start", "reference_period_end"))):
        for field in fields:
            x = pd.to_datetime(frame[field], format="ISO8601")
            if x.isna().any() or x.dt.tz is not None or not x.eq(x.dt.normalize()).all():
                raise ValueError(f"{field}: İstanbul takvim günü gerekli")
            frame[field] = x
        if frame.series_id.isna().any() or frame.series_id.astype(str).str.strip().eq("").any():
            raise ValueError("Seri kimliği gerekli")
    if r.duplicated(KEY).any() or f.duplicated(KEY+["horizon"]).any():
        raise ValueError("Tekrarlı seri, başlangıç veya horizon anahtarı")
    if not f.horizon.isin(range(1, LIMITS[task]+1)).all():
        raise ValueError("Geçersiz horizon")
    f["horizon"] = f.horizon.astype(int)
    if task == "monthly":
        expected = (f.forecast_origin.dt.to_period("M")+(f.horizon-1).to_numpy()).dt.to_timestamp()
        end = expected + pd.offsets.MonthEnd(0)
        valid_origin = f.forecast_origin.dt.is_month_start
    else:
        stride = 1 if task == "short_term" else 7
        expected = f.forecast_origin + pd.to_timedelta((f.horizon-1)*stride+1, unit="D")
        end = expected + (stride-1)*DAY
        valid_origin = True
    f["bad_alignment"] = ~(valid_origin & f.target_start.eq(expected) & f.target_end.eq(end))
    f["missing"] = f[["raw_min", "raw_max"]].isna().any(axis=1)
    f["bad_price"] = ~np.isfinite(f[["raw_min", "raw_max"]].to_numpy(dtype=float)).all(axis=1) & ~f.missing
    f["negative"] = (f.raw_min.lt(0) | f.raw_max.lt(0)) & ~f.missing & ~f.bad_price
    f["inverted"] = f.raw_min.gt(f.raw_max) & ~f.missing & ~f.bad_price
    f["predicted_min_price"], f["predicted_max_price"] = corrected_prices(f.raw_min,f.raw_max)
    f["paired"] = ~(f.missing|f.bad_price|f.bad_alignment)
    if task == "short_term":
        f = f.groupby(KEY, as_index=False, observed=True).agg(
            horizon_count=("horizon","size"), paired_horizons=("paired","sum"),
            target_start=("target_start","min"),target_end=("target_end","max"),
            bad_alignment=("bad_alignment","any"), missing=("missing","any"),bad_price=("bad_price","any"),
            negative=("negative","sum"),inverted=("inverted","sum"),raw_min=("raw_min","mean"),
            raw_max=("raw_max","mean"),predicted_min_price=("predicted_min_price","mean"),
            predicted_max_price=("predicted_max_price","mean"))
        f = r[KEY].merge(f,on=KEY,how="outer",validate="one_to_one")
        for field in ("bad_alignment","missing","bad_price"):
            f[field] = f[field].astype("boolean").fillna(False).to_numpy(dtype=bool)
        for field in ("horizon_count","paired_horizons","negative","inverted"):
            f[field] = f[field].fillna(0).astype(int)
        f["target_start"],f["target_end"]=f.forecast_origin+DAY,f.forecast_origin+7*DAY
        incomplete=f.horizon_count.ne(7)
        f["horizon"]=pd.NA
    else:
        incomplete=np.zeros(len(f),bool)
    f = f.merge(r,on=KEY,how="left",validate="many_to_one")
    origin=f.forecast_origin
    end=f.reference_period_end
    start=f.reference_period_start
    expected_start=(origin-pd.offsets.MonthBegin(1)) if task=="monthly" else origin-7*DAY
    invalid_ref=~np.isfinite(f.reference_mid_price) | f.reference_mid_price.le(0)
    ref_alignment=(start.notna() & ~start.eq(expected_start)) | (end.notna() & ~end.eq(origin-DAY))
    if task=="monthly":
        ref_alignment |= ~origin.dt.is_month_start
        enough=f.reference_observations.ge(np.ceil(.4*((end-start).dt.days+1))) & f.reference_sections.ge(3)
    else:
        enough=f.reference_observations.ge(4)
    f["forecast_status"]=np.select(
        [f.bad_alignment | ref_alignment, f.bad_price, incomplete, f.missing,
         f.reference_observations.notna() & ~enough, invalid_ref | ~enough],
        ["ALIGNMENT_ERROR","INVALID_PRICE","INCOMPLETE_HORIZON","MISSING_PREDICTION",
         "INSUFFICIENT_HISTORY","INVALID_REFERENCE"],default="VALID")
    f["unavailable_reason"]=f.forecast_status.where(f.forecast_status.ne("VALID"))
    f["predicted_mid_price"]=(f.predicted_min_price+f.predicted_max_price)/2
    valid=f.forecast_status.eq("VALID")
    f["predicted_change_pct"]=pd.Series(calculate_percentage_change(f.reference_mid_price,f.predicted_mid_price)).where(valid)
    for name, mid in (("direction_class",f.predicted_mid_price),("raw_direction_class",(f.raw_min+f.raw_max)/2)):
        f[name]=pd.Series(classify_price_direction(f.reference_mid_price,mid,task)).where(valid).astype("Int8")
    f["direction_label"]=f.direction_class.map({0:"Düşüş",1:"Yatay",2:"Artış"})
    f["flat_threshold_pct"]=THRESHOLDS[task]
    f["direction_source"]="REGRESSION_DERIVED"
    f["task"]=task
    f["target_month"]=f.target_start.dt.strftime("%Y-%m") if task=="monthly" else pd.NA
    f["regression_model_versions"]=regression_model_versions
    f["data_snapshot_date"]=pd.Timestamp(data_snapshot_date)
    return f.drop(columns=["bad_alignment","bad_price","missing","paired"],errors="ignore")


def derive_short_term_direction(forecasts, references, **context):
    return derive(forecasts,references,"short_term",**context)


def derive_weekly_direction(forecasts, references, **context):
    return derive(forecasts,references,"weekly",**context)


def derive_monthly_direction(forecasts, references, **context):
    return derive(forecasts,references,"monthly",**context)




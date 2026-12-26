"""Historical feature functions preserved from Burak v15 and v16 project handoff."""
import numpy as np
import pandas as pd
DAY = pd.Timedelta(np.timedelta64(1,"D"))
PRICES = ["min_price","max_price","mid_price"]

KINDS = ["min","max","mid"]

LAGS = (1,3,7,14,30)

WINDOWS = (7,14,30)

IDENTITY = ["series_id","product_id","product_name","category","unit"]

def for_series(observed, last_origin, delay):
    observations = observed.set_index("date")
    first = observations.index.min()
    calendar = pd.date_range(first - 30 * DAY, last_origin)
    values = observations[PRICES].reindex(calendar)
    available = values.shift(delay)
    result = {}
    observation_dates = pd.Series(calendar, index=calendar).where(values.min_price.notna())
    result["last_price_date"] = observation_dates.shift(delay).ffill()
    result["days_since_last_record"] = (pd.Series(calendar,index=calendar)-result["last_price_date"]).dt.days
    for kind, price in zip(KINDS,PRICES):
        result[f"last_{kind}_price"] = available[price].ffill()
        for lag in LAGS:
            result[f"{kind}_lag_{lag}d"] = values[price].shift(lag) if lag >= delay else np.nan
        for days in WINDOWS:
            rolling = available[price].rolling(days, min_periods=1)
            result[f"{kind}_rolling_mean_{days}d"] = rolling.mean()
            result[f"{kind}_rolling_std_{days}d"] = rolling.std(ddof=0).clip(lower=0)
            result[f"{kind}_rolling_min_{days}d"] = rolling.min()
            result[f"{kind}_rolling_max_{days}d"] = rolling.max()
            result[f"{kind}_rolling_count_{days}d"] = rolling.count().fillna(0).astype("int8")
            result[f"{kind}_change_{days}d_pct"] = (
                result[f"last_{kind}_price"] / result[f"{kind}_lag_{days}d"] - 1
            ) * 100
    result["relative_price_spread"] = (
        (result["last_max_price"]-result["last_min_price"]) / result["last_mid_price"])
    latest_week = result["mid_rolling_mean_7d"]
    result["mid_two_week_change_pct"] = (latest_week / latest_week.shift(7) - 1) * 100
    for days in WINDOWS:
        result[f"record_count_{days}d"] = result[f"mid_rolling_count_{days}d"]
    for days in (7,30):
        result[f"coverage_ratio_{days}d"] = result[f"record_count_{days}d"] / days
    frame = pd.DataFrame(result, index=calendar).loc[first + delay*DAY:]
    frame = frame.reset_index(names="forecast_origin")
    for col in IDENTITY:
        frame[col] = observed[col].iloc[0]
    return frame[[*IDENTITY,*result.keys(),"forecast_origin"]]

WEEK_WINDOWS = (7,14,21,28,56,84,182,364)

def weekly_history(block,raw,first,last):
    obs=raw.set_index("date")[PRICES]
    dates=pd.date_range(first, last+28*DAY)
    grid=obs.reindex(dates)
    origins=pd.DatetimeIndex(block.forecast_origin)
    results=block.rename(columns={"forecast_origin":"reference_date"}).copy()
    result={}
    end=origins-DAY
    for w in WEEK_WINDOWS:
        count=grid.mid_price.rolling(w,min_periods=1).count().fillna(0)
        result[f"weekhistory_count_{w}d"]=count.reindex(end).to_numpy(dtype="int16")
        result[f"weekhistory_coverage_{w}d"]=result[f"weekhistory_count_{w}d"]/w
        for k,col in zip(KINDS,PRICES):
            win=grid[col].rolling(w,min_periods=1)
            current=win.mean().reindex(end).to_numpy()
            previous=win.mean().reindex(end-w*DAY).to_numpy()
            if w in (7,14):
                result[f"weekhistory_{k}_adjacent_change_{w}d_pct"]=(current/previous-1)*100
                continue  # Preserve v15’s equivalent price statistics without duplicating them.
            for name,v in [("mean",current),("std",win.std(ddof=0).clip(lower=0).reindex(end).to_numpy()),
                           ("min",win.min().reindex(end).to_numpy()),("max",win.max().reindex(end).to_numpy())]:
                result[f"weekhistory_{k}_{name}_{w}d"]=v
            result[f"weekhistory_{k}_adjacent_change_{w}d_pct"]=(current/previous-1)*100
    for k,col in zip(KINDS,PRICES):
        result[f"weekhistory_{k}_mean_same_week_last_year"]=grid[col].rolling(7,min_periods=1).mean().reindex(end-364*DAY).to_numpy()
    result["origin_month"]=origins.month
    result["origin_day_of_week"]=origins.dayofweek
    return pd.concat([results,pd.DataFrame(result,index=results.index)],axis=1),grid

MONTH_LAGS = (1, 2, 3, 6, 12, 24)
MONTH_WINDOWS = (3, 6, 12)
ID = IDENTITY[1:]

def monthly_history(raw, block, first, last, *, inference_origin=None):
    periods=pd.period_range(first,last,freq="M")
    g=raw.groupby(raw.date.dt.to_period("M"))
    m=pd.DataFrame(index=periods)
    m["calendar_days"]=periods.days_in_month
    m["observation_count"]=g.size().reindex(periods,fill_value=0)
    m["coverage_ratio"]=m.observation_count/m.calendar_days
    m["last_observation_date"]=g.date.max().reindex(periods)
    m["complete_archive_month"]=(periods.start_time>=first)&(periods.end_time.normalize()<=last)
    m["label_available_at"]=periods.end_time.normalize()+DAY
    for k,col in zip(KINDS,PRICES):
        m[f"{k}_mean"]=g[col].mean().reindex(periods)
        m[f"{k}_std"]=g[col].std(ddof=0).reindex(periods)
        complete=m[f"{k}_mean"].where(m.complete_archive_month)
        m[f"{k}_change_pct"]=(complete/complete.shift(1)-1)*100
    m["reference_month"]=periods.astype(str)
    m["series_id"]=raw.series_id.iloc[0]
    starts=periods[m.complete_archive_month.to_numpy() & (periods.end_time.normalize()+DAY>=raw.date.min()+DAY)]
    feat=pd.DataFrame(index=periods)
    feat["reference_date"]=periods.end_time.normalize()+DAY
    feat["origin_year"]=periods.year
    feat["origin_month"]=periods.month
    feat["origin_month_sin"]=np.sin(2*np.pi*(periods.month-1)/12)
    feat["origin_month_cos"]=np.cos(2*np.pi*(periods.month-1)/12)
    feat["reference_month"]=periods.astype(str)
    feat["series_id"]=raw.series_id.iloc[0]
    for col in ID:
        feat[col]=raw[col].iloc[0]
    for w in MONTH_WINDOWS:
        eligible_count=m.observation_count.where(m.complete_archive_month)
        feat[f"months_observed_{w}m"]=eligible_count.gt(0).rolling(w,min_periods=1).sum()
        feat[f"observation_count_{w}m"]=eligible_count.rolling(w,min_periods=1).sum()
        feat[f"coverage_{w}m"]=feat[f"observation_count_{w}m"]/m.calendar_days.where(m.complete_archive_month).rolling(w,min_periods=1).sum()
    for k in KINDS:
        prices=m[f"{k}_mean"].where(m.complete_archive_month)
        for lag in MONTH_LAGS:
            feat[f"{k}_month_lag_{lag}"]=prices.shift(lag-1)
        for w in MONTH_WINDOWS:
            r=prices.rolling(w,min_periods=1)
            for stat in ("mean","std","min","max"):
                feat[f"{k}_month_roll_{stat}_{w}"]=r.std(ddof=0).clip(lower=0) if stat=="std" else getattr(r,stat)()
        for d in (1,3,6,12):
            feat[f"{k}_month_change_{d}m_pct"]=(prices/prices.shift(d)-1)*100
    feat=feat.loc[starts].reset_index(drop=True)
    if inference_origin is not None:
        feat=feat.loc[feat.reference_date.eq(inference_origin)]
    take=block.rename(columns={"forecast_origin":"reference_date"})
    cols=["last_price_date","days_since_last_record",*[f"last_{k}_price" for k in KINDS],
          "relative_price_spread", "record_count_7d","record_count_14d","record_count_30d"]
    assert take.reference_date.is_unique
    features=feat.merge(take[["reference_date",*cols]],on="reference_date",how="left",validate="one_to_one")
    assert len(features)==len(feat) and features.last_price_date.notna().all()
    assert (features.last_price_date+DAY).le(features.reference_date).all()
    return m,features



def monthly_inference(raw, origin, archive_start):
    """Build as-of HAL features using v16 monthly history and v17.1 calendar names."""
    block = for_series(raw, origin, 1).tail(1)
    months, history = monthly_history(raw, block, archive_start, origin - DAY, inference_origin=origin)
    row = history.loc[history.reference_date.eq(origin)].rename(columns={
        "origin_year": "reference_year", "origin_month": "reference_month_number",
        "origin_month_sin": "reference_month_sin", "origin_month_cos": "reference_month_cos",
    })
    if row.empty:
        return row, pd.DataFrame()
    row = row.assign(origin_year=origin.year, origin_month=origin.month,
                     origin_month_sin=np.sin(2*np.pi*(origin.month-1)/12),
                     origin_month_cos=np.cos(2*np.pi*(origin.month-1)/12))
    months = months.loc[months.complete_archive_month]
    target_month = origin.to_period("M")
    seasonal = []
    for horizon in range(1, 7):
        record = {"horizon": horizon}
        for years in (1, 2):
            period = target_month + horizon - 1 - 12*years
            record[f"seasonal_source_{years}y_end"] = period.end_time.normalize()
            for kind in KINDS:
                values = months[f"{kind}_mean"]
                record[f"{kind}_target_month_{years}y_ago"] = values.get(period, np.nan)
        for kind in KINDS:
            record[f"baseline_seasonal_{kind}"] = record[f"{kind}_target_month_1y_ago"]
        seasonal.append(record)
    return row, pd.DataFrame(seasonal)


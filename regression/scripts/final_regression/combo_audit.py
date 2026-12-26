"""Read-only independent ZIP and temporal lineage verification."""
from hashlib import sha256
import json
from pathlib import Path
import sys
import traceback
from zipfile import ZipFile

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent / "external_combo_work"
PACK = ROOT / "19_Dis_Etken_Dogrulama"
P = Path(__file__).resolve().parents[3]
ZIP = (Path(__file__).resolve().parents[3] / "data/incoming/19_Motorin_TUFE_TarimGFE_Dogrulanmis_Veriler.zip")
EXPECTED = "c0cbf688dd13bcb2a782e76f150b54bfd6f6ddfee966200b87084bb2ccbfb9c6"
RES = {"daily": 3949, "weekly": 3949, "monthly": 129}
KEY = "reference_date"
FX_CONFIG = P/"configs/external_fx/feature_allowlist.json"
COST = ["cpi_annual_change_pct", "cpi_monthly_change_pct", "agri_input_change_3m_pct",
        "gfe_genel_yillik_pct", "gfe_monthly_pct"]
POLICY = {"E3": {"diesel_days": 1, "timezone": "Europe/Istanbul", "cutoff": "00:00"},
          "E-COST": {"cpi_months": 2, "gfe_months": 3, "timezone": "Europe/Istanbul", "cutoff": "00:00"}}
SOURCE = P/"data/regression/burak_17_1/source"


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def sha(path):
    with Path(path).open("rb") as file:
        import hashlib
        return hashlib.file_digest(file, "sha256").hexdigest()


def verify_zip():
    assert ZIP.stat().st_size == 506637 and sha(ZIP) == EXPECTED
    with ZipFile(ZIP) as zipfile:
        assert zipfile.testzip() is None
        prefix = PACK.name + "/"
        hashes = {n.strip().lstrip("*"): h for h, n in
                  (line.split(maxsplit=1) for line in zipfile.read(prefix+"SHA256SUMS.txt").decode("utf-8-sig").splitlines() if line.strip())}
        members = {n.removeprefix(prefix) for n in zipfile.namelist() if n.startswith(prefix) and not n.endswith("/")}
        assert members == set(hashes) | {"SHA256SUMS.txt"} and len(hashes) == 117
        for name, value in hashes.items():
            assert sha256(zipfile.read(prefix+name)).hexdigest() == value == sha(PACK/name), name
    return len(hashes)


def close(a, b):
    np.testing.assert_allclose(a, b, rtol=1e-9, atol=1e-9, equal_nan=True)


def past(origins, times):
    pos = times.searchsorted(pd.DatetimeIndex(origins), side="right") - 1
    assert (pos < len(times)).all()
    return pos


def gather(series, pos):
    return pd.Series(np.where(pos >= 0, series.to_numpy()[pos], np.nan))


def check_diesel(patches):
    sys.path.insert(0, str(ROOT/"vendor"))
    raw = []
    for path in sorted((PACK/"data/raw/epdk").glob("*.xls")):
        meta = read(path.with_suffix(".meta.json"))
        assert sha(path) == meta["sha256"]
        book = pd.read_excel(path, engine="xlrd").dropna(how="all")
        assert len(book) == meta["expected_rows"]
        assert book["İl"].eq("İSTANBUL (AVRUPA)").all() and book.Marka.eq("OPET").all()
        assert book["Yakıt Tipi"].eq("Motorin").all()
        dates = pd.to_datetime(book["Tarih"], format="%d.%m.%Y")
        assert dates.between(pd.Timestamp(meta["start"]), pd.Timestamp(meta["end"])).all()
        raw.append(pd.DataFrame({"date": dates, "price": book.Fiyat, "source": path.name}))
    assert len(raw) == 44
    values = pd.concat(raw).sort_values("date", ignore_index=True)
    assert len(values) == 1252 and values.date.is_unique and values.price.gt(0).all()
    assert str(values.date.iloc[0].date()) == "2016-01-01" and str(values.date.iloc[-1].date()) == "2026-11-06"
    declared = pd.read_csv(PACK/"data/verified/diesel_source.csv", parse_dates=["reference_date","assumed_available_date"])
    assert values.date.equals(declared.reference_date) and values.source.equals(declared.source_file)
    close(values.price, declared.value)
    old = pd.read_csv(PACK/"data/raw/diesel_previous.csv", parse_dates=["tarih"]).set_index("tarih",verify_integrity=True)
    close(values.date.map(old.motorin_tl_litre), values.price)
    assert declared.release_date.isna().all() and declared.effective_date.isna().all()
    assert declared.unit.eq("TL/L").all()
    times = pd.DatetimeIndex(values.date) + pd.Timedelta(days=1)
    assert times.equals(pd.DatetimeIndex(declared.assumed_available_date))
    for resolution, patch in patches.items():
        dates = patch[KEY]
        index = pd.DatetimeIndex(dates)
        eligible = past(index, times)
        assert (eligible >= 0).all()
        price = gather(values.price, eligible)
        obs_date = pd.DatetimeIndex(values.date.iloc[eligible])
        age = (index - obs_date).days
        close(price, patch.diesel_price)
        close(age, patch.diesel_data_age_days)
        assert obs_date.equals(pd.DatetimeIndex(pd.to_datetime(patch.diesel_observation_date)))
        assert times[eligible].equals(pd.DatetimeIndex(pd.to_datetime(patch.diesel_available_date)))
        assert (times[eligible] <= index).all()
        for lag in (7, 30):
            old_price = gather(values.price, past(index - pd.Timedelta(days=lag), times))
            close((price/old_price-1)*100, patch[f"diesel_change_{lag}d_pct"])
        for days in (14,30):
            assert np.array_equal(age > days, patch[f"diesel_stale_gt_{days}d"].astype(bool))
        assert patch.diesel_stale_flag.equals(patch.diesel_stale_gt_30d)
        if resolution == "daily":
            observed_hal = values.date.between(index.min(), index.max())
            assert observed_hal.sum() == 1245 and len(set(eligible)) == 1246
            daily = pd.Series(price.to_numpy(), index=index)
            max_age = int(max(age))
        if resolution == "weekly":
            for days in (7,28,84):
                close(daily.rolling(days, min_periods=days).mean().reindex(index), patch[f"diesel_price_mean_{days}d"])
                close((daily/daily.shift(days)*100-100).reindex(index), patch[f"diesel_price_change_{days}d_pct"])
        if resolution == "monthly":
            counts = daily.resample("MS").count()
            means = daily.resample("MS").mean().where(counts.eq(counts.index.days_in_month))
            close(means.shift(1).reindex(index), patch.diesel_price_last_complete_month_mean)
            for months in (1,3,12):
                close(((means/means.shift(months)-1)*100).shift(1).reindex(index),
                      patch[f"diesel_price_complete_month_change_{months}m_pct"])
    return {"excel": len(raw), "records": len(values), "in_hal": int(observed_hal.sum()), "used_dates": len(set(past(daily.index,times))),
            "latest_age": max_age, "equal_consecutive": int(values.price.eq(values.price.shift()).sum()),
            "post_hal": int(values.date.gt(daily.index.max()).sum()), "real_publications": 0}


def cube(name, selection):
    raw = read(PACK/"data/raw"/f"{name}.json")
    axes = []
    for column in raw["id"]:
        index = raw["dimension"][column]["category"]["index"]
        axes.append(sorted(index,key=index.get) if isinstance(index,dict) else index)
    time_index = raw["id"].index("TIME_PERIOD")
    out = []
    for month in axes[time_index]:
        coords = [axis.index(month if column=="TIME_PERIOD" else selection.get(column,axis[0]))
                  for axis, column in zip(axes, raw["id"])]
        flat = np.ravel_multi_index(coords, raw["size"])
        out.append(raw["value"].get(str(flat)))
    return pd.Series(out,index=pd.PeriodIndex(axes[time_index],freq="M"),dtype=float).sort_index()


def check_cost(patches):
    info = {}
    for name, delay, n, subgroup in (("cpi",2,262,None),("gfe",3,141,"2")):
        table = pd.read_csv(PACK/"data/verified"/f"{name}_source_snapshot.csv",
                            parse_dates=["reference_month","assumed_available_date","release_date"])
        general = table if name=="cpi" else table.loc[table.series_id.eq("genel")].reset_index(drop=True)
        assert len(general) == n and general.reference_month.is_unique
        for col, code, unit in (("index","1","IX"),("monthly_pct","2","RO"),("annual_pct","4","RO")):
            roles = {"DEGISIM":code}
            if subgroup:
                roles.update(TARIMSAL_FIYAT_1437=subgroup, UNIT_MEASURE=unit)
            from_cube = cube(name, roles)
            assert pd.DatetimeIndex(general.reference_month).equals(from_cube.index.to_timestamp())
            close(general[col],from_cube)
        assumed = (pd.PeriodIndex(general.reference_month,freq="M")+delay).to_timestamp()
        assert assumed.equals(pd.DatetimeIndex(general.assumed_available_date))
        assert general.release_date.notna().sum() == 1
        evidence = pd.read_csv(PACK/"metadata/bulletin_evidence.csv", parse_dates=["reference_month","release_date"])
        one = evidence.loc[evidence.variable.eq(name)].iloc[0]
        declared = general.loc[general.reference_month.eq(one.reference_month)].iloc[0]
        assert declared.release_date == one.release_date
        close([declared.monthly_pct,declared.annual_pct],[one.monthly_pct,one.annual_pct])
        expected = (general["index"]/general["index"].shift(3)-1)*100
        stats = dict(records=n, real_publications=1, assumptions_months=delay)
        if name=="gfe":
            close(general.change_3m_pct,expected)
            prior = pd.read_csv(PACK/"data/raw/gfe_previous.csv").set_index("referans_ay")
            log = np.log(general["index"]).diff(3)
            close(log, general.reference_month.dt.strftime("%Y-%m").map(prior.gfe_genel_degisim_3ay))
            stats["max_old_new_pp"] = float((expected-log*100).abs().max())
            stats["subgroup_index_months"] = table.loc[~table.series_id.eq("genel")].groupby("series_id")["index"].count().to_dict()
        pairs = {"cpi_monthly_change_pct":"monthly_pct","cpi_annual_change_pct":"annual_pct"} if name=="cpi" else {
            "gfe_monthly_pct":"monthly_pct","gfe_genel_yillik_pct":"annual_pct","agri_input_change_3m_pct":"change_3m_pct"}
        for resolution, patch in patches.items():
            origins = pd.DatetimeIndex(patch[KEY])
            pos = past(origins,assumed)
            assert (pos >= 0).all() and (assumed[pos] <= origins).all()
            assert assumed[pos].equals(pd.DatetimeIndex(patch[f"{name}_assumed_available_date"]))
            actual = pd.DatetimeIndex(general.reference_month.iloc[pos])
            assert actual.equals(pd.DatetimeIndex(patch[f"{name}_reference_month"])) and (actual < origins).all()
            for target, raw in pairs.items():
                close(patch[target],gather(general[raw],pos))
                if target != "gfe_genel_yillik_pct":
                    assert patch[target].notna().all()
            actual_release = pd.DatetimeIndex(patch[f"{name}_verified_release_available_date"])
            assert (actual_release.isna() | (actual_release <= origins)).all()
        info[name] = stats
    return info


def prepare():
    count = verify_zip()
    allow = read(PACK/"metadata/feature_allowlist.json")["conditional"]
    prior_fx = read(FX_CONFIG)
    patches = {res:pd.read_parquet(PACK/"data/features"/f"external_{res}_patch.parquet") for res in RES}
    report = {"zip_sha256": EXPECTED, "verified_entries": count, "branches": {}}
    for name, slug, audit in (("E3","external_e3",check_diesel),("E-COST","external_cost",check_cost)):
        branches = []
        try:
            proof = audit(patches)
            for res, patch in patches.items():
                fields = allow[name][res]
                assert len(set(fields)) == len(fields)
                prior = pd.read_parquet(SOURCE/f"external_{res}.parquet").set_index(KEY,verify_integrity=True)
                table = patch.set_index(KEY,verify_integrity=True)
                assert len(table) == RES[res] and table.index.equals(prior.index)
                if name=="E3":
                    assert all(field.startswith("diesel_") for field in fields)
                    fx_info = prior_fx[f"{res}-minimum"]
                    assert sha(SOURCE/f"external_{res}.parquet") == fx_info["parquet_sha256"]
                    fx_cols = [f for f in fx_info["columns"] if f in fx_info["external_features"]]
                    assert set(fx_cols) == prior_fx[f"{res}-maximum"]["external_features"].keys()
                    merged = pd.concat([prior[fx_cols],table[fields]],axis=1,verify_integrity=True)
                    pd.testing.assert_frame_equal(merged[fx_cols], prior[fx_cols], check_exact=True)
                    later = pd.to_datetime(table.diesel_available_date) + pd.Timedelta(days=7)
                    metadata = ["diesel_observation_date","diesel_available_date","diesel_data_age_days"]
                    date_check = {"diesel_latest_fresh_pct":100*float(table.diesel_data_age_days.le(30).mean()),
                                  "current_reference_not_ready_if_7d_extra":int((later > table.index).sum())}
                else:
                    assert fields == COST
                    merged = table[fields]
                    metadata = ["cpi_reference_month","cpi_assumed_available_date","gfe_reference_month","gfe_assumed_available_date"]
                    date_check = {label+"_current_reference_not_ready_if_1m_extra":
                                  int(((table[f"{label}_assumed_available_date"]+pd.offsets.MonthBegin()) > table.index).sum())
                                  for label in ("cpi","gfe")}
                assert not np.isinf(merged.to_numpy(dtype=float)).any()
                directory = ROOT/slug/"inputs"
                directory.mkdir(exist_ok=True,parents=True)
                merged.to_parquet(directory/f"{res}.parquet")
                table[metadata].to_csv(directory/f"{res}_erisim.csv",encoding="utf-8-sig")
                branches.append(dict(resolution=res, rows=len(merged), fields=list(merged.columns),
                                     missing=merged.isna().sum().to_dict(), late_rows=0, **date_check))
            report["branches"][name]=dict(status="conditional_pass",policy=POLICY[name],source=proof, checks=branches)
        except Exception as exc:
            traceback.print_exc()
            report["branches"][name]=dict(status="blocked",error=repr(exc))
    (ROOT/"bagimsiz_denetim.json").write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding="utf-8")
    print(json.dumps(report,ensure_ascii=False),flush=True)


if __name__ == "__main__":
    prepare()

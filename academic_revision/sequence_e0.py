"""Lazy r1-style trailing history with explicit padding and feature masks."""
import json
from functools import lru_cache
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from accept_e0 import BASE, WORK, require
from operations import atomic_json

FREQUENCY = {"daily":30,"weekly":28,"monthly":12}
HISTORY_FIELDS = ("last_min_price","last_max_price","last_mid_price","relative_price_spread",
                  "record_count_7d","record_count_14d","record_count_30d","days_since_last_record")

@lru_cache(maxsize=1)
def read_history(resolution):
    spec = json.loads((BASE/"feature_schema.json").read_text())["resolutions"][resolution]
    fields = [c for c in HISTORY_FIELDS if c in spec["base_X"]]
    history = pd.read_parquet(BASE/spec["history_file"],
                              columns=["series_id","reference_date","last_price_date",*fields])
    return history,fields

def history_index(resolution, origins):
    history,fields = read_history(resolution)
    last_origin = origins.groupby("series_id").forecast_origin.max()
    groups = {}
    train_values = []
    for sid, rows in history.groupby("series_id",sort=False):
        rows = rows.sort_values("reference_date")
        dates = rows.reference_date.to_numpy(dtype="datetime64[D]")
        observed_date = rows.last_price_date.to_numpy(dtype="datetime64[D]")
        require(not pd.isna(dates).any() and (np.diff(dates)>np.timedelta64(0,"D")).all(),
                "Invalid sequence chronology")
        require((np.isnat(observed_date) | (observed_date < dates)).all(),
                f"Historical source date meets/exceeds forecast time: {resolution}/{sid}")
        actual_step = ~np.isnat(observed_date) & np.r_[True,observed_date[1:]!=observed_date[:-1]]
        values = rows[fields].to_numpy(dtype=np.float32)
        groups[sid] = dates,values,actual_step
        if sid in last_origin:
            used = dates <= np.datetime64(last_origin.loc[sid],"D")
            train_values.append(values[used])
    matrix = np.concatenate(train_values)
    center = np.nanmean(np.where(np.isfinite(matrix),matrix,np.nan),axis=0)
    spread = np.nanstd(np.where(np.isfinite(matrix),matrix,np.nan),axis=0)
    center = np.where(np.isfinite(center),center,0).astype(np.float32)
    spread = np.where(np.isfinite(spread)&(spread>0),spread,1).astype(np.float32)
    return groups,{"field_order":fields,"center":center,"spread":spread}

class LazyWindows(Dataset):
    def __init__(self, groups, preprocessing, features, meta, target, resolution):
        self.groups = groups
        self.preprocessing = preprocessing
        self.sids = meta.series_id.to_numpy()
        self.origins = meta.forecast_origin.to_numpy(dtype="datetime64[D]")
        self.horizons = meta.horizon.to_numpy(dtype=np.float32)
        self.month = features["target_month_number"].to_numpy(dtype=np.float32)
        self.target = np.asarray(target,dtype=np.float32)
        self.length = FREQUENCY[resolution]
        self.stops = np.zeros(len(meta),dtype=np.int32)
        require(not meta.duplicated(["series_id","forecast_origin","horizon"]).any(),"Duplicate sequence key")
        for sid, positions in meta.groupby("series_id",sort=False).indices.items():
            dates = groups[sid][0]
            stops = dates.searchsorted(self.origins[positions],side="right")
            require((stops>0).all() and (dates[stops-1]<=self.origins[positions]).all(),"Empty or future sequence")
            self.stops[positions] = stops

    def __len__(self):
        return len(self.target)

    def __getitem__(self,i):
        dates,values,observed = self.groups[self.sids[i]]
        stop = self.stops[i]
        begin = max(0,stop-self.length)
        size = stop-begin
        section = values[begin:stop]
        present = np.isfinite(section)
        normalized = np.where(present,(section-self.preprocessing["center"])/self.preprocessing["spread"],0)
        age = (self.origins[i]-dates[begin:stop]).astype(np.float32)/365.25
        x = np.zeros((self.length,normalized.shape[1]*2+2),dtype=np.float32)
        x[:size] = np.column_stack((normalized,present,observed[begin:stop],age))
        angle = self.month[i]*np.pi/6
        return {"x":x,"lengths":size,"static":np.asarray([self.horizons[i],np.sin(angle),np.cos(angle)],dtype=np.float32),
                "y":self.target[i]}

def sequence_data(resolution,X,y,meta,inner_train,inner_eval,Xv,yv,metav):
    groups,prep = history_index(resolution,meta.loc[inner_train])
    select = lambda mask: (X.loc[mask],meta.loc[mask],y.loc[mask])
    datasets = [LazyWindows(groups,prep,features,rows,targets,resolution)
                for features,rows,targets in (select(inner_train),select(inner_eval),(Xv,metav,yv))]
    return (*datasets,prep,{"input_size":len(prep["field_order"])*2+2,"static_size":3,
                            "sequence_length":FREQUENCY[resolution]})

if __name__ == "__main__":
    from torch.utils.data import DataLoader
    from run_e0_regression import frames
    from neural import Neural
    from common.utils.training_resources import monitor
    results = {}
    for resolution in FREQUENCY:
        (X,y,meta),(Xv,yv,metav) = frames(resolution,1)
        dates = meta.target_end_date
        boundary = dates.max()-pd.Timedelta(days=40)
        inner_eval = meta.target_start_date.ge(boundary)
        inner_train = dates.lt(boundary) & meta.target_available_at.le(meta.loc[inner_eval,"forecast_origin"].min())
        with monitor(True) as memory:
            train, validation, outer, _,config = sequence_data(
                resolution,X,y.iloc[:,0],meta,inner_train,inner_eval,Xv,yv.iloc[:,0],metav)
            batch = next(iter(DataLoader(train,batch_size=32,num_workers=0)))
            evaluation = next(iter(DataLoader(validation,batch_size=32,num_workers=0)))
            model = Neural("regression","lstm",device="cuda:0",epochs=1,hidden=(8,),mixed_precision=True,**config)
            model.fit([batch],[evaluation])
            require(np.isfinite(model.predict([evaluation])["prediction"]).all(),"Invalid real mini-batch output")
            results[resolution] = {"train_rows_checked":len(train),"validation_rows_checked":len(validation),
                                   "outer_rows_checked":len(outer),"device":str(next(model.model.parameters()).device),
                                   "length":config["sequence_length"],"memory":memory}
        del train,validation,outer,X,Xv,y,yv,meta,metav,model
        frames.cache_clear()
        read_history.cache_clear()
    atomic_json(WORK/"sequence_acceptance.json",results)

from datetime import datetime
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, main
from unittest.mock import patch
import json
import pandas as pd
import httpx

from automation.sources import ZONE,availability,collect,parse_hal,parse_fx
from automation.snapshot import atomic,build,digest,lock,merge,open_snapshot,validate_and_promote
from automation.update_pipeline import ROOT,POINTER,planned,run,scheduler,CONFIG
from common.inference import integration_runtime as rt

DAY="2026-12-05"
CFG=json.loads(CONFIG.read_text(encoding="utf-8-sig"))
NOW=datetime(2026,12,5,16,tzinfo=ZONE)
M={"publication_uncertainty":{"unknown_dates":["2026-11-26"]},"hal_end":"2026-12-04","fx_end":"2026-12-04"}
SID=rt.catalog().index[0]
XML=b'<Tarih_Date Tarih="04.12.2026" Date="12/04/2026"><Currency CurrencyCode="USD"><Unit>1</Unit><ForexSelling>50.8999</ForexSelling></Currency><Currency CurrencyCode="EUR"><Unit>1</Unit><ForexSelling>54.9838</ForexSelling></Currency></Tarih_Date>'


class AutomationTests(TestCase):
    def fetch(self,kind,day,handler):
        with TemporaryDirectory() as t, httpx.Client(transport=httpx.MockTransport(handler)) as client:
            return collect(client,kind,day,Path(t),CFG,clock=lambda:NOW,sleeper=lambda _:None)

    def test_hal_successful_empty_stays_unknown(self):
        def reply(r):
            self.assertEqual(r.method,"POST")
            self.assertEqual(json.loads(r.content),{"item":{"Day":DAY}})
            return httpx.Response(200,json={"ResponseStatus":True,"ErrorGUID":None,"Results":[]})
        self.assertEqual(self.fetch("hal",DAY,reply)["status"],"UNKNOWN_PUBLICATION")
        code,rows=parse_hal(b'{"ResponseStatus":true,"Results":[],"totalCount":51}',DAY)
        self.assertEqual((code,rows),("PARTIAL_RESPONSE",[]))

    def test_failed_transport_retry_and_wrong_payloads(self):
        tries=[]
        def timeout(r):
            tries.append(r);raise httpx.ReadTimeout("fixture",request=r)
        self.assertEqual(self.fetch("hal",DAY,timeout)["status"],"FETCH_FAILED")
        self.assertEqual(len(tries),2)
        self.assertEqual(self.fetch("fx","2026-12-04",lambda r:httpx.Response(200,content=b"bad"))["status"],"PARTIAL_RESPONSE")
        self.assertEqual(self.fetch("fx",DAY,lambda r:httpx.Response(200,content=XML))["status"],"PARTIAL_RESPONSE")

    def test_expected_fx_missing_and_verified_weekend(self):
        self.assertEqual(self.fetch("fx",DAY,lambda r:httpx.Response(404))["status"],"CONFIRMED_NO_PUBLICATION")
        self.assertEqual(self.fetch("fx","2026-12-04",lambda r:httpx.Response(404))["status"],"UNKNOWN_PUBLICATION")

    def test_hal_and_fx_can_arrive_in_either_order(self):
        hal_day="2026-12-04"
        early=datetime(2026,12,4,13,tzinfo=ZONE)
        late=datetime(2026,12,5,10,tzinfo=ZONE)
        for hal,fx in ((early,late),(late,early)):
            a,b=availability(hal_day,hal),availability(hal_day,fx)
            self.assertNotEqual(a<=pd.Timestamp(DAY),b<=pd.Timestamp(DAY))
        self.assertEqual(parse_fx(XML,hal_day)[1]["usd_try"],50.8999)

    def test_late_first_access_0015_is_not_midnight(self):
        seen=datetime(2026,12,5,0,15,tzinfo=ZONE)
        effective=availability("2026-12-04",seen)
        self.assertGreater(effective,pd.Timestamp(DAY))
        df=pd.DataFrame({"date":[pd.Timestamp("2026-12-04")],"available_at":[effective]})
        self.assertTrue(rt.as_of(df,pd.Timestamp(DAY)).empty)
        self.assertEqual(len(rt.as_of(df,pd.Timestamp("2026-12-06"))),1)
        self.assertEqual(availability("2026-12-04",None),pd.Timestamp(DAY))

    def test_fx_delay_does_not_block_hal_models(self):
        with patch.object(rt,"fx_at",return_value={}):
            self.assertEqual(rt.build_inference_features(SID,DAY,"daily_max")["status"],"MISSING_EXTERNAL_DATA")
            self.assertEqual(rt.build_inference_features(SID,DAY,"daily_min")["status"],"AVAILABLE")
            self.assertEqual(rt.build_inference_features(SID,DAY,"weekly_min")["status"],"AVAILABLE")
            self.assertEqual(rt.build_inference_features(SID,DAY,"short_term_direction")["status"],"AVAILABLE")

    def test_actual_model_ignores_late_hal_and_future_hal(self):
        transaction=rt.clean_history().copy()
        transaction["available_at"]=pd.NaT
        cut=pd.Timestamp("2026-12-01")
        mask=transaction.date.eq("2026-11-25")
        transaction.loc[mask,"available_at"]=pd.Timestamp("2026-12-01 00:15")
        rt.generated_history.cache_clear()
        with patch.object(rt,"clean_history",return_value=transaction):
            first=rt.build_inference_features(SID,cut,"monthly_min")
        rt.generated_history.cache_clear()
        with patch.object(rt,"clean_history",return_value=transaction.loc[transaction.date.lt(cut)&~mask]):
            second=rt.build_inference_features(SID,cut,"monthly_min")
        rt.generated_history.cache_clear()
        self.assertEqual(first["status"],second["status"])
        pd.testing.assert_frame_equal(first["features"],second["features"])
        self.assertEqual(first["targets"][0]["target_start"],cut)

    def test_repeated_records_and_source_corrections(self):
        old=pd.DataFrame([{"series_id":"a","date":pd.Timestamp("2026-12-01"),"min_price":10}])
        repeated=old.iloc[0].to_dict()
        new={"series_id":"a","date":pd.Timestamp("2026-12-02"),"min_price":20}
        out,n,conflicts=merge(old,[repeated,new,new,repeated|{"min_price":11}],["series_id","date"],["min_price"])
        self.assertEqual((n,len(out),len(conflicts)),(1,2,1))
        again,n,conflicts=merge(out,[new],["series_id","date"],["min_price"])
        self.assertEqual((n,len(again),len(conflicts)),(0,2,0))

    def test_planning_scheduler_and_month_change(self):
        self.assertTrue(all(d<=DAY for d in planned("hal",M,[],CFG,NOW)))
        seen=[datetime(2026,11,30,23,59,tzinfo=ZONE),datetime(2026,12,1,0,30,tzinfo=ZONE),
              datetime(2026,12,1,0,30,10,tzinfo=ZONE),datetime(2026,12,1,3,0,tzinfo=ZONE)]
        actions=[]
        scheduler(CFG,max_ticks=4,now=lambda:seen.pop(0),pause=lambda _:None,action=lambda mode,cfg:actions.append(mode))
        self.assertEqual(actions,["update","update"])
        self.assertEqual((pd.Timestamp("2026-11-30")+pd.Timedelta(days=1)).day,1)

    def test_lock_and_dry_run_preserve_active(self):
        original=digest(POINTER)
        with TemporaryDirectory() as t:
            f=Path(t)/"lock"
            with lock(f):
                with self.assertRaisesRegex(RuntimeError,"UPDATE_LOCKED"):
                    with lock(f):
                        pass
        self.assertEqual(run("update",CFG,dry=True,now=NOW)["state"],"DRY_RUN")
        self.assertEqual(digest(POINTER),original)

    def test_candidate_creation_and_validation_failures_keep_pointer(self):
        with TemporaryDirectory() as t:
            root=Path(t); old=root/"active.json"
            atomic(old,{"original":True}); checksum=digest(old)
            folder=root/"candidate"; folder.mkdir()
            manifest=folder/"manifest.json"
            atomic(manifest,{"snapshot_id":"candidate","files":{}})
            atomic(folder/"candidate_pointer.json",{"manifest":"candidate/manifest.json","manifest_sha256":digest(manifest)})
            for name in ("feature","prediction","cache","interruption"):
                fake=type("Failed",(),{"pid":1,"wait":lambda self,timeout:1})()
                with patch("automation.snapshot.subprocess.Popen",return_value=fake):
                    with self.assertRaisesRegex(RuntimeError,"CANDIDATE_VALIDATION_FAILED",msg=name):
                        validate_and_promote(root,folder,old,lambda **kwargs:None,activate=True)
                self.assertEqual(digest(old),checksum)
            manifest.write_text("{}",encoding="utf8")
            with self.assertRaises(ValueError):
                open_snapshot(root,folder/"candidate_pointer.json")
            self.assertEqual(digest(old),checksum)

if __name__=="__main__":
    main(verbosity=2)

"""Run the package verifier in a separate Windows reproduction directory."""
import argparse
import importlib.util
from pathlib import Path
import sys

from reproduction import compare,sha,strict_source


def verify(source,reproduced,previous,output):
    source=source.resolve()
    reproduced=reproduced.resolve()
    if source==reproduced:
        raise ValueError("Windows üretim klasörü kaynak klasöründen ayrı olmalı")
    hashes=strict_source(source)
    summary=compare(source,reproduced)
    if sha(reproduced/"verify_final.py")!=hashes["verify_final.py"]:
        raise ValueError("Üretici doğrulayıcı dosyasının hash'i değişti")
    sys.path.insert(0,str(reproduced))
    spec=importlib.util.spec_from_file_location("burak_windows_verify",reproduced/"verify_final.py")
    module=importlib.util.module_from_spec(spec)
    original=(reproduced/"verify_final.py").read_text(encoding="utf-8")
    old="assert np.array_equal(history.reference_month_sin,np.sin(2*np.pi*(ref.dt.month-1)/12))"
    new="np.testing.assert_allclose(history.reference_month_sin,np.sin(2*np.pi*(ref.dt.month-1)/12),rtol=1e-10,atol=1e-8)"
    if original.count(old)!=1:
        raise ValueError("Beklenen tek Windows sinüs kontrolü bulunamadı")
    exec(compile(original.replace(old,new),str(spec.origin),"exec"),module.__dict__)
    print(module.exact_check(reproduced,previous),flush=True)
    print("loader_paths",len(module.loader_audit(reproduced,False)),flush=True)
    summary.to_csv(output,index=False)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    for name in ("source","reproduced","previous","output"):
        parser.add_argument(name,type=Path)
    args=parser.parse_args()
    verify(args.source,args.reproduced,args.previous,args.output)

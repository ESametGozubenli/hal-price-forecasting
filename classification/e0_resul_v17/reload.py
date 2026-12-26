"""Separate-process check on persisted finalist pipeline and probabilities."""
from pathlib import Path
import sys

import joblib
import numpy as np
import pandas as pd

from audit import PROJECT

sys.path.insert(0, str(PROJECT))
path = Path(sys.argv[1])
model = joblib.load(path / "model.joblib")
pre = joblib.load(path / "preprocessing.joblib")
x = pd.read_parquet(path / "reload_inputs.parquet")
got = model.predict_proba(pre.transform(x))
expected = np.load(path / "reload_probabilities.npy", allow_pickle=False)
np.testing.assert_allclose(got, expected, atol=1e-6, rtol=1e-5)
assert np.array_equal(got.argmax(axis=1), expected.argmax(axis=1))
print(f"{len(x)} matches, max absolute probability difference: {np.max(np.abs(got - expected)):.8g}")


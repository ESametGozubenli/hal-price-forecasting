"""Check common evaluation rows, labels, and checkpoint integrity across models."""
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

from audit import HERE, read, sha, write


def main():
    run = HERE / "run"
    included = []
    comparisons = defaultdict(list)
    for artifact in sorted(run.rglob("fit_result.json")):
        result = read(artifact)
        res = result["resolution"]
        stage = result["stage"]
        file = artifact.parent / "predictions.parquet"
        assert sha(file) == result["file_hashes"][file.name]
        key = ["series_id", "reference_date", *(["horizon"] if res != "daily" else [])]
        columns = [*key, "target_start_date", "target_end_date", "label", "dummy"]
        pred = pd.read_parquet(file)
        assert not pred.duplicated(key).any()
        assert len(pred) == result["metrics"]["n"] == result["dummy"]["n"]
        assert set(pred.label.unique()) == {0, 1, 2} and set(pred.dummy.unique()) == {result["dummy_class"]}
        probability = pred[["prob_0", "prob_1", "prob_2"]].to_numpy()
        assert np.isfinite(probability).all() and np.all(probability >= 0)
        np.testing.assert_allclose(probability.sum(axis=1), 1, rtol=0, atol=1e-6)
        assert np.array_equal(probability.argmax(axis=1), pred.prediction)
        assert (pred.target_end_date < pd.Timestamp(result["fit_signature"]["fold"]["selection_cutoff"])).all()
        rows = pd.util.hash_pandas_object(pred[columns], index=False).to_numpy()
        from hashlib import sha256
        row_hash = sha256(rows.tobytes()).hexdigest()
        comparisons[res, stage].append(row_hash)
        included.append({"resolution": res, "stage": stage, "algorithm": result["algorithm"],
                         "rows": len(pred), "evaluation_key_target_dummy_hash": row_hash})
    assert all(len(set(hashes)) == 1 for hashes in comparisons.values())
    assert len(included) == 42 and len(comparisons) == 12
    write(HERE / "evaluation_verification.json", {"status": "verified", "evaluation_scopes": len(comparisons),
          "checkpoints": included, "predictions_checked": sum(x["rows"] for x in included)})
    print(f"{len(included)} checkpoints; compatible keys and targets across {len(comparisons)} scopes")


if __name__ == "__main__":
    main()


import json
import subprocess
import sys

import pandas as pd

from src.config import PROJECT_ROOT, TEST_CSV


def run(*args):
    subprocess.run([sys.executable, "-m", *args], cwd=PROJECT_ROOT, check=True)


def test_quick_training_then_prediction_on_the_test_set(tmp_path):
    run("src.train", "--quick", "--n-iter", "1", "--models", "logreg", "--output", str(tmp_path))
    metrics = json.loads((tmp_path / "metrics.json").read_text())

    sample = tmp_path / "sample.csv"
    pd.read_csv(TEST_CSV, nrows=200).to_csv(sample, index=False)
    predictions = tmp_path / "predictions.csv"
    run(
        "src.predict",
        "--model", str(tmp_path / "logreg.joblib"),
        "--input", str(sample),
        "--output", str(predictions),
    )  # fmt: skip
    out = pd.read_csv(predictions)

    assert metrics[0]["auc_roc"] > 0.85
    assert len(out) == 200
    assert out["churn_probability"].between(0, 1).all()
    assert set(out["prediction"]) == {0, 1}

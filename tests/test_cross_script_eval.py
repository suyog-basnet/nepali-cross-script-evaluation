import json
import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.cross_script_eval import (  # noqa: E402
    LABELS,
    evaluate_split,
    evaluate_triplets,
    load_splits_and_triplets,
    save_model_outputs,
    sha256_file,
)


def _split_frame():
    return pd.DataFrame(
        [
            {"id": "a:0", "group_id": "a", "text": "ramro", "sentiment": "positive", "script": "devanagari"},
            {"id": "b:0", "group_id": "b", "text": "naramro", "sentiment": "negative", "script": "romanized"},
        ]
    )


def _triplet_frame():
    rows = []
    for script in ["devanagari", "romanized", "code_mixed"]:
        rows.append({"group_id": "g1", "text": f"ramro {script}", "script": script, "sentiment": "positive"})
    return pd.DataFrame(rows)


def _write_mini_repo(root: Path):
    (root / "data/splits").mkdir(parents=True)
    (root / "data/controlled").mkdir(parents=True)
    for name in ["train", "validation", "test"]:
        _split_frame().to_csv(root / "data/splits" / f"{name}.csv", index=False)
    trip = _triplet_frame()
    trip_path = root / "data/controlled/cross_script_triplets_final.csv"
    trip.to_csv(trip_path, index=False)
    frozen = {"file": str(trip_path.relative_to(root)), "sha256": sha256_file(trip_path), "groups": 1}
    (root / "data/controlled/FROZEN.json").write_text(json.dumps(frozen), encoding="utf-8")
    return root


def test_sha256_file_normalises_line_endings(tmp_path):
    lf = tmp_path / "lf.csv"
    crlf = tmp_path / "crlf.csv"
    lf.write_bytes(b"a,b\n1,2\n")
    crlf.write_bytes(b"a,b\r\n1,2\r\n")
    assert sha256_file(lf) == sha256_file(crlf)
    crlf.write_bytes(b"a,b\r\n1,3\r\n")
    assert sha256_file(lf) != sha256_file(crlf)


def test_load_splits_and_triplets_verified(tmp_path):
    root = _write_mini_repo(tmp_path)
    train, val, test, trip = load_splits_and_triplets(root)
    assert len(train) == len(val) == len(test) == 2
    assert len(trip) == 3
    assert set(trip["script"]) == {"devanagari", "romanized", "code_mixed"}


def test_load_splits_rejects_tampered_triplets(tmp_path):
    root = _write_mini_repo(tmp_path)
    path = root / "data/controlled/cross_script_triplets_final.csv"
    path.write_text(path.read_text(encoding="utf-8") + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        load_splits_and_triplets(root)
    # Explicitly disabling the check still loads the file.
    _, _, _, trip = load_splits_and_triplets(root, verify_frozen=False)
    assert len(trip) == 3


def test_evaluate_split_overall_per_class_and_per_script():
    df = pd.DataFrame(
        [
            {"text": "a", "sentiment": "positive", "script": "devanagari"},
            {"text": "b", "sentiment": "neutral", "script": "devanagari"},
            {"text": "c", "sentiment": "negative", "script": "romanized"},
            {"text": "d", "sentiment": "neutral", "script": "romanized"},
        ]
    )
    preds = ["positive", "neutral", "positive", "neutral"]  # one error
    m = evaluate_split(df, preds)
    assert m["n"] == 4
    assert m["accuracy"] == pytest.approx(0.75)
    assert set(m["per_class"]) == set(LABELS)
    assert sum(v["support"] for v in m["per_class"].values()) == 4
    assert m["per_script"]["devanagari"]["n"] == 2
    assert m["per_script"]["devanagari"]["accuracy"] == pytest.approx(1.0)
    assert m["per_script"]["romanized"]["accuracy"] == pytest.approx(0.5)


def test_evaluate_triplets_consistency_metrics():
    rows = []
    for g, true, preds in [
        ("a", "positive", ["positive", "positive", "positive"]),   # agree + correct
        ("b", "negative", ["negative", "negative", "positive"]),   # flip
        ("c", "positive", ["negative", "negative", "negative"]),   # agree, wrong
    ]:
        for script, pred in zip(["devanagari", "romanized", "code_mixed"], preds):
            rows.append(
                {"group_id": g, "text": f"{g}-{script}", "script": script,
                 "sentiment": true, "_pred": pred}
            )
    df = pd.DataFrame(rows)
    m = evaluate_triplets(df, df["_pred"].tolist())
    assert m["num_groups"] == 3
    assert m["num_utterances"] == 9
    assert m["overall_accuracy"] == pytest.approx(5 / 9)
    assert m["three_way_agreement_rate"] == pytest.approx(2 / 3)
    assert m["three_way_flip_rate"] == pytest.approx(1 / 3)
    assert m["all_three_correct_consistency"] == pytest.approx(1 / 3)
    assert m["pairwise_flip_rates"]["devanagari_vs_romanized_flip_rate"] == pytest.approx(0.0)
    assert m["pairwise_flip_rates"]["devanagari_vs_code_mixed_flip_rate"] == pytest.approx(1 / 3)
    assert m["pairwise_flip_rates"]["romanized_vs_code_mixed_flip_rate"] == pytest.approx(1 / 3)
    assert m["per_script"]["devanagari"]["accuracy"] == pytest.approx(2 / 3)
    assert m["per_script"]["code_mixed"]["accuracy"] == pytest.approx(1 / 3)


def test_save_model_outputs_writes_all_artifacts(tmp_path):
    def split_df():
        return pd.DataFrame(
            [
                {"id": "1", "group_id": "g1", "script": "devanagari",
                 "text": "ramro", "sentiment": "positive"},
                {"id": "2", "group_id": "g2", "script": "romanized",
                 "text": "thik", "sentiment": "neutral"},
                {"id": "3", "group_id": "g3", "script": "code_mixed",
                 "text": "naramro", "sentiment": "negative"},
            ]
        )

    val_df, test_df = split_df(), split_df()
    trip_df = _triplet_frame()
    out_dir = tmp_path / "model_out"
    metrics = save_model_outputs(
        out_dir,
        "DummyModel",
        {"seed": 42},
        val_df,
        test_df["sentiment"].tolist(),
        test_df,
        test_df["sentiment"].tolist(),
        trip_df,
        ["positive", "positive", "positive"],
    )

    for fname in [
        "config.json", "metrics.json", "confusion_matrix_test.csv",
        "classification_report_test.txt", "predictions_val.csv",
        "predictions_test.csv", "predictions_triplets.csv",
    ]:
        assert (out_dir / fname).exists(), fname

    assert json.loads((out_dir / "config.json").read_text()) == {"seed": 42}
    assert metrics["model"] == "DummyModel"
    assert metrics["test"]["accuracy"] == pytest.approx(1.0)
    assert metrics["triplets"]["three_way_agreement_rate"] == pytest.approx(1.0)

    preds = pd.read_csv(out_dir / "predictions_test.csv")
    assert list(preds.columns)[:5] == [
        "model", "id", "group_id", "script", "text",
    ]
    assert (preds["true_sentiment"] == preds["predicted_sentiment"]).all()
    cm = pd.read_csv(out_dir / "confusion_matrix_test.csv", index_col=0)
    assert cm.loc["positive", "positive"] == 1

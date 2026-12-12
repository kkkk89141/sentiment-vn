"""Automated unit, contract, robustness, and fallback tests for sentiment-vn.

Verifies the engineering gates from ``doc/sentiment_analysis_plan.md``:
- Valid config & demo/hard-case datasets (runs even without ML dependencies)
- 100% of inference outputs belong to ``{0, 1, 2}`` with the agreed schema
- 0 unhandled exceptions across 25+ hard/edge-case inputs
- Graceful fallback to CPU baseline when PhoBERT checkpoint is missing
- Picklability of TF-IDF preprocessing pipelines for ``joblib``
- Evaluation protocol helpers (macro-F1, bootstrap 95% CI, paired bootstrap, warnings)
"""

from __future__ import annotations

import csv
import json
import pickle
import sys
from pathlib import Path
from typing import Any

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


# ==================== 1. PURE-PYTHON DATA & CONFIG CHECKS ====================


def test_teencode_dictionary_has_no_duplicate_keys_or_empty_values() -> None:
    path = Path("configs/teencode.json")
    assert path.is_file(), "Thiếu file configs/teencode.json"

    def _check_dups(pairs: list[tuple[str, str]]) -> dict[str, str]:
        seen: set[str] = set()
        for key, _ in pairs:
            assert key not in seen, f"Trùng key trong teencode.json: {key}"
            seen.add(key)
        return dict(pairs)

    mapping = json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=_check_dups)
    assert len(mapping) >= 40
    assert mapping["ko"] == "không"
    assert mapping["đc"] == "được"
    assert all(k.strip() and v.strip() for k, v in mapping.items())


def test_demo_sample_csv_schema_and_non_empty() -> None:
    path = Path("data/demo_sample.csv")
    assert path.is_file(), "Thiếu file data/demo_sample.csv"
    with path.open(encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) >= 20
    assert "text_raw" in rows[0]
    assert all(row["text_raw"].strip() for row in rows)


def test_hard_cases_csv_clean_header() -> None:
    path = Path("data/hard_cases.csv")
    assert path.is_file(), "Thiếu file data/hard_cases.csv"
    with path.open(encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) >= 20
    assert {"case_id", "text", "expected_label"} <= set(rows[0].keys())


# ==================== 2. ML PIPELINE, CONTRACT & ROBUSTNESS CHECKS ====================


@pytest.fixture(scope="module")
def sample_baseline_bundle(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, dict[str, Any]]:
    """Train a tiny synthetic 3-class baseline artifact in a temp dir for fast offline tests."""
    pytest.importorskip("sklearn")
    joblib = pytest.importorskip("joblib")
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import Pipeline

    from src.inference import load_model
    from src.preprocessing import build_tfidf_vectorizer

    train_texts = [
        "quá tệ thất vọng dở lắm không mua nữa 😡",
        "sản phẩm kém chất lượng giao hàng chậm quá",
        "dịch vụ quá tệ bực mình thật sự",
        "giá bao nhiêu vậy shop cho mình hỏi",
        "cho mình xin địa chỉ cửa hàng với ạ",
        "bình thường không có gì đặc biệt",
        "tuyệt vời rất thích giao hàng siêu nhanh 😍",
        "sản phẩm đẹp quá rất đáng tiền cảm ơn shop",
        "chất lượng tốt nhân viên nhiệt tình ủng hộ",
    ]
    train_labels = [0, 0, 0, 1, 1, 1, 2, 2, 2]

    pipeline = Pipeline(
        [
            ("tfidf", build_tfidf_vectorizer(mode="word_char", use_teencode=True, collapse_elongated=True)),
            ("classifier", LogisticRegression(max_iter=500, random_state=42)),
        ]
    )
    pipeline.fit(train_texts, train_labels)

    artifact_dir = tmp_path_factory.mktemp("artifacts")
    model_path = artifact_dir / "baseline.joblib"
    joblib.dump({"pipeline": pipeline, "model_name": "test_lr_word_char", "calibrated": True}, model_path)
    return model_path, load_model(model_path)


def test_normalize_text_preserves_negation_and_expands_teencode() -> None:
    pytest.importorskip("sklearn")
    from src.preprocessing import normalize_text

    assert normalize_text("Video   này KHÔNG   tệ đâu") == "video này không tệ đâu"
    expanded = normalize_text(
        "Ko đc như quảng cáo, cx bt thôi luônnnn 😍",
        use_teencode=True,
        collapse_elongated=True,
    )
    assert "không" in expanded
    assert "được" in expanded
    assert "cũng" in expanded
    assert "bình thường" in expanded
    assert "luôn" in expanded
    assert "😍" in expanded


def test_text_preprocessor_is_picklable() -> None:
    pytest.importorskip("sklearn")
    from src.preprocessing import TextPreprocessor

    prep = TextPreprocessor(use_teencode=True, collapse_elongated=True)
    restored = pickle.loads(pickle.dumps(prep))
    assert restored("Ko đc đâu 😍") == prep("Ko đc đâu 😍")


@pytest.mark.parametrize("mode", ["word12", "word12_emoji", "char35", "word_char"])
def test_build_tfidf_vectorizer_modes(mode: str) -> None:
    pytest.importorskip("sklearn")
    from src.preprocessing import build_tfidf_vectorizer

    vec = build_tfidf_vectorizer(mode=mode, use_teencode=True, collapse_elongated=True)
    mat = vec.fit_transform(["Ko đc như ý 😡", "Đẹp quá 😍", "Giá bao nhiêu vậy?"])
    assert mat.shape[0] == 3
    assert mat.shape[1] > 0


def test_inference_contract_single_and_batch(sample_baseline_bundle: tuple[Path, dict[str, Any]]) -> None:
    from src.inference import predict, predict_batch, predict_detailed

    _, bundle = sample_baseline_bundle
    res = predict("Sản phẩm rất tốt!", bundle)
    assert set(res.keys()) == {"label", "confidence", "model_name"}
    assert res["label"] in {0, 1, 2}
    assert isinstance(res["confidence"], float)
    assert 0.0 <= res["confidence"] <= 1.0
    assert res["model_name"] == "test_lr_word_char"

    detailed = predict_detailed("Sản phẩm rất tốt!", bundle)
    assert set(detailed.keys()) == {"label", "confidence", "probs", "model_name"}
    assert detailed["probs"] is not None
    assert len(detailed["probs"]) == 3
    assert sum(detailed["probs"]) == pytest.approx(1.0, abs=1e-5)
    assert detailed["confidence"] == pytest.approx(max(detailed["probs"]), abs=1e-6)

    batch_res = predict_batch(["Quá tệ", "Giá bao nhiêu?", "Rất tuyệt vời 😍"], bundle)
    assert len(batch_res) == 3
    for item in batch_res:
        assert item["label"] in {0, 1, 2}
        assert set(item.keys()) == {"label", "confidence", "model_name"}


def test_inference_rejects_empty_input(sample_baseline_bundle: tuple[Path, dict[str, Any]]) -> None:
    from src.inference import predict

    _, bundle = sample_baseline_bundle
    for bad in ["", "   ", "\n\t"]:
        with pytest.raises(ValueError):
            predict(bad, bundle)


def test_robustness_on_25_plus_edge_cases(sample_baseline_bundle: tuple[Path, dict[str, Any]]) -> None:
    """Engineering gate: 0 unhandled errors and 100% valid 3-class labels across 25+ inputs."""
    from src.inference import predict

    _, bundle = sample_baseline_bundle
    edge_inputs: list[str] = [
        "😡😡😡",
        "❤️❤️❤️",
        "😂🙃😭",
        "@user <url> <phone>",
        "!!!???...---///",
        "a",
        "k",
        "<b>HTML injection</b> <script>alert(1)</script>",
        "Rất tốt " * 300,
        "Tuyet voi khong dau nhung rat thich",
        "1234567890",
    ]

    hard_cases_path = Path("data/hard_cases.csv")
    if hard_cases_path.is_file():
        with hard_cases_path.open(encoding="utf-8-sig") as f:
            for row in csv.DictReader(f):
                if row.get("text", "").strip():
                    edge_inputs.append(row["text"])

    assert len(edge_inputs) >= 25
    for text in edge_inputs:
        out = predict(text, bundle)
        assert out["label"] in {0, 1, 2}


def test_phobert_missing_checkpoint_falls_back_to_baseline(
    sample_baseline_bundle: tuple[Path, dict[str, Any]], tmp_path: Path
) -> None:
    from src.inference import load_predictor, predict

    model_path, _ = sample_baseline_bundle
    missing_dir = tmp_path / "does_not_exist_phobert"

    bundle = load_predictor(
        "phobert",
        baseline_path=model_path,
        phobert_dir=missing_dir,
        allow_fallback=True,
    )
    assert bundle["backend"] == "baseline"
    assert bundle["fallback_reason"] is not None
    out = predict("Hàng đẹp lắm", bundle)
    assert out["label"] in {0, 1, 2}


def test_evaluate_protocol_metrics_and_bootstrap() -> None:
    np = pytest.importorskip("numpy")
    pytest.importorskip("sklearn")
    pytest.importorskip("pandas")
    pytest.importorskip("matplotlib")
    pytest.importorskip("seaborn")

    from src.evaluate import (
        bootstrap_macro_f1_ci,
        compute_metrics,
        macro_f1_present_classes,
        paired_bootstrap_diff,
    )

    y_true = np.array([0, 0, 1, 1, 2, 2] * 5)
    y_pred_a = np.array([0, 1, 1, 0, 2, 2] * 5)
    y_pred_b = y_true.copy()

    assert macro_f1_present_classes(y_true, y_pred_b) == pytest.approx(1.0)
    ci = bootstrap_macro_f1_ci(y_true, y_pred_a, n_boot=200, seed=42)
    assert 0.0 <= ci["ci_low"] <= ci["point"] <= ci["ci_high"] <= 1.0

    diff = paired_bootstrap_diff(y_true, y_pred_a, y_pred_b, n_boot=200, seed=42)
    assert diff["diff_b_minus_a"] > 0.0
    assert diff["significant_95"] is True

    small_metrics = compute_metrics(y_true[:12], y_pred_a[:12], compute_ci=False)
    assert len(small_metrics["warnings"]) > 0


# ==================== 3. REAL PHOBERT & STREAMLIT APP SMOKE TESTS ====================

_PHOBERT_CKPT = Path("artifacts/phobert_v2_sqrt_balanced_seed123")


@pytest.mark.skipif(
    not _PHOBERT_CKPT.is_dir(),
    reason="Không có checkpoint PhoBERT local tại artifacts/phobert_v2_sqrt_balanced_seed123",
)
def test_real_phobert_inference_and_detailed_probs() -> None:
    pytest.importorskip("torch")
    pytest.importorskip("transformers")
    pytest.importorskip("pyvi")

    from src.inference import load_predictor, predict, predict_detailed

    bundle = load_predictor("phobert", phobert_dir=_PHOBERT_CKPT, device="cpu", allow_fallback=False)
    assert bundle["backend"] == "phobert"

    res = predict("Sản phẩm rất tuyệt vời, giao hàng nhanh!", bundle)
    assert set(res.keys()) == {"label", "confidence", "model_name"}
    assert res["label"] in {0, 1, 2}
    assert 0.0 <= res["confidence"] <= 1.0

    detailed = predict_detailed("Sản phẩm rất tuyệt vời, giao hàng nhanh!", bundle)
    assert detailed["probs"] is not None
    assert len(detailed["probs"]) == 3
    assert sum(detailed["probs"]) == pytest.approx(1.0, abs=1e-5)


def test_streamlit_app_smoke() -> None:
    pytest.importorskip("streamlit")
    pytest.importorskip("altair")
    pytest.importorskip("sklearn")
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(str(REPO_ROOT / "app.py"), default_timeout=60)
    at.run()
    assert not at.exception
    assert len(at.tabs) == 3


"""ds_toolkit の基本動作テスト（同梱サンプルデータを使用）."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from ds_toolkit import data_io, eda, modeling, report
from ds_toolkit import preprocessing as pp
from scripts.make_sample_data import make_dataset

ROOT = Path(__file__).resolve().parents[1]
SAMPLE = ROOT / "data" / "sample_dataset.csv"
FEATURES = [
    "line", "material", "shift", "temperature_c", "pressure_mpa",
    "line_speed_m_min", "humidity_pct", "additive_ratio_pct", "operator_years",
]


@pytest.fixture(scope="module")
def df() -> pd.DataFrame:
    return data_io.read_csv(SAMPLE)


def test_sample_csv_is_reproducible(df):
    regenerated = make_dataset()
    pd.testing.assert_frame_equal(
        regenerated.reset_index(drop=True), df, check_dtype=False, check_exact=False, atol=1e-6
    )


def test_read_csv_handles_cp932():
    raw = "名前,値\nテスト,1\n".encode("cp932")
    out = data_io.read_csv(raw)
    assert out.columns.tolist() == ["名前", "値"]


def test_overview_detects_quality_issues(df):
    ov = eda.overview(df)
    assert ov["duplicate_rows"] == 8
    assert ov["missing_cells"] > 0


def test_outlier_detection_finds_sensor_errors(df):
    iqr = eda.detect_outliers(df, "iqr", 1.5)
    assert 999.0 in iqr.loc[iqr["column"] == "humidity_pct", "value"].tolist()
    z = eda.detect_outliers(df, "zscore", 3.0)
    assert {"temperature_c", "humidity_pct"} <= set(z["column"])
    # 2値フラグは対象外
    assert "defect_flag" not in set(iqr["column"])


def test_category_variants_and_normalization(df):
    variants = eda.category_variants(df)
    assert set(variants["column"]) == {"line", "material"}
    normalized, _ = pp.normalize_categories(df, ["line", "material"])
    assert set(normalized["line"].dropna()) == {"Line-A", "Line-B", "Line-C"}
    assert set(normalized["material"].dropna()) == {"Steel", "Aluminum", "Resin"}


@pytest.mark.parametrize("scaling", ["standard", "minmax"])
@pytest.mark.parametrize("encoding", ["onehot", "ordinal"])
def test_preprocess_pipeline(df, scaling, encoding):
    cfg = pp.PreprocessConfig(
        scaling=scaling, encoding=encoding, outlier_treatment="clip_iqr",
        exclude_columns=["lot_id", "production_date", "tensile_strength_mpa", "defect_flag"],
    )
    out, log = pp.preprocess(df, cfg)
    assert len(out) == len(df) - 8
    assert out["temperature_c"].isna().sum() == 0
    assert out["tensile_strength_mpa"].isna().sum() > 0  # 目的変数は補完しない
    if scaling == "minmax":
        assert out["temperature_c"].between(0, 1).all()
    else:
        assert abs(out["temperature_c"].mean()) < 1e-9
    if encoding == "onehot":
        assert "line" not in out.columns and any(c.startswith("line_") for c in out.columns)
    assert len(log) >= 5


def test_drop_strategy_removes_rows(df):
    out, _ = pp.preprocess(df, pp.PreprocessConfig(numeric_impute="drop", categorical_impute="drop"))
    assert out.drop(columns=["tensile_strength_mpa"]).isna().sum().sum() == 0


def test_regression_beats_baseline(df):
    res = modeling.run_experiment(df, "tensile_strength_mpa", FEATURES, cv_folds=3, importance_repeats=2)
    assert res.task == "regression"
    m = res.metrics.set_index("key")
    assert m.loc["rf", "R2"] > 0.7
    assert m.loc["rf", "RMSE"] < m.loc["baseline", "RMSE"]
    assert res.importance.iloc[0]["feature"] in {"material", "temperature_c"}


def test_classification_beats_baseline(df):
    res = modeling.run_experiment(df, "defect_flag", FEATURES, cv_folds=3, importance_repeats=2)
    assert res.task == "classification"
    m = res.metrics.set_index("key")
    assert m.loc["linear", "F1 (macro)"] > m.loc["baseline", "F1 (macro)"]
    assert "ROC-AUC" in m.columns


def test_model_handles_unseen_variants(df):
    res = modeling.run_experiment(df, "tensile_strength_mpa", FEATURES, model_keys=["linear"], cv_folds=3)
    new = df[FEATURES].head(2).copy()
    new["line"] = ["ｌｉｎｅ－ａ", "LINE_B"]  # 学習時にない表記でも正規化される
    pred = res.pipelines["linear"].predict(new)
    assert np.isfinite(pred).all()


def test_target_in_features_is_rejected(df):
    with pytest.raises(ValueError):
        modeling.run_experiment(df, "defect_flag", ["defect_flag", "temperature_c"])


def test_report_contains_sections(df):
    res = modeling.run_experiment(df, "tensile_strength_mpa", FEATURES, model_keys=["linear"], cv_folds=3)
    md = report.build_report(
        "sample", eda.overview(df), eda.column_summary(df),
        eda.outlier_summary(eda.detect_outliers(df), df), eda.category_variants(df), ["log"], res,
    )
    for heading in ["## 1. 列サマリー", "## 2. 外れ値候補", "## 5. モデリング結果"]:
        assert heading in md

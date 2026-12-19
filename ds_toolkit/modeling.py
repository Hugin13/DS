"""基礎モデリング＆評価（回帰 / 分類の最小構成）.

- 前処理は scikit-learn Pipeline に含め、学習データのみで fit する（データリーク防止）
- ベースライン（Dummy）→ 線形モデル → RandomForest の順に比較
- 特徴量重要度はモデル非依存の Permutation Importance（テストデータ上）で算出
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    mean_absolute_error,
    r2_score,
    roc_auc_score,
    root_mean_squared_error,
)
from sklearn.model_selection import KFold, StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, MinMaxScaler, OneHotEncoder, OrdinalEncoder, StandardScaler

from ds_toolkit.eda import normalize_key

MODEL_LABELS = {
    "regression": {"baseline": "Baseline (平均値)", "linear": "Ridge 回帰", "rf": "RandomForest"},
    "classification": {"baseline": "Baseline (最頻クラス)", "linear": "ロジスティック回帰", "rf": "RandomForest"},
}
PRIMARY_METRIC = {"regression": "RMSE", "classification": "F1 (macro)"}


def infer_task(y: pd.Series, max_classes: int = 10) -> str:
    """目的変数から回帰/分類を推定する（数値かつユニーク数が多ければ回帰）."""
    y = y.dropna()
    if pd.api.types.is_numeric_dtype(y) and y.nunique() > max_classes:
        return "regression"
    return "classification"


def _normalize_categories(X):
    """表記ゆれ吸収（Pipeline 内で使うので module レベル関数にして pickle 可能にする）."""
    df = pd.DataFrame(X).copy()
    for c in df.columns:
        df[c] = df[c].map(lambda v: normalize_key(v) if isinstance(v, str) else v)
    return df.astype(object).where(df.notna(), np.nan)


def build_preprocessor(
    numeric_features: list[str],
    categorical_features: list[str],
    numeric_impute: str = "median",
    scaling: str = "standard",
    encoding: str = "onehot",
) -> ColumnTransformer:
    """モデル用の前処理。補完の 'none' / 'drop' はモデルが欠損を扱えないため中央値で代替する."""
    impute = numeric_impute if numeric_impute in ("mean", "median") else "median"
    num_steps: list = [("impute", SimpleImputer(strategy=impute))]
    if scaling == "standard":
        num_steps.append(("scale", StandardScaler()))
    elif scaling == "minmax":
        num_steps.append(("scale", MinMaxScaler()))

    if encoding == "ordinal":
        encoder = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
    else:
        encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    cat_steps = [
        ("normalize", FunctionTransformer(_normalize_categories, feature_names_out="one-to-one")),
        ("impute", SimpleImputer(strategy="most_frequent")),
        ("encode", encoder),
    ]
    transformers = []
    if numeric_features:
        transformers.append(("num", Pipeline(num_steps), numeric_features))
    if categorical_features:
        transformers.append(("cat", Pipeline(cat_steps), categorical_features))
    return ColumnTransformer(transformers, remainder="drop")


def make_models(task: str, random_state: int = 42) -> dict:
    if task == "regression":
        return {
            "baseline": DummyRegressor(strategy="mean"),
            "linear": Ridge(alpha=1.0),
            "rf": RandomForestRegressor(n_estimators=300, min_samples_leaf=2, random_state=random_state, n_jobs=-1),
        }
    return {
        "baseline": DummyClassifier(strategy="most_frequent"),
        "linear": LogisticRegression(max_iter=2000),
        "rf": RandomForestClassifier(
            n_estimators=300, min_samples_leaf=2, class_weight="balanced", random_state=random_state, n_jobs=-1
        ),
    }


def evaluate(task: str, y_true, y_pred, y_proba=None) -> dict[str, float]:
    if task == "regression":
        return {
            "RMSE": float(root_mean_squared_error(y_true, y_pred)),
            "MAE": float(mean_absolute_error(y_true, y_pred)),
            "R2": float(r2_score(y_true, y_pred)),
        }
    metrics = {
        "Accuracy": float(accuracy_score(y_true, y_pred)),
        "F1 (macro)": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
    }
    if y_proba is not None and y_proba.shape[1] == 2:
        metrics["ROC-AUC"] = float(roc_auc_score(y_true, y_proba[:, 1]))
    return metrics


@dataclass
class ExperimentResult:
    task: str
    target: str
    features: list[str]
    metrics: pd.DataFrame
    best_model_key: str
    pipelines: dict[str, Pipeline]
    X_test: pd.DataFrame
    y_test: pd.Series
    predictions: dict[str, np.ndarray]
    importance: pd.DataFrame
    n_train: int
    n_test: int
    settings: dict = field(default_factory=dict)

    @property
    def best_label(self) -> str:
        return MODEL_LABELS[self.task][self.best_model_key]

    def prediction_frame(self) -> pd.DataFrame:
        out = self.X_test.copy()
        out[f"{self.target} (actual)"] = self.y_test.to_numpy()
        for key, pred in self.predictions.items():
            out[f"pred_{key}"] = pred
        return out


def run_experiment(
    df: pd.DataFrame,
    target: str,
    features: list[str],
    task: str = "auto",
    model_keys: list[str] | None = None,
    test_size: float = 0.2,
    random_state: int = 42,
    numeric_impute: str = "median",
    scaling: str = "standard",
    encoding: str = "onehot",
    cv_folds: int = 5,
    importance_repeats: int = 5,
) -> ExperimentResult:
    if not features:
        raise ValueError("特徴量を1つ以上選択してください")
    if target in features:
        raise ValueError("目的変数が特徴量に含まれています")

    data = df.dropna(subset=[target]).drop_duplicates()
    X, y = data[features], data[target]
    if task == "auto":
        task = infer_task(y)
    if task == "classification" and y.nunique() < 2:
        raise ValueError("分類には2クラス以上が必要です")

    num_feats = [c for c in features if pd.api.types.is_numeric_dtype(X[c])]
    cat_feats = [c for c in features if c not in num_feats]

    stratify = None
    if task == "classification" and y.value_counts().min() >= 2:
        stratify = y
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=stratify
    )

    all_models = make_models(task, random_state)
    keys = model_keys or list(all_models)
    if task == "regression":
        cv = KFold(cv_folds, shuffle=True, random_state=random_state)
        cv_scoring = "neg_root_mean_squared_error"
    else:
        cv = StratifiedKFold(cv_folds, shuffle=True, random_state=random_state)
        cv_scoring = "f1_macro"

    rows, pipelines, predictions = [], {}, {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for key in keys:
            pipe = Pipeline(
                [
                    ("preprocess", build_preprocessor(num_feats, cat_feats, numeric_impute, scaling, encoding)),
                    ("model", all_models[key]),
                ]
            )
            cv_scores = cross_val_score(pipe, X_train, y_train, cv=cv, scoring=cv_scoring)
            if task == "regression":
                cv_scores = -cv_scores
            pipe.fit(X_train, y_train)
            pred = pipe.predict(X_test)
            proba = pipe.predict_proba(X_test) if task == "classification" else None
            row = {"model": MODEL_LABELS[task][key], "key": key}
            row.update(evaluate(task, y_test, pred, proba))
            row[f"CV {PRIMARY_METRIC[task]} (mean)"] = float(cv_scores.mean())
            row[f"CV {PRIMARY_METRIC[task]} (std)"] = float(cv_scores.std())
            rows.append(row)
            pipelines[key] = pipe
            predictions[key] = pred

    metrics = pd.DataFrame(rows)
    candidates = metrics[metrics["key"] != "baseline"] if (metrics["key"] != "baseline").any() else metrics
    primary = PRIMARY_METRIC[task]
    best_idx = candidates[primary].idxmin() if task == "regression" else candidates[primary].idxmax()
    best_key = str(metrics.loc[best_idx, "key"])

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        perm = permutation_importance(
            pipelines[best_key],
            X_test,
            y_test,
            scoring=cv_scoring,
            n_repeats=importance_repeats,
            random_state=random_state,
            n_jobs=1,
        )
    importance = (
        pd.DataFrame({"feature": features, "importance": perm.importances_mean, "std": perm.importances_std})
        .sort_values("importance", ascending=False)
        .reset_index(drop=True)
    )

    return ExperimentResult(
        task=task,
        target=target,
        features=features,
        metrics=metrics.round(4),
        best_model_key=best_key,
        pipelines=pipelines,
        X_test=X_test,
        y_test=y_test,
        predictions=predictions,
        importance=importance,
        n_train=len(X_train),
        n_test=len(X_test),
        # 実際に Pipeline で使われた手法を記録する（UI 上の "none" 等は代替手法に置き換わるため）
        settings={
            "test_size": test_size,
            "random_state": random_state,
            "numeric_impute": numeric_impute if numeric_impute in ("mean", "median") else "median",
            "scaling": scaling,
            "encoding": "ordinal" if encoding == "ordinal" else "onehot",
            "cv_folds": cv_folds,
        },
    )

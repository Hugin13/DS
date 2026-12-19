"""前処理・クレンジング（プレビュー用）.

ここでの処理はデータ全体に対して行う「確認・出力用」の前処理。
モデリング時はリーク防止のため、同等の処理を `modeling.build_preprocessor` で
学習データのみに fit させる（scikit-learn Pipeline）。
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler, StandardScaler

from ds_toolkit.eda import categorical_columns, iqr_bounds, normalize_key, numeric_columns

NUMERIC_IMPUTE = {"none": "何もしない", "mean": "平均値で補完", "median": "中央値で補完", "drop": "欠損行を削除"}
CATEGORICAL_IMPUTE = {
    "none": "何もしない",
    "most_frequent": "最頻値で補完",
    "constant": "'missing' で補完",
    "drop": "欠損行を削除",
}
OUTLIER_TREATMENT = {"none": "何もしない", "clip_iqr": "IQR境界でクリップ", "remove_iqr": "IQR外の行を削除"}
SCALING = {"none": "なし", "standard": "標準化 (StandardScaler)", "minmax": "Min-Max (0〜1)"}
ENCODING = {"none": "なし", "onehot": "One-Hot", "ordinal": "Ordinal（整数ラベル）"}


@dataclass
class PreprocessConfig:
    drop_duplicates: bool = True
    normalize_categories: bool = True
    outlier_treatment: str = "none"
    outlier_iqr_k: float = 1.5
    numeric_impute: str = "median"
    categorical_impute: str = "most_frequent"
    scaling: str = "none"
    encoding: str = "none"
    # ID・日付・目的変数など、補完/スケーリング/エンコードの対象外にする列
    exclude_columns: list[str] = field(default_factory=list)


def normalize_categories(df: pd.DataFrame, columns: list[str]) -> tuple[pd.DataFrame, dict[str, dict[str, str]]]:
    """表記ゆれを統一する。同一キーのグループ内で最頻の表記に寄せる."""
    out = df.copy()
    mappings: dict[str, dict[str, str]] = {}
    for col in columns:
        s = out[col]
        vc = s.dropna().astype(str).value_counts()
        if vc.empty or vc.size > 200:
            continue
        canonical: dict[object, str] = {}
        for raw in vc.index:  # 出現数の多い順
            canonical.setdefault(normalize_key(raw), raw.strip())
        mapping = {raw: canonical[normalize_key(raw)] for raw in vc.index if raw != canonical[normalize_key(raw)]}
        if mapping:
            out[col] = s.map(lambda v: mapping.get(v, v) if isinstance(v, str) else v)
            mappings[col] = mapping
    return out, mappings


def preprocess(df: pd.DataFrame, cfg: PreprocessConfig) -> tuple[pd.DataFrame, list[str]]:
    """設定に従って前処理し、(処理後データ, 実行ログ) を返す."""
    out = df.copy()
    log: list[str] = []
    excluded = set(cfg.exclude_columns)
    num_cols = [c for c in numeric_columns(out) if c not in excluded]
    cat_cols = [c for c in categorical_columns(out) if c not in excluded]

    if cfg.drop_duplicates:
        n = len(out)
        out = out.drop_duplicates().reset_index(drop=True)
        log.append(f"重複行を削除: {n - len(out)} 行")

    if cfg.normalize_categories and cat_cols:
        out, mappings = normalize_categories(out, cat_cols)
        n_map = sum(len(m) for m in mappings.values())
        log.append(f"表記ゆれを統一: {len(mappings)} 列 / {n_map} 種類の表記")

    if cfg.outlier_treatment != "none" and num_cols:
        bounds = {c: iqr_bounds(out[c].dropna(), cfg.outlier_iqr_k) for c in num_cols if out[c].nunique() > 2}
        if cfg.outlier_treatment == "clip_iqr":
            n_clipped = 0
            for c, (lo, hi) in bounds.items():
                n_clipped += int(((out[c] < lo) | (out[c] > hi)).sum())
                out[c] = out[c].clip(lo, hi)
            log.append(f"外れ値を IQR 境界 (k={cfg.outlier_iqr_k}) でクリップ: {n_clipped} セル")
        elif cfg.outlier_treatment == "remove_iqr":
            mask = pd.Series(False, index=out.index)
            for c, (lo, hi) in bounds.items():
                mask |= (out[c] < lo) | (out[c] > hi)
            out = out.loc[~mask].reset_index(drop=True)
            log.append(f"外れ値を含む行を削除 (k={cfg.outlier_iqr_k}): {int(mask.sum())} 行")

    if cfg.numeric_impute != "none" and num_cols:
        n_missing = int(out[num_cols].isna().sum().sum())
        if cfg.numeric_impute == "drop":
            n = len(out)
            out = out.dropna(subset=num_cols).reset_index(drop=True)
            log.append(f"数値列の欠損行を削除: {n - len(out)} 行")
        else:
            fill = out[num_cols].mean() if cfg.numeric_impute == "mean" else out[num_cols].median()
            out[num_cols] = out[num_cols].fillna(fill)
            log.append(f"数値列の欠損を{NUMERIC_IMPUTE[cfg.numeric_impute]}: {n_missing} セル")

    if cfg.categorical_impute != "none" and cat_cols:
        n_missing = int(out[cat_cols].isna().sum().sum())
        if cfg.categorical_impute == "drop":
            n = len(out)
            out = out.dropna(subset=cat_cols).reset_index(drop=True)
            log.append(f"カテゴリ列の欠損行を削除: {n - len(out)} 行")
        else:
            for c in cat_cols:
                if cfg.categorical_impute == "constant":
                    value = "missing"
                else:
                    mode = out[c].mode(dropna=True)
                    value = mode.iat[0] if not mode.empty else "missing"
                out[c] = out[c].fillna(value)
            log.append(f"カテゴリ列の欠損を{CATEGORICAL_IMPUTE[cfg.categorical_impute]}: {n_missing} セル")

    if cfg.scaling != "none" and num_cols:
        scaler = StandardScaler() if cfg.scaling == "standard" else MinMaxScaler()
        values = out[num_cols].to_numpy(dtype=float)
        # 欠損が残っていてもスケーリングできるよう NaN を許容（sklearn は NaN を無視して fit する）
        out[num_cols] = scaler.fit_transform(values)
        log.append(f"数値 {len(num_cols)} 列を{SCALING[cfg.scaling]}でスケーリング")

    if cfg.encoding != "none" and cat_cols:
        if cfg.encoding == "onehot":
            before = out.shape[1]
            out = pd.get_dummies(out, columns=cat_cols, dtype=int, dummy_na=out[cat_cols].isna().any().any())
            log.append(f"カテゴリ {len(cat_cols)} 列を One-Hot 化: {before} → {out.shape[1]} 列")
        else:
            for c in cat_cols:
                codes, _ = pd.factorize(out[c], sort=True)
                out[c] = np.where(codes < 0, np.nan, codes)
            log.append(f"カテゴリ {len(cat_cols)} 列を Ordinal エンコード（アルファベット順の整数）")

    if not log:
        log.append("前処理なし（すべて「何もしない」）")
    return out, log


def compare_shapes(before: pd.DataFrame, after: pd.DataFrame) -> pd.DataFrame:
    """ビフォー・アフターの要約比較表."""

    def _row(df: pd.DataFrame) -> dict[str, int]:
        return {
            "rows": len(df),
            "columns": df.shape[1],
            "missing_cells": int(df.isna().sum().sum()),
            "duplicate_rows": int(df.duplicated().sum()),
        }

    return pd.DataFrame({"before": _row(before), "after": _row(after)}).reset_index(names="metric")

"""基礎統計・データ品質チェック（EDA）."""

from __future__ import annotations

import re
import unicodedata

import numpy as np
import pandas as pd


def overview(df: pd.DataFrame) -> dict[str, float | int]:
    """データ全体のサマリー."""
    n_cells = df.shape[0] * df.shape[1]
    n_missing = int(df.isna().sum().sum())
    return {
        "rows": int(df.shape[0]),
        "columns": int(df.shape[1]),
        "numeric_columns": len(numeric_columns(df)),
        "categorical_columns": len(categorical_columns(df)),
        "missing_cells": n_missing,
        "missing_rate": n_missing / n_cells if n_cells else 0.0,
        "duplicate_rows": int(df.duplicated().sum()),
    }


def numeric_columns(df: pd.DataFrame) -> list[str]:
    return df.select_dtypes(include="number").columns.tolist()


def categorical_columns(df: pd.DataFrame) -> list[str]:
    return df.select_dtypes(exclude="number").columns.tolist()


def column_summary(df: pd.DataFrame) -> pd.DataFrame:
    """列ごとの型・欠損・ユニーク数."""
    rows = []
    for col in df.columns:
        s = df[col]
        non_null = s.dropna()
        rows.append(
            {
                "column": col,
                "dtype": str(s.dtype),
                "non_null": int(s.notna().sum()),
                "missing": int(s.isna().sum()),
                "missing_rate_%": round(100 * s.isna().mean(), 2),
                "unique": int(s.nunique(dropna=True)),
                "example": "" if non_null.empty else str(non_null.iloc[0]),
            }
        )
    return pd.DataFrame(rows)


def numeric_describe(df: pd.DataFrame) -> pd.DataFrame:
    """数値列の基本統計量（平均・中央値・標準偏差・分位点・歪度）."""
    num = df[numeric_columns(df)]
    if num.empty:
        return pd.DataFrame()
    desc = pd.DataFrame(
        {
            "count": num.count(),
            "mean": num.mean(),
            "std": num.std(),
            "min": num.min(),
            "25%": num.quantile(0.25),
            "median": num.median(),
            "75%": num.quantile(0.75),
            "max": num.max(),
            "skew": num.skew(),
        }
    )
    return desc.round(3).reset_index(names="column")


def categorical_describe(df: pd.DataFrame, top_n: int = 5) -> pd.DataFrame:
    rows = []
    for col in categorical_columns(df):
        vc = df[col].value_counts(dropna=True)
        rows.append(
            {
                "column": col,
                "unique": int(vc.size),
                "top_values": ", ".join(f"{k} ({v})" for k, v in vc.head(top_n).items()),
            }
        )
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- 外れ値


def iqr_bounds(s: pd.Series, k: float = 1.5) -> tuple[float, float]:
    q1, q3 = s.quantile(0.25), s.quantile(0.75)
    iqr = q3 - q1
    return float(q1 - k * iqr), float(q3 + k * iqr)


def detect_outliers(
    df: pd.DataFrame,
    method: str = "iqr",
    threshold: float = 1.5,
    columns: list[str] | None = None,
) -> pd.DataFrame:
    """外れ値候補を縦持ちの一覧で返す.

    method:
        "iqr"    : Q1 - k*IQR 未満 / Q3 + k*IQR 超（threshold = k）
        "zscore" : |z| > threshold
    """
    cols = columns if columns is not None else numeric_columns(df)
    records = []
    for col in cols:
        s = df[col].dropna()
        if s.empty or s.nunique() <= 2:  # 2値フラグ等は対象外
            continue
        if method == "iqr":
            lo, hi = iqr_bounds(s, threshold)
            mask = (s < lo) | (s > hi)
            score = pd.Series(np.nan, index=s.index)
        elif method == "zscore":
            std = s.std(ddof=0)
            if std == 0:
                continue
            score = (s - s.mean()) / std
            mask = score.abs() > threshold
            lo = float(s.mean() - threshold * std)
            hi = float(s.mean() + threshold * std)
        else:
            raise ValueError(f"unknown method: {method}")
        for idx in s.index[mask]:
            records.append(
                {
                    "row": idx,
                    "column": col,
                    "value": s.at[idx],
                    "lower": round(lo, 3),
                    "upper": round(hi, 3),
                    "z_score": None if np.isnan(score.at[idx]) else round(float(score.at[idx]), 2),
                }
            )
    return pd.DataFrame(records, columns=["row", "column", "value", "lower", "upper", "z_score"])


def outlier_summary(outliers: pd.DataFrame, df: pd.DataFrame) -> pd.DataFrame:
    if outliers.empty:
        return pd.DataFrame(columns=["column", "outliers", "rate_%"])
    counts = outliers.groupby("column").size().rename("outliers").reset_index()
    counts["rate_%"] = counts.apply(lambda r: round(100 * r["outliers"] / df[r["column"]].notna().sum(), 2), axis=1)
    return counts.sort_values("outliers", ascending=False).reset_index(drop=True)


# ---------------------------------------------------------------- 表記ゆれ


def normalize_key(value: object) -> object:
    """表記ゆれ判定用のキー: 全角→半角(NFKC)・小文字化・空白/区切り文字の除去."""
    if not isinstance(value, str):
        return value
    v = unicodedata.normalize("NFKC", value).strip().lower()
    return re.sub(r"[\s\-_‐－・/]+", "", v)


def category_variants(df: pd.DataFrame, columns: list[str] | None = None) -> pd.DataFrame:
    """同じ値と思われるが表記が異なるカテゴリを一覧化する."""
    cols = columns if columns is not None else categorical_columns(df)
    rows = []
    for col in cols:
        vc = df[col].dropna().astype(str).value_counts()
        if vc.size > 200:  # ID 列などは対象外
            continue
        groups: dict[object, list[tuple[str, int]]] = {}
        for raw, cnt in vc.items():
            groups.setdefault(normalize_key(raw), []).append((raw, int(cnt)))
        for members in groups.values():
            if len(members) > 1:
                rows.append(
                    {
                        "column": col,
                        "canonical": members[0][0].strip(),
                        "variants": " | ".join(f"'{r}' ({c})" for r, c in members),
                        "n_variants": len(members),
                        "rows_affected": sum(c for _, c in members[1:]),
                    }
                )
    return pd.DataFrame(rows, columns=["column", "canonical", "variants", "n_variants", "rows_affected"])

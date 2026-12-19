"""分析結果を Markdown レポートにまとめる（追加依存なし）."""

from __future__ import annotations

from datetime import datetime

import pandas as pd

from ds_toolkit.modeling import PRIMARY_METRIC, ExperimentResult


def md_table(df: pd.DataFrame, max_rows: int = 30, floatfmt: str = "{:.4g}") -> str:
    if df is None or df.empty:
        return "_(該当なし)_\n"
    df = df.head(max_rows)

    def fmt(v) -> str:
        if isinstance(v, float):
            return "" if pd.isna(v) else floatfmt.format(v)
        return str(v).replace("|", "\\|")

    header = "| " + " | ".join(map(str, df.columns)) + " |"
    sep = "| " + " | ".join("---" for _ in df.columns) + " |"
    body = ["| " + " | ".join(fmt(v) for v in row) + " |" for row in df.itertuples(index=False)]
    return "\n".join([header, sep, *body]) + "\n"


def build_report(
    source_label: str,
    overview: dict,
    column_summary: pd.DataFrame,
    outlier_summary: pd.DataFrame,
    variants: pd.DataFrame,
    preprocess_log: list[str],
    result: ExperimentResult | None = None,
) -> str:
    lines = [
        "# データ分析レポート",
        "",
        f"- 作成日時: {datetime.now():%Y-%m-%d %H:%M}",
        f"- データ: `{source_label}`",
        f"- 行数 × 列数: {overview['rows']} × {overview['columns']}",
        f"- 欠損セル: {overview['missing_cells']} ({overview['missing_rate']:.1%})",
        f"- 重複行: {overview['duplicate_rows']}",
        "",
        "## 1. 列サマリー",
        "",
        md_table(column_summary, max_rows=100),
        "## 2. 外れ値候補",
        "",
        md_table(outlier_summary),
        "## 3. 表記ゆれ候補",
        "",
        md_table(variants),
        "## 4. 前処理ログ",
        "",
        *[f"- {s}" for s in preprocess_log],
        "",
    ]
    if result is not None:
        primary = PRIMARY_METRIC[result.task]
        lines += [
            "## 5. モデリング結果",
            "",
            f"- タスク: {'回帰' if result.task == 'regression' else '分類'}（目的変数: `{result.target}`）",
            f"- 学習 / テスト: {result.n_train} / {result.n_test} 行",
            f"- 設定: {result.settings}",
            f"- 最良モデル（{primary}基準・ベースライン除く）: **{result.best_label}**",
            "",
            md_table(result.metrics.drop(columns=["key"])),
            "### 特徴量重要度（Permutation Importance, 最良モデル・テストデータ）",
            "",
            md_table(result.importance),
        ]
    lines += [
        "---",
        "",
        "※ 本レポートは自動生成された探索的分析結果です。意思決定に用いる際はドメイン知識による確認を行ってください。",
        "",
    ]
    return "\n".join(lines)

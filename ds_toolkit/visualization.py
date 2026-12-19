"""可視化（matplotlib）.

pyplot のグローバル状態を使わず `Figure` を直接生成するため、
marimo のリアクティブ実行で図が積み重なったりメモリリークしたりしない。
（グラフ内ラベルは日本語フォント非依存にするため英語表記）
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from matplotlib.figure import Figure

PALETTE = ["#2563eb", "#f97316", "#10b981", "#e11d48", "#8b5cf6", "#0891b2", "#ca8a04", "#64748b"]
BASE = "#2563eb"
MUTED = "#94a3b8"


def _fig(w: float = 7, h: float = 4) -> Figure:
    fig = Figure(figsize=(w, h), dpi=100, layout="constrained")
    return fig


def _style(ax) -> None:
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", alpha=0.25)


def missing_bar(df: pd.DataFrame) -> Figure:
    rate = (df.isna().mean() * 100).sort_values()
    fig = _fig(7, max(2.5, 0.28 * len(rate)))
    ax = fig.subplots()
    colors = [BASE if v > 0 else MUTED for v in rate.values]
    ax.barh(rate.index, rate.values, color=colors)
    for y, v in enumerate(rate.values):
        if v > 0:
            ax.text(v, y, f" {v:.1f}%", va="center", fontsize=8)
    ax.set_xlabel("Missing rate (%)")
    ax.set_title("Missing values by column", loc="left")
    _style(ax)
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", alpha=0.25)
    return fig


def hist_box(df: pd.DataFrame, column: str, group: str | None = None, bins: int = 30) -> Figure:
    """ヒストグラム＋箱ひげ図（group 指定時はカテゴリ別に色分け）."""
    fig = _fig(9, 4)
    ax_h, ax_b = fig.subplots(1, 2, width_ratios=[3, 2])
    data = df[[column] + ([group] if group else [])].dropna()

    if group:
        levels = data[group].astype(str).value_counts().index[: len(PALETTE)]
        edges = np.histogram_bin_edges(data[column], bins=bins)
        series = [data.loc[data[group].astype(str) == lv, column] for lv in levels]
        for lv, s, c in zip(levels, series, PALETTE):
            ax_h.hist(s, bins=edges, alpha=0.55, label=lv, color=c)
        ax_h.legend(title=group, fontsize=8, frameon=False)
        bp = ax_b.boxplot(series, tick_labels=list(levels), patch_artist=True, widths=0.6)
        for patch, c in zip(bp["boxes"], PALETTE):
            patch.set_facecolor(c)
            patch.set_alpha(0.55)
        ax_b.tick_params(axis="x", rotation=30)
    else:
        ax_h.hist(data[column], bins=bins, color=BASE, alpha=0.8)
        ax_h.axvline(data[column].mean(), color="#e11d48", ls="--", lw=1, label="mean")
        ax_h.axvline(data[column].median(), color="#0f172a", ls=":", lw=1, label="median")
        ax_h.legend(fontsize=8, frameon=False)
        bp = ax_b.boxplot(data[column], patch_artist=True, widths=0.5)
        bp["boxes"][0].set_facecolor(BASE)
        bp["boxes"][0].set_alpha(0.55)
        ax_b.set_xticks([1], [column])

    ax_h.set_title(f"Histogram: {column}", loc="left")
    ax_h.set_xlabel(column)
    ax_h.set_ylabel("count")
    ax_b.set_title("Box plot", loc="left")
    _style(ax_h)
    _style(ax_b)
    return fig


def corr_heatmap(df: pd.DataFrame, method: str = "pearson", annotate: bool = True) -> Figure:
    num = df.select_dtypes(include="number")
    corr = num.corr(method=method)
    n = len(corr)
    size = max(4.5, 0.6 * n + 2)
    fig = _fig(size + 1, size)
    ax = fig.subplots()
    im = ax.imshow(corr.to_numpy(), cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(n), corr.columns, rotation=45, ha="right", fontsize=8)
    ax.set_yticks(range(n), corr.index, fontsize=8)
    if annotate and n <= 20:
        for i in range(n):
            for j in range(n):
                v = corr.iat[i, j]
                if not np.isnan(v):
                    ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=7,
                            color="white" if abs(v) > 0.6 else "#0f172a")
    fig.colorbar(im, ax=ax, shrink=0.8, label=f"{method} r")
    ax.set_title(f"Correlation matrix ({method})", loc="left")
    return fig


def scatter(
    df: pd.DataFrame, x: str, y: str, hue: str | None = None, regression_line: bool = False
) -> Figure:
    fig = _fig(7, 5)
    ax = fig.subplots()
    cols = [x, y] + ([hue] if hue and hue not in (x, y) else [])
    data = df[cols].dropna()
    if hue and hue not in (x, y):
        if pd.api.types.is_numeric_dtype(data[hue]) and data[hue].nunique() > len(PALETTE):
            sc = ax.scatter(data[x], data[y], c=data[hue], cmap="viridis", s=18, alpha=0.75)
            fig.colorbar(sc, ax=ax, label=hue)
        else:
            for lv, c in zip(data[hue].astype(str).value_counts().index[: len(PALETTE)], PALETTE):
                sub = data[data[hue].astype(str) == lv]
                ax.scatter(sub[x], sub[y], s=18, alpha=0.75, color=c, label=lv)
            ax.legend(title=hue, fontsize=8, frameon=False)
    else:
        ax.scatter(data[x], data[y], s=18, alpha=0.7, color=BASE)

    if regression_line and len(data) >= 2 and data[x].nunique() > 1:
        slope, intercept = np.polyfit(data[x], data[y], 1)
        xs = np.linspace(data[x].min(), data[x].max(), 100)
        r = np.corrcoef(data[x], data[y])[0, 1]
        ax.plot(xs, slope * xs + intercept, color="#0f172a", lw=1.5,
                label=f"y = {slope:.3g}x + {intercept:.3g}  (r={r:.2f})")
        ax.legend(fontsize=8, frameon=False)
    ax.set_xlabel(x)
    ax.set_ylabel(y)
    ax.set_title(f"{y} vs {x}", loc="left")
    _style(ax)
    return fig


def before_after_hist(before: pd.Series, after: pd.Series, bins: int = 30) -> Figure:
    fig = _fig(9, 3.2)
    ax1, ax2 = fig.subplots(1, 2)
    ax1.hist(before.dropna(), bins=bins, color=MUTED)
    ax1.set_title(f"Before: {before.name}  (missing={before.isna().sum()})", loc="left", fontsize=10)
    ax2.hist(after.dropna(), bins=bins, color=BASE)
    ax2.set_title(f"After: {after.name}  (missing={after.isna().sum()})", loc="left", fontsize=10)
    for ax in (ax1, ax2):
        _style(ax)
    return fig


def actual_vs_predicted(y_true, y_pred, title: str = "") -> Figure:
    fig = _fig(5.5, 5)
    ax = fig.subplots()
    ax.scatter(y_true, y_pred, s=16, alpha=0.7, color=BASE)
    lo = float(min(np.min(y_true), np.min(y_pred)))
    hi = float(max(np.max(y_true), np.max(y_pred)))
    ax.plot([lo, hi], [lo, hi], color="#e11d48", ls="--", lw=1, label="ideal")
    ax.set_xlabel("actual")
    ax.set_ylabel("predicted")
    ax.set_title(title or "Actual vs Predicted", loc="left")
    ax.legend(fontsize=8, frameon=False)
    _style(ax)
    return fig


def confusion(y_true, y_pred, title: str = "") -> Figure:
    labels = sorted(pd.unique(pd.concat([pd.Series(y_true), pd.Series(y_pred)])), key=str)
    mat = pd.crosstab(pd.Categorical(y_true, labels), pd.Categorical(y_pred, labels), dropna=False).to_numpy()
    fig = _fig(4.8, 4.2)
    ax = fig.subplots()
    ax.imshow(mat, cmap="Blues")
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            ax.text(j, i, str(mat[i, j]), ha="center", va="center",
                    color="white" if mat[i, j] > mat.max() / 2 else "#0f172a")
    ax.set_xticks(range(len(labels)), [str(v) for v in labels])
    ax.set_yticks(range(len(labels)), [str(v) for v in labels])
    ax.set_xlabel("predicted")
    ax.set_ylabel("actual")
    ax.set_title(title or "Confusion matrix", loc="left")
    return fig


def importance_bar(importance: pd.DataFrame, top_n: int = 15, title: str = "") -> Figure:
    data = importance.head(top_n).iloc[::-1]
    fig = _fig(7, max(2.5, 0.35 * len(data) + 1))
    ax = fig.subplots()
    ax.barh(data["feature"], data["importance"], xerr=data["std"], color=BASE, alpha=0.85,
            error_kw={"ecolor": MUTED, "capsize": 2})
    ax.axvline(0, color="#0f172a", lw=0.8)
    ax.set_xlabel("permutation importance (score drop)")
    ax.set_title(title or "Feature importance", loc="left")
    _style(ax)
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", alpha=0.25)
    return fig

"""再現用サンプルデータ生成スクリプト.

製造ラインのロット単位データ（架空）を合成し、`data/sample_dataset.csv` に書き出す。
実務データは一切使用していない。乱数シードを固定しているため、何度実行しても同じCSVになる。

意図的に含めている「汚れ」:
    - 欠損値       : 温度・圧力・湿度・材料・作業者経験年数・目的変数に数%
    - 外れ値       : センサ異常を想定した温度（極端値）、湿度のエラーコード 999、負の圧力
    - 表記ゆれ     : line / material 列の大文字小文字・空白・全角・区切り文字の揺れ
    - 重複行       : 完全一致の重複レコード

使い方:
    uv run python scripts/make_sample_data.py
    uv run python scripts/make_sample_data.py --rows 1000 --seed 0 --out data/other.csv
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT = ROOT / "data" / "sample_dataset.csv"

LINES = ["Line-A", "Line-B", "Line-C"]
LINE_VARIANTS = {
    "Line-A": ["line-a", "LINE-A", "Line A", " Line-A", "Ｌｉｎｅ－Ａ"],
    "Line-B": ["line-b", "LINE B", "Line_B", "Line-B "],
    "Line-C": ["line-c", "Line C", "ＬＩＮＥ－Ｃ"],
}
MATERIALS = ["Steel", "Aluminum", "Resin"]
MATERIAL_VARIANTS = {
    "Steel": ["steel", "STEEL", " Steel"],
    "Aluminum": ["aluminum", "ALUMINUM", "Aluminum "],
    "Resin": ["resin", "RESIN", "Ｒｅｓｉｎ"],
}
MATERIAL_EFFECT = {"Steel": 40.0, "Aluminum": -20.0, "Resin": -60.0}
LINE_TEMP_OFFSET = {"Line-A": 0.0, "Line-B": 4.0, "Line-C": -3.0}


def _inject_variants(values: pd.Series, variants: dict[str, list[str]], rate: float, rng) -> pd.Series:
    out = values.copy()
    mask = rng.random(len(out)) < rate
    for idx in np.flatnonzero(mask):
        canonical = out.iat[idx]
        if canonical in variants:
            out.iat[idx] = rng.choice(variants[canonical])
    return out


def make_dataset(n_rows: int = 600, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)

    line = rng.choice(LINES, size=n_rows, p=[0.40, 0.35, 0.25])
    material = rng.choice(MATERIALS, size=n_rows, p=[0.45, 0.35, 0.20])
    shift = rng.choice(["Day", "Night"], size=n_rows, p=[0.6, 0.4])

    temperature = rng.normal(180, 8, n_rows) + np.vectorize(LINE_TEMP_OFFSET.get)(line)
    pressure = rng.normal(2.5, 0.3, n_rows)
    speed = rng.uniform(20, 40, n_rows)
    humidity = np.clip(rng.normal(55, 10, n_rows), 20, 90)
    additive = rng.uniform(0.5, 3.0, n_rows)
    operator_years = rng.integers(0, 21, n_rows).astype(float)
    night = (shift == "Night").astype(float)

    # 目的変数（回帰）: 引張強度。温度は最適点を持つ二次の効果。
    strength = (
        400
        + 1.8 * (temperature - 180)
        - 0.08 * (temperature - 180) ** 2
        + 30 * (pressure - 2.5)
        - 1.2 * (speed - 30)
        + 8 * additive
        - 0.15 * (humidity - 55)
        + np.vectorize(MATERIAL_EFFECT.get)(material)
        + 1.0 * operator_years
        - 5 * night
        + rng.normal(0, 8, n_rows)
    )

    # 目的変数（分類）: 不良フラグ。強度が低い・湿度が高いほど不良になりやすい。
    logit = -2.0 - (strength - np.median(strength)) / 15 + 0.04 * (humidity - 55)
    defect = (rng.random(n_rows) < 1 / (1 + np.exp(-logit))).astype(int)

    dates = pd.Timestamp("2026-01-05") + pd.to_timedelta(rng.integers(0, 180, n_rows), unit="D")

    df = pd.DataFrame(
        {
            "lot_id": [f"LOT-{i:05d}" for i in range(1, n_rows + 1)],
            "production_date": dates.strftime("%Y-%m-%d"),
            "line": line,
            "material": material,
            "shift": shift,
            "temperature_c": temperature.round(1),
            "pressure_mpa": pressure.round(3),
            "line_speed_m_min": speed.round(1),
            "humidity_pct": humidity.round(1),
            "additive_ratio_pct": additive.round(2),
            "operator_years": operator_years,
            "tensile_strength_mpa": strength.round(1),
            "defect_flag": defect,
        }
    )

    # --- 表記ゆれ ---
    df["line"] = _inject_variants(df["line"], LINE_VARIANTS, 0.08, rng)
    df["material"] = _inject_variants(df["material"], MATERIAL_VARIANTS, 0.07, rng)

    # --- 外れ値（センサ異常想定）---
    idx = rng.choice(n_rows, size=4, replace=False)
    df.loc[idx, "temperature_c"] = [248.0, 251.5, 95.0, 260.2]
    idx = rng.choice(n_rows, size=3, replace=False)
    df.loc[idx, "humidity_pct"] = 999.0  # ロガーのエラーコード
    idx = rng.choice(n_rows, size=2, replace=False)
    df.loc[idx, "pressure_mpa"] = [-0.8, -1.1]

    # --- 欠損 ---
    missing_rates = {
        "temperature_c": 0.03,
        "pressure_mpa": 0.02,
        "humidity_pct": 0.06,
        "material": 0.02,
        "operator_years": 0.04,
        "tensile_strength_mpa": 0.01,
    }
    for col, rate in missing_rates.items():
        mask = rng.random(n_rows) < rate
        df.loc[mask, col] = np.nan

    # --- 重複行 ---
    dup = df.sample(n=8, random_state=seed)
    df = pd.concat([df, dup], ignore_index=True)
    df = df.sample(frac=1.0, random_state=seed).reset_index(drop=True)
    return df


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--rows", type=int, default=600, help="生成する行数（重複行を除く）")
    parser.add_argument("--seed", type=int, default=42, help="乱数シード")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT, help="出力先CSVパス")
    args = parser.parse_args()

    df = make_dataset(args.rows, args.seed)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out, index=False, encoding="utf-8")
    print(f"wrote {len(df)} rows x {df.shape[1]} cols -> {args.out}")


if __name__ == "__main__":
    main()

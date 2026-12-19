"""CSV 読込・出力まわり."""

from __future__ import annotations

import io as _io
from datetime import datetime
from pathlib import Path

import pandas as pd

# 日本の現場データで多いエンコーディングを順に試す
ENCODINGS = ("utf-8", "utf-8-sig", "cp932")


def read_csv(source: str | Path | bytes, **kwargs) -> pd.DataFrame:
    """パスまたはバイト列から CSV を読み込む（UTF-8 / Shift_JIS(cp932) を自動判別）."""
    last_error: Exception | None = None
    for enc in ENCODINGS:
        try:
            if isinstance(source, (bytes, bytearray)):
                return pd.read_csv(_io.BytesIO(source), encoding=enc, **kwargs)
            return pd.read_csv(Path(source), encoding=enc, **kwargs)
        except UnicodeDecodeError as e:
            last_error = e
    raise ValueError(f"CSV の文字コードを判別できませんでした（試行: {', '.join(ENCODINGS)}）") from last_error


def to_csv_bytes(df: pd.DataFrame) -> bytes:
    """Excel でも文字化けしないよう BOM 付き UTF-8 でバイト列化する."""
    return df.to_csv(index=False).encode("utf-8-sig")


def timestamp() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def save_bytes(data: bytes, output_dir: str | Path, filename: str) -> Path:
    """output/ 配下にファイルを保存してパスを返す."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    path = out / filename
    path.write_bytes(data)
    return path

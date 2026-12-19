"""marimo アプリから使う、UI に依存しないデータ分析ロジック群.

UI（app.py）と処理（このパッケージ）を分離しておくことで、
処理単体をテスト・再利用できるようにしている。
"""

from ds_toolkit import data_io, eda, modeling, preprocessing, report, visualization

__all__ = ["data_io", "eda", "modeling", "preprocessing", "report", "visualization"]

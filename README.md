# DS Toolkit Demo — 基礎データ分析ワークベンチ

CSV を読み込むだけで **データ品質チェック → 前処理 → 可視化 → 簡易モデリング → レポート出力** までを
ひとつの画面で確認できる、[marimo](https://marimo.io/) 製のデータサイエンス・デモアプリです。

「データを渡したら、何がどこまで分かるのか」を事前に確認していただくためのポートフォリオです。
同梱データは製造ラインのロット情報を模した **合成データ** で、実在の企業・業務データは一切含みません。

---

## 主な機能

| # | セクション | できること |
|---|---|---|
| 1 | データ読込 | 同梱サンプル / CSV アップロード / パス指定の切替。UTF-8・Shift_JIS(cp932) を自動判別 |
| 2 | EDA・品質チェック | 行数・列数・型・欠損率・重複件数・基本統計量（平均・中央値・標準偏差・分位点・歪度）<br>外れ値候補の検知（IQR法 / Zスコア、しきい値を調整可）<br>表記ゆれ候補の検出（全角/半角・大文字小文字・空白・区切り文字） |
| 3 | 前処理プレビュー | 重複削除・表記ゆれ統一・外れ値処理（クリップ/削除）・欠損補完（平均/中央値/最頻値/削除）<br>スケーリング（Standard / Min-Max）・エンコーディング（One-Hot / Ordinal）<br>実行ログ・ビフォーアフター比較（件数・分布・カテゴリ頻度） |
| 4 | 可視化 | ヒストグラム＋箱ひげ図（カテゴリ別色分け）、相関ヒートマップ（Pearson / Spearman）、散布図（色分け・回帰直線） |
| 5 | モデリング＆評価 | 回帰/分類の自動判定、Train/Test 分割＋交差検証<br>Baseline / 線形モデル（Ridge・ロジスティック回帰）/ RandomForest の比較<br>評価指標（RMSE・MAE・R² / Accuracy・F1・ROC-AUC）、Permutation Importance |
| 6 | 出力 | 前処理済み CSV・分析レポート (Markdown)・学習済みモデル (joblib)・予測結果 CSV をダウンロード、または `output/` に一括保存 |

## クイックスタート

前提: [uv](https://docs.astral.sh/uv/) がインストール済みであること（Python 本体は uv が自動で用意します）。

```bash
gh repo clone Hugin13/DS
cd DS
uv sync                      # 依存パッケージをインストール（uv.lock でバージョン固定）
uv run marimo run app.py     # アプリとして起動 → ブラウザで http://localhost:2718 が開きます
```

その他のコマンド:

```bash
uv run marimo edit app.py                 # コードを見ながら編集・実行（ノートブックモード）
uv run pytest                             # テスト実行
uv run python scripts/make_sample_data.py # サンプルデータを再生成（シード固定で毎回同一）
```

## 画面の見方

1. **データ読込** — 上部の4つのカードで「行数・列数・欠損率・重複行」を一目で確認。ここで **目的変数** を選びます。
2. **EDA** — タブで列サマリー / 基本統計量 / カテゴリ頻度 / 欠損率グラフを切替。
   外れ値候補は「元データの行番号」付きで一覧化されるので、現場での原因確認（センサ異常・入力ミス等）に使えます。
3. **前処理** — プルダウンを変えると即座に再計算され、「何を・何件処理したか」が実行ログに残ります。
   比較する列を選ぶと、処理前後の分布（数値）または頻度表（カテゴリ）を並べて確認できます。
4. **可視化** — 「前処理後 / 生データ」を切り替えて描画。生データで色分けすると表記ゆれがそのまま別グループとして現れ、前処理の効果が分かります。
5. **モデリング** — 設定後に「▶ 学習・評価を実行」。最良モデルの予測 vs 実測（回帰）または混同行列（分類）と、特徴量重要度を表示します。
   **Baseline（平均値・最頻クラス）を必ず併記** しているので、「モデルを使う意味があるか」を判断できます。
6. **出力** — 各ファイルをダウンロード、または「output/ に一括保存」でタイムスタンプ付きで保存します。

## サンプルデータ（`data/sample_dataset.csv`）

製造ラインのロット単位データを想定した合成データ（608 行 × 13 列）。`scripts/make_sample_data.py` で再現できます。

| 列 | 内容 | 意図的に含めた「汚れ」 |
|---|---|---|
| `lot_id` / `production_date` | ロットID / 製造日 | — |
| `line` / `material` / `shift` | 製造ライン / 材料 / 勤務帯 | 表記ゆれ（`line-a`, `LINE B`, `Ｌｉｎｅ－Ａ` 等）、材料の欠損 |
| `temperature_c` / `pressure_mpa` / `line_speed_m_min` / `humidity_pct` / `additive_ratio_pct` | 工程条件 | 欠損、センサ異常値（温度の極端値・湿度 999・負の圧力） |
| `operator_years` | 作業者の経験年数 | 欠損 |
| `tensile_strength_mpa` | **目的変数（回帰）** 引張強度 | 少量の欠損 |
| `defect_flag` | **目的変数（分類）** 不良フラグ 0/1 | — |

さらに完全一致の重複行が 8 行含まれます。

## 自分のデータで使うには

1. 画面で「CSVアップロード」または「ファイルパス指定」を選ぶだけで、任意の CSV を分析できます。
2. 繰り返し使う場合は `app.py` 冒頭の `CONFIG` を書き換えてください。

```python
CONFIG = {
    "sample_csv": BASE_DIR / "data" / "sample_dataset.csv",  # デフォルトで読み込むCSV
    "target_candidates": ["tensile_strength_mpa", "defect_flag"],  # 目的変数の候補（互いに特徴量から除外）
    "id_columns": ["lot_id"],             # 分析対象外のID列
    "exclude_columns": ["production_date"],  # その他の対象外列
    "output_dir": BASE_DIR / "output",
    "random_state": 42,
    "test_size": 0.2,
}
```

> ⚠️ `.gitignore` で `data/` 配下はサンプル以外コミットされない設定にしています。社内データを誤って公開しないための安全策です。

## フォルダ構成

```
DS/
├── app.py                    # marimo アプリ本体（UI。冒頭に CONFIG）
├── ds_toolkit/               # UI に依存しない分析ロジック（テスト・再利用可能）
│   ├── data_io.py            #   CSV 読込（文字コード自動判別）・保存
│   ├── eda.py                #   基礎統計・外れ値・表記ゆれ検出
│   ├── preprocessing.py      #   前処理（補完・スケーリング・エンコード等）
│   ├── visualization.py      #   matplotlib による可視化
│   ├── modeling.py           #   scikit-learn Pipeline による学習・評価
│   └── report.py             #   Markdown レポート生成
├── data/sample_dataset.csv   # 合成サンプルデータ
├── scripts/make_sample_data.py
├── tests/test_toolkit.py     # pytest
├── output/                   # 出力先（中身は git 管理外）
├── .github/workflows/ci.yml  # GitHub Actions（テスト + ノートブック全セル実行）
├── pyproject.toml / uv.lock  # 依存関係（バージョン固定）
└── README.md
```

## 品質面での工夫

- **データリーク防止**: モデル用の補完・スケーリング・エンコードは scikit-learn `Pipeline` に組み込み、学習データのみで fit。
- **再現性**: 乱数シード固定、`uv.lock` で依存バージョン固定、サンプルデータは生成スクリプトから完全再現（テストで検証）。
- **ベースライン比較**: 平均値・最頻クラスを予測するだけのモデルと必ず比較し、過大評価を防止。
- **モデル非依存の重要度**: Permutation Importance をテストデータ上で算出（One-Hot 後でも元の列単位で解釈可能）。
- **配布可能なモデル**: 保存したモデルには表記ゆれ吸収・前処理まで含まれるため、生の CSV 列をそのまま入力して予測できます。
- **UI とロジックの分離**: `ds_toolkit/` はテスト済みで、スクリプトやバッチ処理からも利用可能。

```python
import joblib, pandas as pd
bundle = joblib.load("output/xxxx_model.joblib")
pred = bundle["pipeline"].predict(pd.read_csv("new_lots.csv")[bundle["features"]])
```

## 対応できる業務範囲（このデモで示しているもの）

- 表形式データ（CSV / Excel 由来）の品質診断と、クレンジング方針の提案
- 欠損・外れ値・表記ゆれの検出と処理、分析用データセットの作成
- 記述統計・相関分析・可視化による現状把握レポート
- 回帰・分類の基礎モデル構築と、精度・効く要因（特徴量重要度）の説明
- 上記を再実行可能なツール（marimo アプリ / Python スクリプト）として納品

このデモの範囲外（個別にご相談）: 時系列予測、画像・テキストデータ、大規模データ基盤の構築、本番システムへの組込み、因果推論 など。

## 免責事項

- 本リポジトリはポートフォリオ用のデモです。同梱データはすべて乱数から生成した架空のデータであり、実在の製品・工程・企業とは関係ありません。
- 出力される統計量・モデル評価は探索的分析の参考情報です。精度や因果関係を保証するものではなく、業務上の意思決定には各分野の専門家による確認を行ってください。
- 外部へのデータ送信は行いません（すべてローカルで処理されます）。

## ライセンス

[MIT License](LICENSE)

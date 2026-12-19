import marimo

__generated_with = "0.26.1"
app = marimo.App(width="medium", app_title="DS Toolkit Demo")


@app.cell
def _():
    # =====================================================================
    # 設定: 別のデータに流用するときは、まずここを書き換えてください
    # =====================================================================
    from pathlib import Path

    BASE_DIR = Path(__file__).resolve().parent

    CONFIG = {
        # デフォルトで読み込むCSV
        "sample_csv": BASE_DIR / "data" / "sample_dataset.csv",
        # 目的変数の候補（先頭がデフォルト）。候補同士は互いに特徴量から除外する（リーク防止）
        "target_candidates": ["tensile_strength_mpa", "defect_flag"],
        # ID列（統計・前処理・モデリングの対象外）
        "id_columns": ["lot_id"],
        # その他の対象外列（日付など、そのままでは特徴量にしない列）
        "exclude_columns": ["production_date"],
        # 出力先フォルダ
        "output_dir": BASE_DIR / "output",
        # 再現性のための乱数シード / テストデータ比率の初期値
        "random_state": 42,
        "test_size": 0.2,
    }
    return (CONFIG,)


@app.cell
def _():
    import marimo as mo
    import pandas as pd

    from ds_toolkit import data_io, eda, modeling, report
    from ds_toolkit import preprocessing as pp
    from ds_toolkit import visualization as viz

    return data_io, eda, mo, modeling, pd, pp, report, viz


@app.cell
def _(mo):
    mo.md(r"""
    # 📊 DS Toolkit Demo — 基礎データ分析ワークベンチ

    CSV を読み込むだけで **データ品質チェック → 前処理 → 可視化 → 簡易モデリング → レポート出力** までを
    一画面で確認できるデモアプリです。上から順に設定を変えると、下のセクションが自動で再計算されます。

    > 同梱データは製造ラインのロット情報を模した **合成データ** です（実在の企業・業務データは含みません）。
    """)
    return


@app.cell
def _(mo):
    mo.md(r"""
    ## 1. データ読込
    """)
    return


@app.cell
def _(mo):
    source_mode = mo.ui.radio(
        options={"同梱サンプルデータ": "sample", "CSVアップロード": "upload", "ファイルパス指定": "path"},
        value="同梱サンプルデータ",
        label="データソース",
        inline=True,
    )
    upload = mo.ui.file(filetypes=[".csv"], kind="area", label="ここに CSV をドラッグ＆ドロップ")
    path_input = mo.ui.text(placeholder="例: data/sample_dataset.csv", label="CSV パス", full_width=True)
    return path_input, source_mode, upload


@app.cell
def _(mo, path_input, source_mode, upload):
    _extra = {"upload": upload, "path": path_input}.get(source_mode.value)
    mo.vstack([source_mode, _extra] if _extra is not None else [source_mode])
    return


@app.cell
def _(CONFIG, data_io, mo, path_input, source_mode, upload):
    from pathlib import Path as _Path

    _mode = source_mode.value
    mo.stop(
        _mode == "upload" and not upload.value,
        mo.callout(mo.md("CSV ファイルをアップロードしてください。"), kind="info"),
    )
    mo.stop(
        _mode == "path" and not path_input.value.strip(),
        mo.callout(mo.md("CSV のパスを入力してください。"), kind="info"),
    )

    _error = None
    df_raw = None
    try:
        if _mode == "upload":
            df_raw = data_io.read_csv(upload.contents())
            source_label = upload.name()
        elif _mode == "path":
            _p = _Path(path_input.value.strip().strip('"'))
            _p = _p if _p.is_absolute() else CONFIG["sample_csv"].parents[1] / _p
            df_raw = data_io.read_csv(_p)
            source_label = str(_p)
        else:
            df_raw = data_io.read_csv(CONFIG["sample_csv"])
            source_label = CONFIG["sample_csv"].name
    except Exception as e:  # noqa: BLE001 - UI にそのまま表示する
        _error = f"{type(e).__name__}: {e}"
        source_label = ""

    mo.stop(_error is not None, mo.callout(mo.md(f"**読み込みに失敗しました**\n\n`{_error}`"), kind="danger"))
    mo.stop(df_raw is None or df_raw.empty, mo.callout(mo.md("データが空です。"), kind="warn"))
    return df_raw, source_label


@app.cell
def _(CONFIG, df_raw, eda, mo):
    _numeric = eda.numeric_columns(df_raw)
    _candidates = [c for c in CONFIG["target_candidates"] if c in df_raw.columns]
    _default = _candidates[0] if _candidates else (_numeric[-1] if _numeric else df_raw.columns[-1])
    target_select = mo.ui.dropdown(options=list(df_raw.columns), value=_default, label="目的変数（target）")
    return (target_select,)


@app.cell
def _(df_raw, eda, mo, source_label, target_select):
    overview = eda.overview(df_raw)
    mo.vstack(
        [
            mo.md(f"**読込中のデータ:** `{source_label}`"),
            mo.hstack(
                [
                    mo.stat(f"{overview['rows']:,}", label="行数", bordered=True),
                    mo.stat(overview["columns"], label="列数",
                            caption=f"数値 {overview['numeric_columns']} / カテゴリ {overview['categorical_columns']}",
                            bordered=True),
                    mo.stat(f"{overview['missing_rate']:.1%}", label="欠損率",
                            caption=f"{overview['missing_cells']:,} セル", bordered=True),
                    mo.stat(overview["duplicate_rows"], label="重複行", bordered=True),
                ],
                widths="equal",
            ),
            target_select,
            mo.accordion({"データプレビュー（先頭100行）": mo.ui.table(df_raw.head(100), selection=None, page_size=10)}),
        ]
    )
    return (overview,)


@app.cell
def _(mo):
    mo.md(r"""
    ## 2. 基礎統計・データ品質チェック（EDA）
    """)
    return


@app.cell
def _(df_raw, eda, mo, viz):
    column_summary = eda.column_summary(df_raw)
    mo.ui.tabs(
        {
            "列サマリー（型・欠損・ユニーク数）": mo.ui.table(column_summary, selection=None, page_size=20),
            "数値列の基本統計量": mo.ui.table(eda.numeric_describe(df_raw), selection=None, page_size=20),
            "カテゴリ列の頻度": mo.ui.table(eda.categorical_describe(df_raw), selection=None),
            "欠損率グラフ": viz.missing_bar(df_raw),
        }
    )
    return (column_summary,)


@app.cell
def _(mo):
    outlier_method = mo.ui.dropdown(
        options={"IQR法": "iqr", "Zスコア": "zscore"}, value="IQR法", label="外れ値の検知方法"
    )
    iqr_k = mo.ui.slider(1.0, 3.0, step=0.1, value=1.5, label="IQR 係数 k", show_value=True)
    z_threshold = mo.ui.slider(2.0, 5.0, step=0.5, value=3.0, label="|Z| のしきい値", show_value=True)
    return iqr_k, outlier_method, z_threshold


@app.cell
def _(CONFIG, df_raw, eda, iqr_k, mo, outlier_method, z_threshold):
    _threshold = iqr_k.value if outlier_method.value == "iqr" else z_threshold.value
    _cols = [c for c in eda.numeric_columns(df_raw) if c not in CONFIG["id_columns"]]
    outliers = eda.detect_outliers(df_raw, outlier_method.value, _threshold, _cols)
    outlier_table = eda.outlier_summary(outliers, df_raw)
    _rule = (
        f"Q1 − {iqr_k.value}×IQR 未満、または Q3 + {iqr_k.value}×IQR 超"
        if outlier_method.value == "iqr"
        else f"|Z| > {z_threshold.value}"
    )
    mo.vstack(
        [
            mo.md("### 外れ値候補"),
            mo.hstack([outlier_method, iqr_k if outlier_method.value == "iqr" else z_threshold], justify="start"),
            mo.md(f"判定ルール: **{_rule}** ／ 候補 **{len(outliers)} 件**（2値の列は対象外）"),
            mo.hstack(
                [
                    mo.ui.table(outlier_table, selection=None, label="列別件数"),
                    mo.ui.table(
                        outliers if outlier_method.value == "zscore" else outliers.drop(columns=["z_score"]),
                        selection=None,
                        page_size=8,
                        label="候補一覧（row = 元データの行番号）",
                    ),
                ],
                widths=[1, 2],
            ),
        ]
    )
    return (outlier_table,)


@app.cell
def _(df_raw, eda, mo):
    variants = eda.category_variants(df_raw)
    mo.vstack(
        [
            mo.md("### 表記ゆれ候補（全角/半角・大文字小文字・空白・区切り文字の違い）"),
            mo.ui.table(variants, selection=None)
            if not variants.empty
            else mo.callout(mo.md("表記ゆれ候補は見つかりませんでした。"), kind="success"),
        ]
    )
    return (variants,)


@app.cell
def _(mo):
    mo.md(r"""
    ## 3. 前処理・クレンジングのプレビュー

    ID 列・対象外列・目的変数は補完／スケーリング／エンコードの対象外です。
    """)
    return


@app.cell
def _(mo, pp):
    def _dd(options: dict, default: str, label: str):
        _inv = {v: k for k, v in options.items()}
        return mo.ui.dropdown(options=_inv, value=options[default], label=label)

    pp_dedupe = mo.ui.checkbox(value=True, label="重複行を削除")
    pp_normalize = mo.ui.checkbox(value=True, label="表記ゆれを統一")
    pp_outlier = _dd(pp.OUTLIER_TREATMENT, "none", "外れ値処理（IQR, k=1.5）")
    pp_num_impute = _dd(pp.NUMERIC_IMPUTE, "median", "数値の欠損")
    pp_cat_impute = _dd(pp.CATEGORICAL_IMPUTE, "most_frequent", "カテゴリの欠損")
    pp_scaling = _dd(pp.SCALING, "none", "スケーリング")
    pp_encoding = _dd(pp.ENCODING, "none", "カテゴリエンコード")

    mo.vstack(
        [
            mo.hstack([pp_dedupe, pp_normalize, pp_outlier], justify="start", gap=2),
            mo.hstack([pp_num_impute, pp_cat_impute], justify="start", gap=2),
            mo.hstack([pp_scaling, pp_encoding], justify="start", gap=2),
        ]
    )
    return (
        pp_cat_impute,
        pp_dedupe,
        pp_encoding,
        pp_normalize,
        pp_num_impute,
        pp_outlier,
        pp_scaling,
    )


@app.cell
def _(
    CONFIG,
    df_raw,
    pp,
    pp_cat_impute,
    pp_dedupe,
    pp_encoding,
    pp_normalize,
    pp_num_impute,
    pp_outlier,
    pp_scaling,
    target_select,
):
    excluded_columns = [
        c for c in [*CONFIG["id_columns"], *CONFIG["exclude_columns"], target_select.value] if c in df_raw.columns
    ]
    pp_config = pp.PreprocessConfig(
        drop_duplicates=pp_dedupe.value,
        normalize_categories=pp_normalize.value,
        outlier_treatment=pp_outlier.value,
        numeric_impute=pp_num_impute.value,
        categorical_impute=pp_cat_impute.value,
        scaling=pp_scaling.value,
        encoding=pp_encoding.value,
        exclude_columns=excluded_columns,
    )
    df_proc, pp_log = pp.preprocess(df_raw, pp_config)
    return df_proc, excluded_columns, pp_config, pp_log


@app.cell
def _(df_raw, eda, excluded_columns, mo):
    _cols = [c for c in df_raw.columns if c not in excluded_columns and df_raw[c].nunique() <= 200]
    _num = [c for c in _cols if c in eda.numeric_columns(df_raw)]
    compare_col = mo.ui.dropdown(options=_cols, value=(_num or _cols)[0], label="比較する列")
    return (compare_col,)


@app.cell
def _(compare_col, df_proc, df_raw, mo, pd, pp, pp_log, viz):
    _c = compare_col.value
    if _c not in df_proc.columns:
        _detail = mo.callout(mo.md(f"`{_c}` は One-Hot 化により複数列に展開されました。"), kind="info")
    elif pd.api.types.is_numeric_dtype(df_raw[_c]):
        _detail = viz.before_after_hist(df_raw[_c], df_proc[_c])
    else:
        _vc = pd.concat(
            [
                df_raw[_c].value_counts(dropna=False).rename("before"),
                df_proc[_c].value_counts(dropna=False).rename("after"),
            ],
            axis=1,
        ).fillna(0).astype(int)
        _vc.index = _vc.index.map(lambda v: repr(v) if isinstance(v, str) else str(v))
        _detail = mo.ui.table(_vc.reset_index(names="value"), selection=None, page_size=15)

    mo.vstack(
        [
            mo.hstack(
                [
                    mo.vstack([mo.md("**実行ログ**"), mo.md("\n".join(f"- {s}" for s in pp_log))]),
                    mo.vstack([mo.md("**ビフォー・アフター**"),
                               mo.ui.table(pp.compare_shapes(df_raw, df_proc), selection=None)]),
                ],
                widths=[3, 2],
            ),
            compare_col,
            _detail,
            mo.accordion(
                {
                    "処理前（先頭20行）": mo.ui.table(df_raw.head(20), selection=None),
                    "処理後（先頭20行）": mo.ui.table(df_proc.head(20), selection=None),
                }
            ),
        ]
    )
    return


@app.cell
def _(mo):
    mo.md(r"""
    ## 4. 可視化
    """)
    return


@app.cell
def _(mo):
    viz_source = mo.ui.radio(
        options={"前処理後のデータ": "proc", "生データ": "raw"}, value="前処理後のデータ", label="対象データ", inline=True
    )
    viz_source
    return (viz_source,)


@app.cell
def _(CONFIG, df_proc, df_raw, eda, excluded_columns, mo, viz_source):
    df_viz = df_proc if viz_source.value == "proc" else df_raw
    _num = eda.numeric_columns(df_viz)
    _skip = set(CONFIG["id_columns"]) | set(CONFIG["exclude_columns"])
    # 色分けに使える低カーディナリティ列（カテゴリ ≤ 20 水準、数値 ≤ 8 水準）
    _groups = ["(なし)"] + [
        c
        for c in df_viz.columns
        if c not in _skip and df_viz[c].nunique() <= (8 if c in _num else 20)
    ]
    _num_feats = [c for c in _num if c not in excluded_columns] or _num
    # 散布図の Y 初期値: 連続値の目的変数候補を優先
    _target_like = [c for c in CONFIG["target_candidates"] if c in _num and df_viz[c].nunique() > 10]
    _target_like = _target_like or [c for c in _num if c != _num_feats[0]]

    hist_col = mo.ui.dropdown(options=_num, value=_num_feats[0], label="列")
    hist_group = mo.ui.dropdown(options=_groups, value="(なし)", label="色分け")
    hist_bins = mo.ui.slider(5, 80, step=5, value=30, label="ビン数", show_value=True)
    corr_method = mo.ui.dropdown(options=["pearson", "spearman"], value="pearson", label="相関係数")
    scatter_x = mo.ui.dropdown(options=_num, value=_num_feats[0], label="X")
    scatter_y = mo.ui.dropdown(options=_num, value=(_target_like or _num)[0], label="Y")
    scatter_hue = mo.ui.dropdown(
        options=_groups + [c for c in _num if c not in _groups], value="(なし)", label="色分け"
    )
    scatter_reg = mo.ui.checkbox(value=True, label="回帰直線を表示")
    return (
        corr_method,
        df_viz,
        hist_bins,
        hist_col,
        hist_group,
        scatter_hue,
        scatter_reg,
        scatter_x,
        scatter_y,
    )


@app.cell
def _(
    corr_method,
    df_viz,
    hist_bins,
    hist_col,
    hist_group,
    mo,
    scatter_hue,
    scatter_reg,
    scatter_x,
    scatter_y,
    viz,
):
    _group = None if hist_group.value == "(なし)" else hist_group.value
    _hue = None if scatter_hue.value == "(なし)" else scatter_hue.value
    mo.ui.tabs(
        {
            "ヒストグラム / 箱ひげ図": mo.vstack(
                [
                    mo.hstack([hist_col, hist_group, hist_bins], justify="start"),
                    viz.hist_box(df_viz, hist_col.value, _group, hist_bins.value),
                ]
            ),
            "相関ヒートマップ": mo.vstack([corr_method, viz.corr_heatmap(df_viz, corr_method.value)]),
            "散布図": mo.vstack(
                [
                    mo.hstack([scatter_x, scatter_y, scatter_hue, scatter_reg], justify="start"),
                    viz.scatter(df_viz, scatter_x.value, scatter_y.value, _hue, scatter_reg.value),
                ]
            ),
        }
    )
    return


@app.cell
def _(mo):
    mo.md(r"""
    ## 5. 基礎モデリング＆評価

    - 欠損補完・スケーリング・エンコードは **学習データのみで fit する Pipeline** 内で行います（テストデータへのリーク防止）。
      手法はセクション3の選択を引き継ぎます（補完が「何もしない/削除」の場合は中央値、エンコード「なし」の場合は One-Hot）。
    - 重複削除・表記ゆれ統一・外れ値処理（行単位のクレンジング）は学習前に適用します。
    - 比較: **Baseline**（平均値/最頻クラス）→ **線形モデル**（Ridge / ロジスティック回帰）→ **RandomForest**
    """)
    return


@app.cell
def _(CONFIG, df_raw, excluded_columns, mo, target_select):
    _leak = [c for c in CONFIG["target_candidates"] if c != target_select.value]
    _features = [c for c in df_raw.columns if c not in excluded_columns and c not in _leak]
    _all = [c for c in df_raw.columns if c != target_select.value]

    task_select = mo.ui.radio(
        options={"自動判定": "auto", "回帰": "regression", "分類": "classification"},
        value="自動判定",
        label="タスク",
        inline=True,
    )
    feature_select = mo.ui.multiselect(options=_all, value=_features, label="特徴量")
    model_select = mo.ui.multiselect(
        options={"Baseline": "baseline", "線形モデル": "linear", "RandomForest": "rf"},
        value=["Baseline", "線形モデル", "RandomForest"],
        label="比較するモデル",
    )
    test_size = mo.ui.slider(0.1, 0.5, step=0.05, value=CONFIG["test_size"], label="テストデータ比率", show_value=True)
    cv_folds = mo.ui.slider(3, 10, step=1, value=5, label="CV 分割数", show_value=True)
    train_button = mo.ui.run_button(label="▶ 学習・評価を実行", kind="success")

    mo.vstack(
        [
            mo.hstack([mo.md(f"目的変数: **`{target_select.value}`**"), task_select], justify="start", gap=2),
            feature_select,
            model_select,
            mo.hstack([test_size, cv_folds], justify="start", gap=2),
            train_button,
        ]
    )
    return cv_folds, feature_select, model_select, task_select, test_size, train_button


@app.cell
def _(
    CONFIG,
    cv_folds,
    df_raw,
    feature_select,
    mo,
    model_select,
    modeling,
    pp,
    pp_config,
    target_select,
    task_select,
    test_size,
    train_button,
):
    result = None
    model_error = None
    if train_button.value:
        # 行単位のクレンジングのみ先に適用（補完・スケーリング・エンコードは Pipeline 側）
        _row_cfg = pp.PreprocessConfig(
            drop_duplicates=pp_config.drop_duplicates,
            normalize_categories=pp_config.normalize_categories,
            outlier_treatment=pp_config.outlier_treatment,
            numeric_impute="none",
            categorical_impute="none",
            exclude_columns=pp_config.exclude_columns,
        )
        _df_model, _ = pp.preprocess(df_raw, _row_cfg)
        try:
            with mo.status.spinner(title="学習・評価中..."):
                result = modeling.run_experiment(
                    _df_model,
                    target=target_select.value,
                    features=list(feature_select.value),
                    task=task_select.value,
                    model_keys=list(model_select.value) or None,
                    test_size=test_size.value,
                    random_state=CONFIG["random_state"],
                    numeric_impute=pp_config.numeric_impute,
                    scaling=pp_config.scaling,
                    encoding=pp_config.encoding,
                    cv_folds=cv_folds.value,
                )
        except Exception as e:  # noqa: BLE001
            model_error = f"{type(e).__name__}: {e}"
    return model_error, result


@app.cell
def _(mo, model_error, modeling, result, viz):
    if model_error:
        _out = mo.callout(mo.md(f"**学習に失敗しました**\n\n`{model_error}`"), kind="danger")
    elif result is None:
        _out = mo.callout(mo.md("設定を確認して **「▶ 学習・評価を実行」** を押してください。"), kind="neutral")
    else:
        _best = result.best_model_key
        _task_jp = "回帰" if result.task == "regression" else "分類"
        _pred = result.predictions[_best]
        _diag = (
            viz.actual_vs_predicted(result.y_test, _pred, f"Actual vs Predicted ({_best})")
            if result.task == "regression"
            else viz.confusion(result.y_test, _pred, f"Confusion matrix ({_best})")
        )
        _out = mo.vstack(
            [
                mo.callout(
                    mo.md(
                        f"**{_task_jp}タスク** ／ 学習 {result.n_train} 行・テスト {result.n_test} 行 ／ "
                        f"最良モデル（{modeling.PRIMARY_METRIC[result.task]}基準）: **{result.best_label}**"
                    ),
                    kind="success",
                ),
                mo.md("**テストデータでの評価指標**（CV は学習データ内の交差検証）"),
                mo.ui.table(result.metrics.drop(columns=["key"]), selection=None),
                mo.hstack(
                    [_diag, viz.importance_bar(result.importance, title=f"Permutation importance ({_best})")],
                    widths=[2, 3],
                ),
                mo.accordion(
                    {
                        "特徴量重要度（表）": mo.ui.table(result.importance.round(4), selection=None),
                        "テストデータの予測結果": mo.ui.table(result.prediction_frame(), selection=None),
                    }
                ),
            ]
        )
    _out
    return


@app.cell
def _(mo):
    mo.md(r"""
    ## 6. 出力（ダウンロード / output フォルダへ保存）
    """)
    return


@app.cell
def _(
    column_summary,
    data_io,
    df_proc,
    outlier_table,
    overview,
    pp_log,
    report,
    result,
    source_label,
    variants,
):
    import io as _io

    import joblib as _joblib

    report_md = report.build_report(source_label, overview, column_summary, outlier_table, variants, pp_log, result)

    exports = {"processed.csv": data_io.to_csv_bytes(df_proc), "report.md": report_md.encode("utf-8")}
    if result is not None:
        _buf = _io.BytesIO()
        _joblib.dump(
            {
                "pipeline": result.pipelines[result.best_model_key],
                "task": result.task,
                "target": result.target,
                "features": result.features,
                "metrics": result.metrics.to_dict("records"),
                "settings": result.settings,
            },
            _buf,
        )
        exports["model.joblib"] = _buf.getvalue()
        exports["predictions.csv"] = data_io.to_csv_bytes(result.prediction_frame())
    return (exports,)


@app.cell
def _(mo):
    save_button = mo.ui.run_button(label="💾 output/ に一括保存", kind="neutral")
    return (save_button,)


@app.cell
def _(CONFIG, data_io, exports, mo, save_button):
    _labels = {
        "processed.csv": "前処理済み CSV",
        "report.md": "分析レポート (Markdown)",
        "model.joblib": "学習済みモデル (joblib)",
        "predictions.csv": "テスト予測結果 CSV",
    }
    _mimes = {".csv": "text/csv", ".md": "text/markdown", ".joblib": "application/octet-stream"}
    _downloads = [
        mo.download(
            data=_data,
            filename=_name,
            mimetype=_mimes[_name[_name.rfind("."):]],
            label=_labels[_name],
        )
        for _name, _data in exports.items()
    ]

    _saved = None
    if save_button.value:
        _ts = data_io.timestamp()
        _paths = [
            data_io.save_bytes(_data, CONFIG["output_dir"], f"{_ts}_{_name}") for _name, _data in exports.items()
        ]
        _saved = mo.callout(
            mo.md("保存しました:\n\n" + "\n".join(f"- `{p}`" for p in _paths)), kind="success"
        )

    _note = (
        mo.md("_学習済みモデル・予測結果は、セクション5で学習を実行すると追加されます。_")
        if "model.joblib" not in exports
        else mo.md("")
    )
    mo.vstack([x for x in [mo.hstack(_downloads, justify="start", wrap=True), save_button, _note, _saved] if x is not None])
    return


@app.cell
def _(mo):
    mo.md(r"""
    ---
    <small>
    ※ 本アプリは探索的分析のデモです。出力結果は意思決定の参考情報であり、精度や因果関係を保証するものではありません。
    </small>
    """)
    return


if __name__ == "__main__":
    app.run()

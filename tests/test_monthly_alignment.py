"""起点も月の代表にそろえたデータセット(2026-12、案A)と、ケース1(波形コサイン+加速度RMSEのスコア)・
ケース2(サイクル内の分散)のテスト(合成データ、CPU、小規模)。"""

import json
import sqlite3

import numpy as np
import pandas as pd
import pytest

from synthetic_artifacts import build_artifacts
from test_extension import _write_raw_trend_dir

from acceleration_forecasting_v2.cli import main
from acceleration_forecasting_v2.datasets.cycle_features import (
    FEATURE_DIM, fit_cycle_feature_normalization, normalize_cycle_features, split_cycle_features,
)
from acceleration_forecasting_v2.datasets.extension import apply_extensions_to_catalog, build_extended_artifacts
from acceleration_forecasting_v2.datasets.history import build_history_window
from acceleration_forecasting_v2.datasets.monthly_alignment import align_catalog, monthly_representatives
from acceleration_forecasting_v2.datasets.normalization import Normalization
from acceleration_forecasting_v2.evaluation.feature_screening import _catalog_groups
from acceleration_forecasting_v2.evaluation.forgetting_factor import forecast_grid
from acceleration_forecasting_v2.retrieval.waveform_history import history_trend_windows, trend_cycle_ages


# --- 月の代表 --------------------------------------------------------------------------------

def test_representative_is_the_closest_measurement_to_the_first_of_the_month():
    dates = pd.to_datetime(["2023-02-20", "2023-03-03", "2023-03-12", "2023-03-28", "2023-04-14"])
    reps = dict(monthly_representatives(dates))
    assert reps[pd.Timestamp("2023-03-01")] == pd.Timestamp("2023-03-03")
    assert reps[pd.Timestamp("2023-04-01")] == pd.Timestamp("2023-03-28")  # 前の暦月にある代表
    assert pd.Timestamp("2023-02-01") not in reps  # 2/20 は 2/1 から19日(±15日の外)


def test_ties_prefer_the_past_side_and_a_date_is_used_only_once():
    dates = pd.to_datetime(["2023-02-27", "2023-03-03"])  # 3/1 から2日ずつ(過去側を優先)
    reps = dict(monthly_representatives(dates))
    assert reps[pd.Timestamp("2023-03-01")] == pd.Timestamp("2023-02-27")
    used = [date for _, date in monthly_representatives(pd.to_datetime(["2023-02-14", "2023-02-16"]))]
    assert len(used) == len(set(used))


def test_months_without_a_measurement_within_15_days_are_skipped():
    reps = dict(monthly_representatives(pd.to_datetime(["2023-01-02", "2023-03-02"])))
    assert pd.Timestamp("2023-02-01") not in reps


def _catalog(rows, cutoff=""):
    return pd.DataFrame([{
        "trend_id": f"t{i}", "dataset_id": "seg", "measurement_date": d, "direction": "U", "bin_start_m": 0.0,
        "bin_end_m": 100.0, "current_acc_z_max": v, "future_values": "[]", "future_mask": "[]", "selected_dates": "[]",
        "cutoff_maintenance_date": cutoff, "maintenance_type": "", "maintenance_description": "",
    } for i, (d, v) in enumerate(rows)])


def _monthly_rows(start="2022-01-01", months=20, per_month=(2, 12, 24)):
    rows = []
    for m in range(months):
        month = pd.Timestamp(start) + pd.DateOffset(months=m)
        for day in per_month:
            rows.append(((month + pd.Timedelta(days=day - 1)).strftime("%Y-%m-%d"), 1.0 + 0.01 * m + 0.001 * day))
    return rows


def test_aligned_catalog_keeps_one_record_per_month_and_targets_are_the_later_representatives():
    catalog = _catalog(_monthly_rows())
    aligned = align_catalog(catalog)
    assert not aligned.duplicated(["dataset_id", "anchor_month"]).any()
    assert len(aligned) < len(catalog)
    reps = dict(monthly_representatives(pd.to_datetime(catalog["measurement_date"])))
    value_of = dict(zip(pd.to_datetime(catalog["measurement_date"]), catalog["current_acc_z_max"]))
    row = aligned.iloc[3]
    month = pd.Timestamp(row["anchor_month"])
    assert reps[month] == pd.Timestamp(row["measurement_date"])
    values, selected = json.loads(row["future_values"]), json.loads(row["selected_dates"])
    for k in range(1, 13):
        target = reps.get(month + pd.DateOffset(months=k))
        if target is not None:
            assert pd.Timestamp(selected[k - 1]) == target and values[k - 1] == pytest.approx(value_of[target])
    # 同じ区間で正解が完全に同じ起点(8か月以上有効)は無い
    valid = aligned["future_mask"].map(lambda text: sum(json.loads(text)))
    assert not aligned.loc[valid >= 8].duplicated(["dataset_id", "future_values"]).any()


def test_aligned_targets_stop_before_the_next_maintenance():
    aligned = align_catalog(_catalog(_monthly_rows(), cutoff="2022-09-01"))
    for row in aligned.itertuples(index=False):
        for date, flag in zip(json.loads(row.selected_dates), json.loads(row.future_mask)):
            if flag:
                assert pd.Timestamp(date) < pd.Timestamp("2022-09-01")


def test_history_of_an_aligned_anchor_is_the_representative_of_each_past_month():
    aligned = align_catalog(_catalog(_monthly_rows()))
    section = aligned.assign(measurement_date=pd.to_datetime(aligned["measurement_date"]),
                             acc_z_max=aligned["current_acc_z_max"])
    reps = dict(monthly_representatives(section["measurement_date"]))
    row = aligned.iloc[10]
    month = pd.Timestamp(row["anchor_month"])
    _, mask, dates = build_history_window(section, pd.Timestamp(row["measurement_date"]), months=6, anchor_month=month)
    for k, date in enumerate(dates[:-1]):
        expected = reps.get(month - pd.DateOffset(months=5 - k))
        assert (pd.Timestamp(date) if date else None) == expected
    assert dates[-1] == row["measurement_date"]


def test_history_window_without_anchor_month_is_unchanged():
    section = pd.DataFrame({"measurement_date": pd.to_datetime(["2023-01-30", "2023-03-02", "2023-03-30"]),
                            "acc_z_max": [1.0, 2.0, 3.0]})
    default = build_history_window(section, "2023-03-30", months=3)
    explicit = build_history_window(section, "2023-03-30", months=3, anchor_month="2023-03-01")
    shifted = build_history_window(section, "2023-03-30", months=3, anchor_month="2023-04-01")
    np.testing.assert_array_equal(default[1], explicit[1])
    assert default[2] == explicit[2] == ["", "2023-01-30", "2023-03-30"]
    assert shifted[2] == ["2023-01-30", "2023-03-02", "2023-03-30"]  # 4月起点: 2月・3月の代表が並ぶ


def test_extensions_fill_from_the_month_after_the_anchor_month():
    aligned = align_catalog(_catalog(_monthly_rows(months=6)))
    row = aligned.loc[pd.to_datetime(aligned["measurement_date"]) < pd.to_datetime(aligned["anchor_month"])]
    assert len(row), "前の暦月にある代表が無い合成データ"
    target = row.iloc[[0]]
    cycles = pd.DataFrame({"dataset_id": ["seg"], "cycle_start": ["2021-12-01"]})
    month = pd.Timestamp(target["anchor_month"].iloc[0])
    extensions = pd.DataFrame({"dataset_id": ["seg"] * 24,
                               "month": [(month + pd.DateOffset(months=k)).strftime("%Y-%m-%d") for k in range(1, 25)],
                               "value": [float(k) for k in range(1, 25)]})
    filled = apply_extensions_to_catalog(target, cycles, extensions)
    values, synthetic = json.loads(filled["future_values"].iloc[0]), json.loads(filled["future_synthetic_mask"].iloc[0])
    for k in range(12):
        if synthetic[k]:
            assert values[k] == pytest.approx(float(k + 1))  # M+k+1 の合成値


def test_forecast_grid_and_cycle_ages_use_the_anchor_month():
    grid = forecast_grid("2023-02-20", 2, anchor_month="2023-03-01")
    assert list(grid) == [pd.Timestamp("2023-04-01"), pd.Timestamp("2023-05-01")]
    assert list(forecast_grid("2023-02-20", 1)) == [pd.Timestamp("2023-03-01")]
    catalog = pd.DataFrame({"trend_id": ["a", "b"], "measurement_date": ["2023-02-20", "2023-02-20"],
                            "cycle_start": ["2022-12-05", "2022-12-05"], "anchor_month": ["2023-03-01", ""]})
    assert trend_cycle_ages(catalog) == {"a": 3, "b": 2}


# --- 端から端まで(合成の成果物) -------------------------------------------------------------

@pytest.fixture(scope="module")
def aligned(tmp_path_factory):
    root = tmp_path_factory.mktemp("monthly_alignment")
    artifact_dir, trend_dir, extended_dir, aligned_dir = (root / "artifacts", root / "trends", root / "extended",
                                                          root / "aligned")
    build_artifacts(artifact_dir, n_datasets=12, months=22, seed=0)
    _write_raw_trend_dir(trend_dir, 12, 22)
    build_extended_artifacts(artifact_dir, extended_dir, trend_dir=trend_dir, seed=42)
    assert main(["align-monthly", "--artifact-dir", str(artifact_dir), "--extended-dir", str(extended_dir),
                 "--output-dir", str(aligned_dir)]) == 0
    dataset = root / "dataset"
    common = ["--artifact-dir", str(artifact_dir), "--device", "cpu", "--inference-max-per-segment", "10",
              "--trend-catalog-path", str(aligned_dir / "trend_catalog.csv"),
              "--database-path", str(aligned_dir / "vector_database.sqlite")]
    assert main(["prepare", *common, "--output-dir", str(dataset), "--history-months", "18",
                 "--extend-splits", "model_train", "model_validation", "inference"]) == 0
    guide_common = ["--source-dir", str(dataset), "--artifact-dir", str(artifact_dir), "--device", "cpu",
                    "--database-path", str(aligned_dir / "vector_database.sqlite"),
                    "--trend-catalog-path", str(aligned_dir / "trend_catalog.csv"), "--history-months", "6"]
    assert main(["rebuild-guides", *guide_common, "--output-dir", str(root / "r0")]) == 0
    assert main(["rebuild-guides", *guide_common, "--output-dir", str(root / "c1"), "--history-rmse-weight", "1.0"]) == 0
    return dict(root=root, artifact_dir=artifact_dir, extended_dir=extended_dir, aligned_dir=aligned_dir,
                dataset=dataset)


def test_aligned_artifacts_keep_database_and_catalog_in_step(aligned):
    catalog = pd.read_csv(aligned["aligned_dir"] / "trend_catalog.csv", encoding="utf-8-sig")
    connection = sqlite3.connect(aligned["aligned_dir"] / "vector_database.sqlite")
    trends = pd.read_sql_query("SELECT trend_id, future_values, future_mask, guide_available_date FROM trends",
                               connection)
    orphans = connection.execute("SELECT COUNT(*) FROM waveform_records WHERE trend_id NOT IN "
                                 "(SELECT trend_id FROM trends)").fetchone()[0]
    connection.close()
    assert orphans == 0
    merged = trends.merge(catalog, on="trend_id", suffixes=("_db", ""))
    assert len(merged) == len(trends) and len(trends) > 0
    assert (merged["future_values_db"] == merged["future_values"]).all()
    expected = (pd.to_datetime(merged["anchor_month"]) + pd.DateOffset(months=12) + pd.Timedelta(days=15))
    assert (pd.to_datetime(merged["guide_available_date"]) >= expected).all()
    summary = json.loads((aligned["aligned_dir"] / "alignment_summary.json").read_text(encoding="utf-8"))
    assert summary["catalog"]["records_after"] == len(catalog)
    original = sqlite3.connect(aligned["extended_dir"] / "vector_database.sqlite")
    assert original.execute("SELECT COUNT(*) FROM trends").fetchone()[0] >= len(trends)  # 元のDBは変えない
    original.close()


def test_prepare_on_aligned_catalog_writes_anchor_month(aligned):
    for split in ("model_train", "model_validation", "inference"):
        metadata = pd.read_csv(aligned["dataset"] / split / "metadata.csv", encoding="utf-8-sig")
        assert "anchor_month" in metadata.columns
        assert not metadata.duplicated(["dataset_id", "anchor_month"]).any()


def test_case1_metadata_records_cosine_and_rmse(aligned):
    base = pd.read_csv(aligned["root"] / "r0" / "model_validation" / "metadata.csv", encoding="utf-8-sig")
    case1 = pd.read_csv(aligned["root"] / "c1" / "model_validation" / "metadata.csv", encoding="utf-8-sig")
    assert set(base["guide_search_method"]) == {"waveform_history_cosine"}
    assert "guide_history_rmses" not in base.columns
    assert set(case1["guide_search_method"]) == {"waveform_history_cosine_rmse"}
    rmses = [value for text in case1["guide_history_rmses"] for value in json.loads(text)]
    assert rmses and all(value is not None and value >= 0 for value in rmses)


def test_case1_score_prefers_smaller_rmse_and_none_keeps_cosine_order(aligned):
    from acceleration_forecasting_v2.retrieval.search import GuideIndex
    from acceleration_forecasting_v2.retrieval.waveform_history import build_waveform_history_index

    index = GuideIndex(sqlite3.connect(aligned["aligned_dir"] / "vector_database.sqlite"))
    waveform = build_waveform_history_index(index, aligned["artifact_dir"], device="cpu", months=6,
                                            trend_catalog_path=aligned["aligned_dir"] / "trend_catalog.csv")
    query = str(index.trend_ids[len(index.trend_ids) // 2])
    candidates = np.flatnonzero(index.datasets != index.datasets[len(index.trend_ids) // 2])
    cosine, enough = waveform.similarities(query, candidates, min_overlap=3)
    candidates, cosine = candidates[enough], cosine[enough]
    kept, score, details = waveform.combined_scores(query, candidates, cosine, weight=1.0, min_overlap=3)
    rows = waveform.candidate_rows[kept]
    rmse = np.array([details[int(row)][1] for row in rows])
    cos = np.array([details[int(row)][0] for row in rows])
    # コサインが同じなら、RMSEが小さいほどスコアが高い(線形結合の符号の確認)
    slope = np.linalg.lstsq(np.c_[cos, rmse, np.ones(len(cos))], score, rcond=None)[0]
    assert slope[0] > 0 and slope[1] < 0
    _, zero_weight, _ = waveform.combined_scores(query, candidates, cosine, weight=0.0, min_overlap=3)
    assert np.argsort(-zero_weight, kind="stable").tolist() == np.argsort(-cos, kind="stable").tolist()


def test_case1_drops_candidates_with_too_little_overlap(aligned):
    from acceleration_forecasting_v2.retrieval.search import GuideIndex
    from acceleration_forecasting_v2.retrieval.waveform_history import build_waveform_history_index

    index = GuideIndex(sqlite3.connect(aligned["aligned_dir"] / "vector_database.sqlite"))
    waveform = build_waveform_history_index(index, aligned["artifact_dir"], device="cpu", months=6,
                                            trend_catalog_path=aligned["aligned_dir"] / "trend_catalog.csv")
    query = str(index.trend_ids[0])
    candidates = np.arange(len(index.trend_ids))
    kept, _, _ = waveform.combined_scores(query, candidates, np.zeros(len(candidates)), weight=1.0, min_overlap=7)
    assert len(kept) == 0  # 窓は6か月なので7か月の重なりは無い


def test_history_trend_windows_values_match_the_window_members(aligned):
    catalog = pd.read_csv(aligned["aligned_dir"] / "trend_catalog.csv", encoding="utf-8-sig")
    windows, values = history_trend_windows(catalog, months=6, return_values=True)
    value_of = dict(zip(catalog["trend_id"].astype(str), catalog["current_acc_z_max"]))
    trend_id = next(iter(windows))
    for member, value in zip(windows[trend_id], values[trend_id]):
        assert (np.isnan(value) if member == "" else value == pytest.approx(value_of[member]))


# --- ケース2: 分散 ------------------------------------------------------------------------------

def test_variance_column_uses_measurements_up_to_the_anchor_only(aligned):
    catalog_path = aligned["artifact_dir"] / "trend_catalog.csv"
    metadata = pd.read_csv(aligned["dataset"] / "inference" / "metadata.csv", encoding="utf-8-sig").head(3)
    groups = _catalog_groups(catalog_path)
    features = split_cycle_features(metadata, groups, include_variance=True)
    assert features.shape == (3, FEATURE_DIM + 1)
    np.testing.assert_array_equal(features[:, :FEATURE_DIM], split_cycle_features(metadata, groups))
    row = metadata.iloc[0]
    dates, values = groups[str(row["dataset_id"])]
    past = values[dates <= pd.Timestamp(row["anchor_date"])]
    assert features[0, FEATURE_DIM] == pytest.approx(np.var(past), rel=1e-5)
    later = values.copy()
    later[dates > pd.Timestamp(row["anchor_date"])] += 3.0
    changed = split_cycle_features(metadata, {**groups, str(row["dataset_id"]): (dates, later)}, include_variance=True)
    np.testing.assert_array_equal(features[0], changed[0])  # 他の行は同じ区間の後の起点なので変わってよい


def test_variance_normalization_round_trip_and_log_for_skewed_columns():
    rng = np.random.default_rng(0)
    base = rng.normal(size=(500, FEATURE_DIM))
    skewed = np.c_[base, rng.lognormal(sigma=1.5, size=500)]
    normalization = fit_cycle_feature_normalization(skewed, Normalization(mean=1.5, std=0.4, count=1, source="test"))
    assert normalization["transforms"][-1] == "log1p" and len(normalization["low"]) == FEATURE_DIM + 1
    normalized = normalize_cycle_features(skewed, normalization)
    assert abs(float(np.median(normalized[:, -1]))) < 1.0
    plain = fit_cycle_feature_normalization(base, Normalization(mean=1.5, std=0.4, count=1, source="test"))
    assert "transforms" not in plain  # 8列なら従来どおり


def test_add_cycle_features_cli_with_variance(aligned):
    output = aligned["root"] / "r0_var"
    assert main(["add-cycle-features", "--source-dir", str(aligned["root"] / "r0"), "--output-dir", str(output),
                 "--trend-catalog-path", str(aligned["artifact_dir"] / "trend_catalog.csv"),
                 "--include-variance"]) == 0
    for split in ("model_train", "model_validation", "inference"):
        assert np.load(output / split / "cycle_features.npy").shape[1] == FEATURE_DIM + 1
    normalization = json.loads((output / "cycle_feature_normalization.json").read_text(encoding="utf-8"))
    assert normalization["extra_columns"] == ["cycle_variance"]

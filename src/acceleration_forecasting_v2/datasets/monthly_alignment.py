"""起点(予測の入力の最後の点)も「月の代表」にそろえた trend_catalog と検索DBを作る(2026-12-08、ユーザー決定・案A)。

従来の記録(trend)は「区間 × 計測日」ごとに1件で、1区間・1か月あたり約8件あった。過去と未来の各月の値は
月の代表(その月の1日に最も近い計測、±15日)で選ぶため、同じ月の起点どうしは正解12か月が完全に一致し、
学習データ・検索DBの約95%に同じ推移の兄弟がいた。ここでは:

1. 区間(dataset_id)ごとに、月を古い順に回して月の代表を1件ずつ決める(`monthly_representatives`)。
   規則は`datasets.history.build_history_window`と同じ: M/1 ±`search_days`日の候補のうち、距離が最小 →
   同じなら過去側 → それも同じなら早い日。同じ計測は2つの月に使わない。
2. 記録は代表だけを残し、`anchor_month`(その代表が代表する月M。2/20 が3月の代表なら3月)を付ける。
3. 正解 k=1..12 は「月 M+k の代表」(起点日より後、次の補修`cutoff_maintenance_date`より前)。
4. 忘却因子の合成値(`datasets.extension`)を、M の翌月から数えて欠測月に埋める(合成値はサイクルの全計測と
   seedだけで決まるので、延長版の`cycles.csv`・`cycle_extensions.csv`をそのまま使う)。
5. 検索DBは延長版のDBをコピーし、代表でない記録とその走行を消して、正解を置き換える。

既存の成果物は変えない(出力先は別ディレクトリ)。
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

from acceleration_forecasting_v2.common.constants import FORECAST_MONTHS
from .extension import _dumps, _loads, apply_extensions_to_catalog

SEARCH_DAYS = 15


def monthly_representatives(dates, *, search_days=SEARCH_DAYS) -> list[tuple[pd.Timestamp, pd.Timestamp]]:
    """1区間の計測日から、月ごとの代表 [(月の1日, 代表の計測日), ...](月の昇順)を返す。

    計測が±`search_days`日に無い月は含めない。同じ計測日は2つの月に使わない(古い月が先に取る)。
    """
    dates = pd.DatetimeIndex(pd.to_datetime(pd.Series(list(dates))).dt.normalize().unique()).sort_values()
    if not len(dates):
        return []
    margin = pd.Timedelta(days=int(search_days) + 1)
    months = pd.date_range((dates.min() - margin).replace(day=1), dates.max() + margin, freq="MS")
    values = dates.values
    used = np.zeros(len(dates), dtype=bool)
    out = []
    for month in months:
        offset = (values - month.to_datetime64()) / np.timedelta64(1, "D")
        candidate = (np.abs(offset) <= int(search_days)) & ~used
        if not candidate.any():
            continue
        positions = np.flatnonzero(candidate)
        # 距離 → 過去側(offset<=0 を先) → 早い日
        order = sorted(positions, key=lambda p: (abs(offset[p]), offset[p] > 0, values[p]))
        chosen = order[0]
        used[chosen] = True
        out.append((month, pd.Timestamp(values[chosen])))
    return out


def align_catalog(catalog: pd.DataFrame, *, forecast_months=FORECAST_MONTHS, search_days=SEARCH_DAYS) -> pd.DataFrame:
    """計測日ごとのtrend_catalog(合成なし)から、月の代表だけの記録を作る。

    出力は元の列 + `anchor_month`(YYYY-MM-DD、月の1日)。`future_values`・`future_mask`・`selected_dates`は
    「月 M+k の代表」で作り直す。
    """
    catalog = catalog.copy()
    catalog["dataset_id"] = catalog["dataset_id"].astype(str)
    catalog["_date"] = pd.to_datetime(catalog["measurement_date"]).dt.normalize()
    rows = []
    for dataset_id, group in catalog.groupby("dataset_id", sort=True):
        group = group.sort_values("_date", kind="mergesort").drop_duplicates("_date", keep="first")
        by_date = {date: row for date, row in zip(group["_date"], group.to_dict("records"))}
        reps = monthly_representatives(group["_date"], search_days=search_days)
        rep_of_month = {month: date for month, date in reps}
        cutoffs = pd.to_datetime(group["cutoff_maintenance_date"], errors="coerce").dropna()
        cutoff = cutoffs.iloc[0] if len(cutoffs) else None
        for month, date in reps:
            row = dict(by_date[date])
            values, mask, selected = [], [], []
            for k in range(1, int(forecast_months) + 1):
                target = rep_of_month.get(month + pd.DateOffset(months=k))
                value = None if target is None else by_date[target]["current_acc_z_max"]
                ok = (target is not None and target > date and (cutoff is None or target < cutoff)
                      and value is not None and np.isfinite(float(value)))
                values.append(float(value) if ok else None)
                mask.append(1 if ok else 0)
                selected.append(target.strftime("%Y-%m-%d") if ok else None)
            row["future_values"], row["future_mask"], row["selected_dates"] = _dumps(values), _dumps(mask), _dumps(selected)
            row["anchor_month"] = month.strftime("%Y-%m-%d")
            rows.append(row)
    out = pd.DataFrame(rows).drop(columns=["_date"])
    columns = [column for column in catalog.columns if column != "_date"] + ["anchor_month"]
    return out[columns].reset_index(drop=True)


def build_aligned_artifacts(artifact_dir, extended_dir, output_dir, *, search_days=SEARCH_DAYS) -> dict:
    """`artifact_dir`(計測日ごとのtrend_catalog.csv)と`extended_dir`(延長版のcycles/cycle_extensions/DB)から、
    月の代表にそろえた成果物を`output_dir`に作る。

    書き出すもの: trend_catalog.csv(合成値入り、`anchor_month`・`future_synthetic_mask`・`cycle_start`付き)、
    trend_catalog_real.csv(合成値なし、比較・検査用)、vector_database.sqlite、alignment_summary.json。
    waveforms.bin・autoencoder.pt・split_manifest.csvは`artifact_dir`のものをそのまま使う(prepareの--artifact-dir)。
    """
    from acceleration_forecasting_v2.retrieval.database import connect, update_trend_futures

    artifact_dir, extended_dir, output_dir = Path(artifact_dir), Path(extended_dir), Path(output_dir)
    for source in (artifact_dir, extended_dir):
        if source.resolve() == output_dir.resolve():
            raise ValueError("出力先は元の成果物と別ディレクトリにしてください。")
    output_dir.mkdir(parents=True, exist_ok=True)

    base = pd.read_csv(artifact_dir / "trend_catalog.csv", encoding="utf-8-sig")
    if "future_synthetic_mask" in base.columns:
        raise ValueError("artifact_dirのtrend_catalog.csvは合成値の無い(計測日ごとの)ものを指定してください。")
    real = align_catalog(base, search_days=search_days)
    cycles = pd.read_csv(extended_dir / "cycles.csv", encoding="utf-8-sig")
    extensions = pd.read_csv(extended_dir / "cycle_extensions.csv", encoding="utf-8-sig")
    extended = apply_extensions_to_catalog(real, cycles, extensions)
    real.to_csv(output_dir / "trend_catalog_real.csv", index=False, encoding="utf-8-sig")
    extended.to_csv(output_dir / "trend_catalog.csv", index=False, encoding="utf-8-sig")

    database_path = output_dir / "vector_database.sqlite"
    shutil.copy2(extended_dir / "vector_database.sqlite", database_path)
    connection = connect(database_path)
    try:
        before_trends = connection.execute("SELECT COUNT(*) FROM trends").fetchone()[0]
        before_records = connection.execute("SELECT COUNT(*) FROM waveform_records").fetchone()[0]
        connection.execute("CREATE TEMP TABLE keep_trends (trend_id TEXT PRIMARY KEY)")
        connection.executemany("INSERT INTO keep_trends VALUES (?)", [(str(t),) for t in extended["trend_id"]])
        connection.execute("DELETE FROM waveform_records WHERE trend_id NOT IN (SELECT trend_id FROM keep_trends)")
        connection.execute("DELETE FROM trends WHERE trend_id NOT IN (SELECT trend_id FROM keep_trends)")
        database_trends = pd.read_sql_query("SELECT trend_id, model_split FROM trends", connection)
        rows = extended.merge(database_trends[["trend_id"]], on="trend_id", how="inner")
        cycle_info = cycles.assign(dataset_id=cycles["dataset_id"].astype(str)).set_index("dataset_id")
        rows["extension_lambda"] = rows["dataset_id"].astype(str).map(cycle_info["lambda"])
        rows["extension_seed"] = rows["dataset_id"].astype(str).map(cycle_info["seed"])
        anchor_month = pd.to_datetime(rows["anchor_month"])
        available = anchor_month + pd.DateOffset(months=FORECAST_MONTHS) + pd.Timedelta(days=15)
        has_synthetic = rows["future_synthetic_mask"].map(lambda text: any(_loads(text)))
        data_end = (pd.to_datetime(rows["dataset_id"].astype(str).map(cycle_info["last_measurement_date"]))
                    + pd.Timedelta(days=15))
        later = has_synthetic & (data_end > available)
        available = available.where(~later, data_end)
        rows["guide_available_date"] = available.dt.strftime("%Y-%m-%d")
        update_trend_futures(connection, rows)
        connection.commit()
        after_trends = connection.execute("SELECT COUNT(*) FROM trends").fetchone()[0]
        after_records = connection.execute("SELECT COUNT(*) FROM waveform_records").fetchone()[0]
    finally:
        connection.close()
    vacuum = connect(database_path)
    try:
        vacuum.execute("VACUUM")
    finally:
        vacuum.close()

    anchor_dates = pd.to_datetime(real["measurement_date"])
    months = pd.to_datetime(real["anchor_month"])
    offsets = (anchor_dates - months).dt.days
    valid = real["future_mask"].map(lambda text: sum(_loads(text)))
    duplicate = real.loc[valid >= 8].duplicated(["dataset_id", "future_values"], keep=False)
    summary = {
        "artifact_dir": str(artifact_dir), "extended_dir": str(extended_dir), "output_dir": str(output_dir),
        "search_days": int(search_days),
        "catalog": {"records_before": int(len(base)), "records_after": int(len(real)),
                    "datasets": int(real["dataset_id"].nunique()),
                    "previous_calendar_month_fraction": float((anchor_dates < months).mean()),
                    "offset_days_percentiles_10_50_90": [float(x) for x in np.percentile(offsets, [10, 50, 90])],
                    "identical_future_sibling_fraction_valid8": float(duplicate.mean()) if len(duplicate) else 0.0},
        "database": {"trends_before": int(before_trends), "trends_after": int(after_trends),
                     "waveform_records_before": int(before_records), "waveform_records_after": int(after_records),
                     "guide_available_date_moved_later": int(later.sum())},
    }
    (output_dir / "alignment_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2),
                                                      encoding="utf-8")
    return summary

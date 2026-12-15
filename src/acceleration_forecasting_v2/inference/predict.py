"""DDIMサンプリングによる12か月予測。1レコードにつき`num_samples`本の系列を生成し、
中央値・p10・p90(と標準偏差)を物理値で保存する。

`acceleration_forecasting_12m/.../inference/predict.py`を出発点に、target_mode=absolute
専用(guide_baselineの加算なし、SPEC.md 1.6)・CFGなしに単純化した。
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from acceleration_forecasting_v2.common.constants import HISTORY_MONTHS, PHYSICAL_MAX, PHYSICAL_MIN
from acceleration_forecasting_v2.datasets.self_reference import build_self_target_batch
from acceleration_forecasting_v2.datasets.torch_dataset import ForecastDatasetV2
from acceleration_forecasting_v2.diffusion.process import DEFAULT_START_TIMESTEP, DiffusionProcess
from acceleration_forecasting_v2.models.reference_modulated_unet import ReferenceModulatedUNetV2
from acceleration_forecasting_v2.training.guide_mixing import from_residual, residual_clip_bounds


def load_process(checkpoint_path, device, *, use_ema=True):
    """checkpointからモデルとDiffusionProcessを復元する(validationと同じEMA重みが既定)。

    context_residual(2026-09-30実験)導入より前に学習したcheckpointはこの重みを
    持たないため、model_configの値を信用せず、実際に読み込むstate_dictのキーから
    直接自動判定する(新旧どちらのcheckpointも同じ呼び出しで正しく読み込めるように)。
    """
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    config = checkpoint["model_config"]
    state_dict = checkpoint["ema_state_dict" if use_ema else "model_state_dict"]
    context_residual_enabled = any("context_residual" in key for key in state_dict)
    model = ReferenceModulatedUNetV2(config["dropout"], context_residual_enabled=context_residual_enabled,
                                     cycle_feature_dim=config.get("cycle_feature_dim", 0),
                                     history_months=config.get("history_months", HISTORY_MONTHS),
                                     line_channels=config.get("line_channels", 0),
                                     reference_source=config.get("reference_source", "guides"),
                                     base_channels=config.get("base_channels", 64),
                                     block_counts=(config.get("blocks_per_stage", 2),) * 5,
                                     condition_dim=config.get("condition_dim", 256),
                                     attention_heads=config.get("attention_heads", 8),
                                     delta_head=config.get("delta_aux_weight", 0.0) > 0).to(device)
    model.load_state_dict(state_dict)
    model.eval()
    process = DiffusionProcess(model, config["diffusion_steps"], prediction_type=config["prediction_type"]).to(device)
    return process, config


def _expand(batch, num_samples):
    return {key: value.repeat_interleave(num_samples, dim=0) if torch.is_tensor(value) else value
            for key, value in batch.items()}


@torch.inference_mode()
def predict(dataset_dir, checkpoint_path, output_dir, *, split="inference", device=None,
            num_samples=100, sampling_steps=50, eta=0.0, initial_noise_scale=1.0,
            batch_size=8, seed=42, use_ema=True, bounds=(PHYSICAL_MIN, PHYSICAL_MAX), mixed_precision=None,
            guide_mode="retrieved", start_timestep=None):
    """指定splitの全レコードを予測し、predictions.csvとsamples.npzを書き出す。

    guide_mode="retrieved"(既定)のとき、正解(target_values)は一切読み込まない
    (include_targets=False)ため、未来の実測値が予測に混入することはない。

    guide_mode="self_target"のときは、生成モジュールの上限性能(天井)を測定するための
    診断モードになる: 検索で得られた実guideの代わりに、各レコード自身の正解(未来の値)を
    guideとして全DDIMステップに渡す(再学習はしない、既存checkpointをそのまま使う)。
    この場合のみ、正解を読み込む(include_targets=True)——通常運用のguide_mode="retrieved"
    では正解は一切読み込まれない、という既存の安全性は変わらない。

    mixed_precision: Noneならcudaのときだけbf16 autocastを使う(学習と同じ精度設定)。

    start_timestep: DDIMの最初のtimestep(Noneなら`DEFAULT_START_TIMESTEP`=958、
        `DiffusionProcess.ddim`参照)。2026-10-14以前の結果の再現には999を指定する。

    Returns:
        サマリdict(件数・設定)。
    """
    if guide_mode not in ("retrieved", "self_target"):
        raise ValueError(f"未知のguide_mode: {guide_mode!r}(retrieved/self_targetのいずれか)")
    dataset_dir, output_dir = Path(dataset_dir), Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    process, config = load_process(checkpoint_path, device, use_ema=use_ema)
    use_autocast = device.type == "cuda" if mixed_precision is None else bool(mixed_precision)
    autocast_dtype = torch.bfloat16 if use_autocast and device.type == "cuda" and torch.cuda.is_bf16_supported() else torch.float16

    include_targets = guide_mode == "self_target"
    dataset = ForecastDatasetV2(dataset_dir / split, dataset_dir, include_targets=include_targets)
    metadata = pd.read_csv(dataset_dir / split / "metadata.csv", encoding="utf-8-sig")
    if len(metadata) != len(dataset):
        raise ValueError("metadata.csv と配列のレコード数が一致しません。")
    current_values = metadata["current_acc_z_max"].to_numpy(dtype=np.float32) if include_targets else None
    normalized_clip = tuple(float(value) for value in dataset.target_norm.normalize(np.asarray(bounds, np.float32)))
    # 残差方式(training/guide_mixing.py)のcheckpointは、DDIMの出力を残差として基準線に足し戻す。
    # x0のクリップは「物理値に戻したときにboundsに収まる残差の範囲」を要素ごとに与える(absoluteの
    # クリップと同じ意味。DDIM初期ステップでのx0推定の発散を抑える、GENERATIVE_MODULE_NEXT_STEPS.md §0.3)。
    residual = config.get("residual_target") if config.get("target_mode", "absolute") == "residual" else None
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0)
    generator = torch.Generator(device=device).manual_seed(int(seed))

    all_samples = []
    for batch in loader:
        batch = {key: value.to(device) for key, value in batch.items()}
        size = batch["history_values"].shape[0]
        if include_targets:
            positions = batch["index"].cpu().numpy()
            batch = build_self_target_batch(dataset, batch, current_values[positions])
        expanded = _expand(batch, num_samples)
        if residual is not None:
            normalized_clip = residual_clip_bounds(expanded, residual, bounds, condition_norm=dataset.condition_norm)
        with torch.autocast(device_type=device.type, dtype=autocast_dtype, enabled=use_autocast):
            normalized = process.ddim(
                expanded, shape=(size * num_samples, 12), sampling_steps=sampling_steps,
                eta=eta, normalized_clip=normalized_clip, generator=generator, initial_noise_scale=initial_noise_scale,
                start_timestep=start_timestep,
            )
        if residual is not None:
            values = from_residual(normalized, expanded, residual, condition_norm=dataset.condition_norm)
            physical = np.clip(values.cpu().numpy(), float(bounds[0]), float(bounds[1]))
        else:
            physical = dataset.physical_prediction(normalized.float().cpu().numpy(), bounds=bounds)
        all_samples.append(physical.reshape(size, num_samples, 12))
    samples = np.concatenate(all_samples, axis=0)

    median = np.median(samples, axis=1)
    p10, p90 = np.percentile(samples, [10, 90], axis=1)
    std = samples.std(axis=1)
    rows = []
    for index in range(len(samples)):
        for month in range(12):
            rows.append({
                "trend_id": metadata.iloc[index]["trend_id"], "dataset_id": metadata.iloc[index].get("dataset_id", ""),
                "month_index": month + 1, "prediction_median": float(median[index, month]),
                "prediction_p10": float(p10[index, month]), "prediction_p90": float(p90[index, month]),
                "prediction_std": float(std[index, month]),
            })
    pd.DataFrame(rows).to_csv(output_dir / "predictions.csv", index=False, encoding="utf-8-sig")
    # 文字列はobject型ではなく固定長のU型で保存する(allow_pickle=Falseで読めるように)。
    np.savez_compressed(output_dir / "samples.npz", trend_ids=metadata["trend_id"].astype(str).to_numpy().astype("U"),
                        samples=samples.astype(np.float32))
    summary = {
        "split": split, "record_count": int(len(samples)), "num_samples": int(num_samples),
        "sampling_steps": int(sampling_steps), "eta": float(eta), "seed": int(seed), "batch_size": int(batch_size),
        "start_timestep": int(min(DEFAULT_START_TIMESTEP, process.steps - 1) if start_timestep is None else start_timestep),
        "prediction_type": config["prediction_type"], "bounds": [float(bounds[0]), float(bounds[1])],
        "checkpoint": str(checkpoint_path), "use_ema": bool(use_ema), "mixed_precision": bool(use_autocast),
        "guide_mode": guide_mode, "target_mode": config.get("target_mode", "absolute"),
    }
    (output_dir / "prediction_run.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary


def _same_weights(path_a, path_b) -> bool:
    """2つのcheckpointが、予測に使う重み(EMA)とモデル設定まで完全に同じか(全テンソルで`torch.equal`)。"""
    a = torch.load(path_a, map_location="cpu", weights_only=False)
    b = torch.load(path_b, map_location="cpu", weights_only=False)
    if a["model_config"] != b["model_config"]:
        return False
    state_a, state_b = a["ema_state_dict"], b["ema_state_dict"]
    return list(state_a) == list(state_b) and all(torch.equal(state_a[key], state_b[key]) for key in state_a)


def reuse_prediction(reuse_dir, checkpoint_path, output_dir, *, split="inference", device=None, num_samples=100,
                     sampling_steps=50, eta=0.0, batch_size=8, seed=42, use_ema=True,
                     bounds=(PHYSICAL_MIN, PHYSICAL_MAX), guide_mode="retrieved", start_timestep=None,
                     dataset_size=None):
    """別checkpointで作った予測(`reuse_dir`)が、`checkpoint_path`でも完全に同じになるときだけ、そのままコピーする。

    条件(全て満たすときだけコピー。満たさなければNoneを返し、呼び出し側が通常の`predict`を実行する):
    - `reuse_dir/prediction_run.json`の設定(split・サンプル数・ステップ数・eta・seed・batch_size・start_timestep・
      bounds・use_ema・guide_mode・混合精度・件数)が今回の指定と一致する(start_timestepは明示が必要)。
    - 元のcheckpointと`checkpoint_path`のEMA重み・モデル設定が全テンソルで一致する(`_same_weights`)。
    コピーするのは`samples.npz`と`predictions.csv`(バイト単位)。`prediction_run.json`は`predict`と同じ
    書き方で、`checkpoint`だけ`checkpoint_path`にして書く。戻り値は`predict`のサマリdictと同じ。
    """
    reuse_dir, output_dir = Path(reuse_dir), Path(output_dir)
    run_path = reuse_dir / "prediction_run.json"
    if start_timestep is None or not all((reuse_dir / name).is_file()
                                         for name in ("samples.npz", "predictions.csv", "prediction_run.json")):
        return None
    summary = json.loads(run_path.read_text(encoding="utf-8"))
    resolved_device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    expected = {"split": split, "num_samples": int(num_samples), "sampling_steps": int(sampling_steps),
                "eta": float(eta), "seed": int(seed), "batch_size": int(batch_size),
                "start_timestep": int(start_timestep), "bounds": [float(bounds[0]), float(bounds[1])],
                "use_ema": bool(use_ema), "mixed_precision": resolved_device.type == "cuda",
                "guide_mode": guide_mode}
    if dataset_size is not None:
        expected["record_count"] = int(dataset_size)
    if any(summary.get(key) != value for key, value in expected.items()):
        return None
    if not _same_weights(summary["checkpoint"], checkpoint_path):
        return None
    output_dir.mkdir(parents=True, exist_ok=True)
    for name in ("predictions.csv", "samples.npz"):
        (output_dir / name).write_bytes((reuse_dir / name).read_bytes())
    summary["checkpoint"] = str(checkpoint_path)
    (output_dir / "prediction_run.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary

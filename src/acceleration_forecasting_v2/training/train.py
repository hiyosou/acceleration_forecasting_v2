"""学習ループ。`acceleration_forecasting_12m/.../training/train.py`を出発点に、
SPEC.md 1.1/1.5/1.6の決定に合わせて次の点を変更した。

- モデルはRMA(`ReferenceModulatedUNetV2`)のみ。attention_type等の分岐と、
  アーキテクチャ引数の露出(base_channels等)を削除した(SPEC 1.3: 固定)。
- 損失はセグメント単位重み付き(`SegmentWeightedMaskedLoss`)。**学習lossだけでなく
  validation lossにも同じ重みを適用する**(early stopping/best checkpoint選定の
  基準が、anchor数の多いセグメントに偏らないようにするため。SPEC 1.1)。
- Min-SNR・classifier-free guidance関連を削除(SPEC 1.5/1.6)。
- prediction_typeは"epsilon"/"v_prediction"を切り替えて2回学習を回す
  (SPEC 1.5: 1回の学習=1つのprediction_type)。
"""

from __future__ import annotations

import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from acceleration_forecasting_v2.common.constants import HISTORY_MONTHS
from acceleration_forecasting_v2.datasets.self_reference import build_self_target_batch
from acceleration_forecasting_v2.datasets.torch_dataset import ForecastDatasetV2
from acceleration_forecasting_v2.diffusion.process import DiffusionProcess
from acceleration_forecasting_v2.datasets.cycle_features import FEATURE_DIM, NORMALIZATION_FILE
from acceleration_forecasting_v2.models.reference_modulated_unet import ReferenceModulatedUNetV2
from .ema import EMA
from .guide_mixing import fit_residual_target, mix_guide_batch, sample_lambdas, to_residual
from .loss import SegmentWeightedMaskedLoss

TARGET_MODES = ("absolute", "residual")


def _device(value):
    return torch.device(value or ("cuda" if torch.cuda.is_available() else "cpu"))


def _move(batch, device):
    return {key: value.to(device) if torch.is_tensor(value) else value for key, value in batch.items()}


def _learning_rate_factor(epoch, epochs, warmup=5, minimum_ratio=0.01):
    if epoch < warmup:
        return (epoch + 1) / max(warmup, 1)
    progress = (epoch - warmup) / max(epochs - warmup - 1, 1)
    return minimum_ratio + (1 - minimum_ratio) * 0.5 * (1 + math.cos(math.pi * progress))


def dataset_build_id(dataset_dir) -> str:
    """データセットの同一性を判定するID(resume時に別データでの再開を検出するため)。

    正規化統計2ファイルの中身と、各splitのレコード数から算出する。
    """
    dataset_dir = Path(dataset_dir)
    digest = hashlib.sha256()
    for name in ("condition_normalization.json", "target_normalization.json"):
        digest.update((dataset_dir / name).read_bytes())
    for split in ("model_train", "model_validation"):
        digest.update(str(len(ForecastDatasetV2(dataset_dir / split, dataset_dir))).encode())
    # サイクル特徴(datasets.cycle_features)があるデータセットだけ、その統計をIDに含める(無いものは従来のID)。
    if (dataset_dir / NORMALIZATION_FILE).is_file():
        digest.update((dataset_dir / NORMALIZATION_FILE).read_bytes())
    return digest.hexdigest()


@torch.inference_mode()
def validation_loss(process, loader, device, seed=42, prepare=None, compute_real_loss=True):
    """検証セット全体でのsegment_weight付き平均損失(と、参考のレコード単位単純平均)を返す。

    バッチに`target_synthetic_mask`(忘却因子で延長した正解の印、`datasets.extension`)があるときは、
    同じノイズ・タイムステップで合成の月を除いた「実測の月だけの損失」(`real_loss`)も返す
    (実測の月が1つも無いレコードは除く)。early stoppingには使わない参考値。

    バッチごとに重み付き平均を取って平均する方式ではなく、検証セット全体の
    Σ(w·loss)/Σw を計算する(バッチ構成に結果が依存しないようにするため)。

    prepare: 指定時は各バッチに`prepare(batch, generator)`を適用してから損失を計算する
        (混合guide・残差方式。`generator`はnoise/timestepsとは別の、固定seedの乱数)。
    compute_real_loss: Falseのときは「実測の月だけの損失」(参考値)を計算しない(モデルの通過が1回減る。
        返す`loss`・`record_loss`は変わらない。2つ目の検証split(`secondary_validation_split`)用)。
    """
    process.model.eval()
    generator = torch.Generator(device=device).manual_seed(seed)
    prepare_generator = torch.Generator(device=device).manual_seed(seed + 1)
    weighted_sum, weight_sum, record_sum, count = 0.0, 0.0, 0.0, 0
    real_sum, real_weight = 0.0, 0.0
    for batch in loader:
        batch = _move(batch, device)
        if prepare is not None:
            batch = prepare(batch, prepare_generator)
        size = batch["target"].shape[0]
        timesteps = torch.randint(0, process.steps, (size,), device=device, generator=generator)
        noise = torch.randn(batch["target"].shape, device=device, generator=generator)
        per_record = process.per_record_loss(batch, noise=noise, timesteps=timesteps)
        weights = batch["segment_weight"]
        weighted_sum += float((weights * per_record).sum())
        weight_sum += float(weights.sum())
        record_sum += float(per_record.sum())
        count += size
        if compute_real_loss and "target_synthetic_mask" in batch:
            real_mask = batch["target_mask"] * (1 - batch["target_synthetic_mask"])
            real_record = process.per_record_loss({**batch, "target_mask": real_mask}, noise=noise, timesteps=timesteps)
            real_weights = weights * (real_mask.sum(dim=1) > 0)
            real_sum += float((real_weights * real_record).sum())
            real_weight += float(real_weights.sum())
    if weight_sum <= 0:
        raise ValueError("検証セットの重みの合計が0です。")
    result = {"loss": weighted_sum / weight_sum, "record_loss": record_sum / max(count, 1)}
    if real_weight > 0:
        result["real_loss"] = real_sum / real_weight
    return result


def _parameter_groups(model, weight_decay, decay_norm_bias=True):
    """AdamWに渡すパラメータ。decay_norm_bias=Falseなら、1次元以下(bias・正規化層の係数)はweight decayを0にする。"""
    if decay_norm_bias:
        return list(model.parameters())
    return [
        {"params": [p for p in model.parameters() if p.ndim > 1], "weight_decay": weight_decay},
        {"params": [p for p in model.parameters() if p.ndim <= 1], "weight_decay": 0.0},
    ]


def _weight_norm(model):
    """2次元以上の重みのL2ノルム(weight decayが効いているかの確認用)。"""
    with torch.no_grad():
        return float(sum(p.detach().float().square().sum() for p in model.parameters() if p.ndim > 1).sqrt())


def train(dataset_dir, output_dir, *, device=None, epochs=200, batch_size=128,
          accumulation_steps=2, learning_rate=1e-4, weight_decay=1e-4,
          dropout=0.1, patience=20, min_delta=1e-4, ema_decay=0.999,
          seed=42, resume=True, progress=True, prediction_type="epsilon",
          diffusion_steps=1000, self_target_loss_weight=0.0, guide_mix_probability_zero=None,
          target_mode="absolute", cycle_features=False, secondary_validation_split=None,
          slope_loss_weight=0.0, synthetic_month_weight=1.0, line_channels=0, reference_source="guides",
          base_channels=64, delta_aux_weight=0.0, decay_norm_bias=True,
          blocks_per_stage=2, condition_dim=256, attention_heads=8):
    """RMAを学習する。dataset_dirは`write_dataset`が書き出したディレクトリ。

    line_channels / reference_source / base_channels / delta_aux_weight: モデル構造の比較(2026-11)。
        line_channels=4: D4の直線を12か月に延ばしたチャンネルをノイズ入力に並べる(--cycle-features が必要)。
        reference_source: "guides"(既定)/"condition_tokens"(履歴とD4の直線をトークンにしたattention)/"none"(attentionなし)。
        base_channels: U-Netの基本チャンネル数(既定64)。delta_aux_weight>0: 条件エンコーダから変化量Δを予測する補助損失の重み。
        すべて既定値のときは従来と同一で、model_configにキーも足さない。

    blocks_per_stage / condition_dim / attention_heads: モデルの大きさ(2026-12)。U-Netの5つの段それぞれのブロック数、
        条件ベクトルの次元、attentionのヘッド数(1ヘッド8次元)。既定値なら従来と同一で、model_configにキーも足さない。

    decay_norm_bias: Falseにすると、weight decayを2次元以上の重みだけにかけ、biasと正規化層の係数(1次元以下)には
        かけない。True(既定)なら従来どおり全パラメータにかける。

    synthetic_month_weight: 学習損失での、忘却因子Dで延長した合成月(`target_synthetic_mask`)の月ごとの重み
        (2026-11、実測月の精度を上げる試み)。1.0(既定)なら従来と同一。検証損失・best選定は常に従来どおり
        (合成月も同じ重み)なので、他の実験と比較できる。epsilon・absolute専用。

    secondary_validation_split: 指定すると、そのsplit(例: `model_validation_flatcut`)の検証損失も毎エポック測り、
        主の検証(model_validation)とは別にbest・stale・checkpointを持つ(`best_model_secondary.pt`)。
        各系列は自分のpatienceに達した時点で更新をやめ(単独で学習した場合のbestと同じになる)、
        学習は両方がpatienceに達したときに止める。未指定なら従来の動作と同一。

    slope_loss_weight: 0より大きいと、εのMSEに「変化量・傾きの補助項」(`DiffusionProcess.per_record_loss_with_slope`、
        予測から作った正解の推定の最後の有効3か月の平均と、隣り合う有効な月の差の二乗誤差)をこの重みで加える
        (2026-11、案A)。validation_loss・best選定には含めない(εのMSEだけ)。epsilon専用で、混合guide・残差方式・
        self_target_loss_weightとは併用できない。未指定(0.0)なら従来の動作と同一。
        training_historyの`train_slope_loss`は補助項そのもの(重みを掛ける前)の重みつき平均。

    guide_mix_probability_zero: Noneでなければ、各学習サンプルのguideを
        `λ·正解 + (1−λ)·実guide`に置き換える(確率この値でλ=0、それ以外はλ~U(0,1)。
        `training/guide_mixing.py`、2026-10-16 手順2)。validation_lossも固定seedで同じ分布の
        λを引いて計算し(best選定に使う)、参考としてλ=0だけの損失も記録する。
    cycle_features: Trueのとき、データセットの`cycle_features.npy`(忘却因子Dの要約8個)を条件入力に足す
        (`cycle_feature_dim=8`、model_configに保存)。データセットに無ければエラー。
    target_mode: "absolute"(既定、実測値を生成)/"residual"(`正解 − 基準線`を生成。基準線は
        current + guideの変化量の平均。残差の正規化統計はmodel_train(λ=0)からfitして
        model_configに保存し、`predict`が物理値に戻すときに使う)。

    self_target_loss_weight: 0より大きい場合、通常の損失(実際の検索結果によるguide)に
        加えて、同じバッチ・同じノイズ・同じタイムステップで、guideを自分自身の正解に
        差し替えた場合の損失(self_target loss)も計算し、この重みで加算する
        (`datasets.self_reference.build_self_target_batch`)。「生成モジュールが実際の
        検索結果ではguideの中身をほとんど活用していない」という診断結果を受け、
        強く有用なguideシナリオへの反復的な触れ合いを補助的に与える実験用パラメータ。
        既定の0.0では既存動作と完全にbit-identical(検証済み)。validation_lossには
        含めない(early stopping・best checkpoint選定の基準は常に実データでの
        denoising品質のみとし、このパラメータの有無に関わらず比較可能な状態を保つ)。
    """
    if prediction_type not in {"epsilon", "v_prediction"}:
        raise ValueError("prediction_type must be epsilon or v_prediction (SPEC.md 1.5)")
    if int(diffusion_steps) <= 0:
        raise ValueError("diffusion_steps must be positive")
    if float(self_target_loss_weight) < 0:
        raise ValueError("self_target_loss_weight must be non-negative")
    if target_mode not in TARGET_MODES:
        raise ValueError(f"target_mode must be one of {TARGET_MODES}")
    mixing = guide_mix_probability_zero is not None
    if mixing and not 0.0 <= float(guide_mix_probability_zero) <= 1.0:
        raise ValueError("guide_mix_probability_zero must be between 0 and 1")
    if (mixing or target_mode != "absolute") and float(self_target_loss_weight) > 0:
        raise ValueError("self_target_loss_weightは混合guide・残差方式と併用できません")
    if float(slope_loss_weight) < 0:
        raise ValueError("slope_loss_weight must be non-negative")
    if float(slope_loss_weight) > 0 and (mixing or target_mode != "absolute" or float(self_target_loss_weight) > 0
                                         or prediction_type != "epsilon"):
        raise ValueError("slope_loss_weightはepsilon予測のabsoluteで、混合guide・self_target_loss_weightなしのときだけ使えます")
    torch.manual_seed(seed)
    dataset_dir, output_dir = Path(dataset_dir).resolve(), Path(output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    build_id = dataset_build_id(dataset_dir)
    train_data = ForecastDatasetV2(dataset_dir / "model_train", dataset_dir)
    valid_data = ForecastDatasetV2(dataset_dir / "model_validation", dataset_dir)
    secondary = secondary_validation_split is not None
    if secondary:
        secondary_data = ForecastDatasetV2(dataset_dir / str(secondary_validation_split), dataset_dir)
        # DataLoaderはイテレータを作るたびに(generator未指定だと)グローバル乱数を1回消費する。専用のgeneratorを持たせ、
        # 副の検証があっても学習側の乱数の並びを変えない(主のモデルが単独学習と同一になる)。
        secondary_loader = DataLoader(secondary_data, batch_size=batch_size, shuffle=False, num_workers=0,
                                      generator=torch.Generator().manual_seed(seed))
    generator = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(train_data, batch_size=batch_size, shuffle=True, generator=generator, num_workers=0)
    valid_loader = DataLoader(valid_data, batch_size=batch_size, shuffle=False, num_workers=0)
    device = _device(device)
    self_target_loss_weight = float(self_target_loss_weight)
    slope_loss_weight = float(slope_loss_weight)
    current_values = None
    if self_target_loss_weight > 0:
        # model_train/metadata.csvの行順は配列(.npy)の行順と一致する(datasets/build.pyで
        # 確認済み)ため、batch["index"]でそのまま引ける。CPU側のnumpy配列のまま保持する
        # (build_self_target_batch内部のnp.asarrayがGPUテンソルを受け付けないため、
        # inference/self_guide_diagnostics.pyと同じ呼び出し方に合わせる)。
        train_metadata = pd.read_csv(dataset_dir / "model_train" / "metadata.csv", encoding="utf-8-sig")
        current_values = train_metadata["current_acc_z_max"].to_numpy(dtype=np.float32)

    model_config = {"dropout": float(dropout), "forecast_months": 12, "target_mode": target_mode,
                    "prediction_type": prediction_type, "diffusion_steps": int(diffusion_steps),
                    "self_target_loss_weight": self_target_loss_weight}
    if slope_loss_weight > 0:
        model_config["slope_loss_weight"] = slope_loss_weight
    synthetic_month_weight = float(synthetic_month_weight)
    if not 0.0 <= synthetic_month_weight <= 1.0:
        raise ValueError("synthetic_month_weight must be in [0, 1]")
    if synthetic_month_weight != 1.0:
        if mixing or target_mode != "absolute" or self_target_loss_weight > 0:
            raise ValueError("synthetic_month_weightは混合guide・残差方式・self_target_loss_weightとは併用できません")
        model_config["synthetic_month_weight"] = synthetic_month_weight
    cycle_feature_dim = FEATURE_DIM if cycle_features else 0
    if cycle_features:
        if train_data.cycle_features is None or valid_data.cycle_features is None:
            raise ValueError("--cycle-features にはデータセットの cycle_features.npy が必要です。")
        # 列数はデータから決める(D4の8個。追加特徴を足した検証では8より大きい)。
        cycle_feature_dim = int(train_data.cycle_features.shape[1])
        model_config["cycle_feature_dim"] = cycle_feature_dim
    line_channels, base_channels, delta_aux_weight = int(line_channels), int(base_channels), float(delta_aux_weight)
    if line_channels and not cycle_features:
        raise ValueError("line_channels には --cycle-features が必要です。")
    if reference_source == "condition_tokens" and not cycle_features:
        raise ValueError("reference_source=condition_tokens には --cycle-features が必要です。")
    if delta_aux_weight < 0:
        raise ValueError("delta_aux_weight must be non-negative")
    if (line_channels or reference_source != "guides" or delta_aux_weight > 0) and (
            mixing or target_mode != "absolute" or self_target_loss_weight > 0):
        raise ValueError("構造の変更は混合guide・残差方式・self_target_loss_weightとは併用できません")
    if line_channels:
        model_config["line_channels"] = line_channels
    if reference_source != "guides":
        model_config["reference_source"] = reference_source
    if base_channels != 64:
        model_config["base_channels"] = base_channels
    blocks_per_stage, condition_dim, attention_heads = int(blocks_per_stage), int(condition_dim), int(attention_heads)
    if attention_heads <= 0:
        raise ValueError("attention_heads must be positive")
    if blocks_per_stage != 2:
        model_config["blocks_per_stage"] = blocks_per_stage
    if condition_dim != 256:
        model_config["condition_dim"] = condition_dim
    if attention_heads != 8:
        model_config["attention_heads"] = attention_heads
    if delta_aux_weight > 0:
        model_config["delta_aux_weight"] = delta_aux_weight
    # 履歴の長さはデータセットの配列の形から決める(拡張ウィンドウの18か月など、2026-11)。
    history_months = int(train_data.arrays["history_values"].shape[1])
    if int(valid_data.arrays["history_values"].shape[1]) != history_months:
        raise ValueError("model_train と model_validation の履歴の長さが違います。")
    if history_months != HISTORY_MONTHS:
        model_config["history_months"] = history_months
    # 新しい設定は既定値のときはキー自体を足さない(既存checkpointのresume時の構成チェックと互換)。
    norms = {"condition_norm": train_data.condition_norm, "target_norm": train_data.target_norm}
    residual = None
    if mixing:
        model_config["guide_mix_probability_zero"] = float(guide_mix_probability_zero)
    if target_mode == "residual":
        residual = fit_residual_target(
            DataLoader(train_data, batch_size=batch_size, shuffle=False, num_workers=0), device=device, **norms
        )
        model_config["residual_target"] = residual

    def prepare(batch, lambda_generator, *, lambda_zero=False):
        if mixing and not lambda_zero:
            lam = sample_lambdas(batch["target"].shape[0], generator=lambda_generator,
                                 p_zero=float(guide_mix_probability_zero))
            batch = mix_guide_batch(batch, lam, **norms)
        if residual is not None:
            batch = to_residual(batch, residual, **norms)
        return batch

    use_prepare = mixing or residual is not None
    model = ReferenceModulatedUNetV2(dropout, history_months=history_months, cycle_feature_dim=cycle_feature_dim,
                                     line_channels=line_channels, reference_source=reference_source,
                                     base_channels=base_channels, block_counts=(blocks_per_stage,) * 5,
                                     condition_dim=condition_dim, attention_heads=attention_heads,
                                     delta_head=delta_aux_weight > 0).to(device)
    process = DiffusionProcess(model, diffusion_steps, prediction_type=prediction_type).to(device)
    ema = EMA(model, ema_decay)
    optimizer = torch.optim.AdamW(_parameter_groups(model, weight_decay, decay_norm_bias),
                                  lr=learning_rate, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda epoch: _learning_rate_factor(epoch, epochs))
    loss_fn = SegmentWeightedMaskedLoss()
    use_cuda = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_cuda)
    autocast_dtype = torch.bfloat16 if use_cuda and torch.cuda.is_bf16_supported() else torch.float16

    start_epoch, best, stale, history = 0, float("inf"), 0, []
    best_epoch = 0
    best2, stale2, best2_epoch = float("inf"), 0, 0
    last_path = output_dir / "last_model.pt"
    if resume and last_path.is_file():
        checkpoint = torch.load(last_path, map_location=device, weights_only=False)
        if checkpoint.get("dataset_build_id") != build_id or checkpoint.get("model_config") != model_config:
            raise ValueError("Checkpoint dataset/model configuration does not match")
        model.load_state_dict(checkpoint["model_state_dict"])
        ema.load_state_dict(checkpoint["ema_state_dict"])
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
        start_epoch = int(checkpoint["epoch"]) + 1
        best = float(checkpoint["best_validation_loss"])
        stale = int(checkpoint.get("stale_epochs", 0))
        if secondary:
            if "secondary_best_validation_loss" not in checkpoint:
                raise ValueError("Checkpoint has no secondary validation state")
            best_epoch = int(checkpoint["best_epoch"])
            best2 = float(checkpoint["secondary_best_validation_loss"])
            stale2 = int(checkpoint["secondary_stale_epochs"])
            best2_epoch = int(checkpoint["secondary_best_epoch"])
        if (output_dir / "training_history.csv").is_file():
            history = pd.read_csv(output_dir / "training_history.csv").to_dict("records")

    epoch_range = range(start_epoch, epochs)
    if progress:
        from tqdm import tqdm
        epoch_range = tqdm(epoch_range, desc="学習epoch", unit="epoch")
    started = time.perf_counter()
    # λの乱数はnoise/timestepsとは別系列にする(混合なしの既定動作の乱数消費を変えないため)。
    lambda_generator = torch.Generator(device=device).manual_seed(seed + 2)
    for epoch in epoch_range:
        model.train()
        optimizer.zero_grad(set_to_none=True)
        weighted_sum, weight_sum, batches = 0.0, 0.0, 0
        slope_sum = 0.0
        for batch_index, batch in enumerate(train_loader):
            batch = _move(batch, device)
            if use_prepare:
                batch = prepare(batch, lambda_generator)
            # noise/timestepsをここで明示的に事前サンプリングし、self_target_loss_weight>0の
            # ときはreal/self_target両方のper_record_loss呼び出しに同じ値を渡す(noisyが
            # 完全に同一になり、2つの損失の差がguideの中身だけに起因する低分散な対比較に
            # なる)。weight==0.0のときはper_record_loss内部で同じ2回の呼び出し
            # (torch.randint→torch.randn_like)が行われていたのと全く同じ乱数消費順序に
            # なるため、既定動作は完全にbit-identical。
            batch_size = batch["target"].shape[0]
            timesteps = torch.randint(0, process.steps, (batch_size,), device=device)
            noise = torch.randn_like(batch["target"])
            with torch.autocast(device_type=device.type, dtype=autocast_dtype, enabled=use_cuda):
                if slope_loss_weight > 0:
                    per_record, slope_term = process.per_record_loss_with_slope(
                        batch, noise=noise, timesteps=timesteps, synthetic_weight=synthetic_month_weight)
                    per_record = per_record + slope_loss_weight * slope_term
                else:
                    per_record = process.per_record_loss(
                        batch, noise=noise, timesteps=timesteps, synthetic_weight=synthetic_month_weight)
                if delta_aux_weight > 0:
                    aux = (model.predict_delta(batch).float() - batch["delta_target"]).square() * batch["delta_mask"]
                    per_record = per_record + delta_aux_weight * aux
                if self_target_loss_weight > 0:
                    positions = batch["index"].cpu().numpy()
                    self_target_batch = build_self_target_batch(train_data, batch, current_values[positions])
                    self_target_per_record = process.per_record_loss(
                        self_target_batch, noise=noise, timesteps=timesteps
                    )
                    per_record = per_record + self_target_loss_weight * self_target_per_record
                loss = loss_fn.batch_loss(per_record, batch["segment_weight"]) / accumulation_steps
            scaler.scale(loss).backward()
            if (batch_index + 1) % accumulation_steps == 0 or batch_index + 1 == len(train_loader):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                ema.update(model)
            weights = batch["segment_weight"]
            if slope_loss_weight > 0:
                slope_sum += float((weights * slope_term.detach().float()).sum())
            weighted_sum += float((weights * per_record.detach().float()).sum())
            weight_sum += float(weights.sum())
            batches += 1
        train_loss = weighted_sum / max(weight_sum, 1e-12)

        validation_process = DiffusionProcess(ema.model, diffusion_steps, prediction_type=prediction_type).to(device)
        validation = validation_loss(validation_process, valid_loader, device, seed,
                                     prepare=prepare if use_prepare else None)
        if secondary:
            # patienceに達した系列は更新をやめる(単独で学習したときのbestと同じにするため)。
            improved = stale < patience and validation["loss"] < best - min_delta
        else:
            improved = validation["loss"] < best - min_delta
        if improved:
            best, stale, best_epoch = validation["loss"], 0, epoch + 1
        elif not secondary or stale < patience:
            stale += 1
        if secondary:
            validation2 = validation_loss(validation_process, secondary_loader, device, seed, compute_real_loss=False)
            improved2 = stale2 < patience and validation2["loss"] < best2 - min_delta
            if improved2:
                best2, stale2, best2_epoch = validation2["loss"], 0, epoch + 1
            elif stale2 < patience:
                stale2 += 1
        history.append({
            "epoch": epoch + 1, "train_loss": train_loss, "validation_loss": validation["loss"],
            "validation_record_loss": validation["record_loss"], "best_validation_loss": best,
            "learning_rate": optimizer.param_groups[0]["lr"], "elapsed_seconds": time.perf_counter() - started,
            "weight_norm": _weight_norm(model),
        })
        if "real_loss" in validation:
            history[-1]["validation_loss_real_months"] = validation["real_loss"]
        if slope_loss_weight > 0:
            history[-1]["train_slope_loss"] = slope_sum / max(weight_sum, 1e-12)
        if secondary:
            history[-1]["validation_loss_secondary"] = validation2["loss"]
            history[-1]["best_validation_loss_secondary"] = best2
        if mixing:
            history[-1]["validation_loss_lambda0"] = validation_loss(
                validation_process, valid_loader, device, seed,
                prepare=lambda batch, generator: prepare(batch, generator, lambda_zero=True),
            )["loss"]
        pd.DataFrame(history).to_csv(output_dir / "training_history.csv", index=False, encoding="utf-8-sig")
        checkpoint = {
            "epoch": epoch, "model_state_dict": model.state_dict(), "ema_state_dict": ema.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(), "scheduler_state_dict": scheduler.state_dict(),
            "best_validation_loss": best, "stale_epochs": stale, "dataset_build_id": build_id,
            "model_config": model_config, "seed": seed,
        }
        if secondary:
            checkpoint.update({"best_epoch": best_epoch, "secondary_best_validation_loss": best2,
                               "secondary_stale_epochs": stale2, "secondary_best_epoch": best2_epoch})
        torch.save(checkpoint, last_path)
        if improved:
            torch.save(checkpoint, output_dir / "best_model.pt")
        if secondary and improved2:
            torch.save(checkpoint, output_dir / "best_model_secondary.pt")
        scheduler.step()
        if progress:
            epoch_range.set_postfix(train=f"{train_loss:.5f}", valid=f"{validation['loss']:.5f}", best=f"{best:.5f}")
        if stale >= patience and (not secondary or stale2 >= patience):
            break

    resolved = {
        "dataset_dir": str(dataset_dir), "dataset_build_id": build_id, "device": str(device),
        "epochs_completed": len(history), "best_validation_loss": best, "model_config": model_config,
        "parameter_count": sum(parameter.numel() for parameter in model.parameters()), "seed": int(seed),
        "training_elapsed_seconds": time.perf_counter() - started,
        "optimizer": {"learning_rate": float(learning_rate), "weight_decay": float(weight_decay),
                      "decay_norm_bias": bool(decay_norm_bias)},
    }
    if secondary:
        resolved["best_epoch"] = best_epoch
        resolved["secondary_validation"] = {"split": str(secondary_validation_split), "best_validation_loss": best2,
                                            "best_epoch": best2_epoch}
    (output_dir / "resolved_config.json").write_text(json.dumps(resolved, ensure_ascii=False, indent=2), encoding="utf-8")
    return resolved

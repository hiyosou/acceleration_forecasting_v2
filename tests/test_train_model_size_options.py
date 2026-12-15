"""モデルの大きさ(ブロック数・条件ベクトル・ヘッド数)の指定(2026-12)のテスト。"""

import json

import numpy as np
import pytest

from acceleration_forecasting_v2.cli import main
from acceleration_forecasting_v2.inference.predict import load_process
from test_training import _write_small_dataset

NEW_KEYS = {"blocks_per_stage", "condition_dim", "attention_heads"}


def _train(tmp_path, dataset_dir, name, *extra):
    output = tmp_path / name
    main(["train", "--dataset-dir", str(dataset_dir), "--output-dir", str(output), "--epochs", "1",
          "--batch-size", "16", "--device", "cpu", "--no-progress", *extra])
    return output, json.loads((output / "resolved_config.json").read_text(encoding="utf-8"))


def test_default_model_config_has_no_size_keys(tmp_path):
    output, resolved = _train(tmp_path, _write_small_dataset(tmp_path), "default")
    assert not NEW_KEYS & set(resolved["model_config"])
    process, _ = load_process(output / "best_model.pt", "cpu")
    assert process.model.block_counts == (2,) * 5
    assert process.model.condition_dim == 256 and process.model.attention_heads == 8


def test_size_options_survive_checkpoint_and_predict(tmp_path):
    dataset_dir = _write_small_dataset(tmp_path)
    output, resolved = _train(tmp_path, dataset_dir, "sized", "--base-channels", "32", "--blocks-per-stage", "1",
                              "--condition-dim", "128", "--attention-heads", "4")
    assert {key: resolved["model_config"][key] for key in NEW_KEYS} == {
        "blocks_per_stage": 1, "condition_dim": 128, "attention_heads": 4}
    process, _ = load_process(output / "best_model.pt", "cpu")
    model = process.model
    assert (model.base_channels, model.block_counts, model.condition_dim, model.attention_heads) == (32, (1,) * 5, 128, 4)
    assert sum(p.numel() for p in model.parameters()) == resolved["parameter_count"]
    main(["predict", "--dataset-dir", str(dataset_dir), "--checkpoint", str(output / "best_model.pt"),
          "--output-dir", str(tmp_path / "pred"), "--split", "model_validation", "--num-samples", "2",
          "--sampling-steps", "2", "--device", "cpu"])
    assert np.isfinite(np.load(tmp_path / "pred" / "samples.npz")["samples"]).all()


def test_invalid_heads_rejected(tmp_path):
    with pytest.raises(ValueError, match="attention_heads"):
        _train(tmp_path, _write_small_dataset(tmp_path), "bad", "--attention-heads", "0")

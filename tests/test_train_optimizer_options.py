"""学習率・dropout・weight decayの指定(2026-12 ハイパーパラメータの検証)のテスト。"""

import json

import pandas as pd
import pytest
from torch import nn

from acceleration_forecasting_v2.cli import main
from acceleration_forecasting_v2.training.train import _parameter_groups
from test_training import _write_small_dataset


def _run(tmp_path, dataset_dir, name, *extra):
    output = tmp_path / name
    main(["train", "--dataset-dir", str(dataset_dir), "--output-dir", str(output), "--epochs", "2",
          "--batch-size", "16", "--device", "cpu", "--no-progress", *extra])
    resolved = json.loads((output / "resolved_config.json").read_text(encoding="utf-8"))
    history = pd.read_csv(output / "training_history.csv", encoding="utf-8-sig")
    return resolved, history


def test_cli_passes_optimizer_settings(tmp_path):
    dataset_dir = _write_small_dataset(tmp_path)
    default, default_history = _run(tmp_path, dataset_dir, "default")
    changed, changed_history = _run(tmp_path, dataset_dir, "changed", "--learning-rate", "3e-4",
                                    "--dropout", "0.3", "--weight-decay", "5", "--no-decay-norm-bias")
    assert default["optimizer"] == {"learning_rate": 1e-4, "weight_decay": 1e-4, "decay_norm_bias": True}
    assert default["model_config"]["dropout"] == 0.1
    assert changed["optimizer"] == {"learning_rate": 3e-4, "weight_decay": 5.0, "decay_norm_bias": False}
    assert changed["model_config"]["dropout"] == 0.3
    assert changed_history["learning_rate"].iloc[0] == pytest.approx(3 * default_history["learning_rate"].iloc[0])
    assert (default_history["weight_norm"] > 0).all()


def test_parameter_groups_exclude_norm_and_bias():
    model = nn.Sequential(nn.Linear(4, 3), nn.LayerNorm(3))
    assert _parameter_groups(model, 5.0) == list(model.parameters())
    decay, no_decay = _parameter_groups(model, 5.0, decay_norm_bias=False)
    assert decay["weight_decay"] == 5.0 and [p.ndim for p in decay["params"]] == [2]
    assert no_decay["weight_decay"] == 0.0 and [p.ndim for p in no_decay["params"]] == [1, 1, 1]

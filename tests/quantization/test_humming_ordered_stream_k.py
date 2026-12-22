# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import json
from types import SimpleNamespace

import pytest
import torch

from vllm.model_executor.layers.quantization.utils.humming import linear


@pytest.fixture
def tuning(monkeypatch):
    schedules = [
        (0, 16, {"use_stream_k": True}),
        (16, 32, {"use_stream_k": False}),
        (32, 64, {"use_tma": True}),
        (64, 128, {"use_warp_spec": True}),
        (128, 256, {"use_tma": True, "use_tma_c": False}),
    ]
    monkeypatch.setattr(linear.envs, "VLLM_HUMMING_USE_ORDERED_STREAM_K", True)
    monkeypatch.setattr(linear.envs, "VLLM_BATCH_INVARIANT", False)
    humming = SimpleNamespace(
        TuningConfig=SimpleNamespace(use_ordered_stream_k=False),
        get_heuristics_config=lambda *args, **kwargs: schedules,
    )
    monkeypatch.setattr(linear, "_hm", humming)
    return schedules


def test_ordered_tuning(tuning):
    before = json.dumps(tuning)
    result = linear._ordered_tuning_config(None, torch.device("cpu"))
    assert result is not None
    expected = json.loads(before)
    for index in (0, 4):
        expected[index][2]["use_ordered_stream_k"] = True
    assert json.loads(result) == expected
    assert json.dumps(tuning) == before


def test_ordered_tuning_missing_dependency(tuning, monkeypatch):
    monkeypatch.delattr(linear._hm.TuningConfig, "use_ordered_stream_k")
    with pytest.raises(RuntimeError, match="use_ordered_stream_k support"):
        linear._ordered_tuning_config(None, torch.device("cpu"))


@pytest.mark.parametrize("enabled,invariant", [(False, False), (True, True)])
def test_skip_ordered_tuning(tuning, monkeypatch, enabled, invariant):
    monkeypatch.setattr(linear.envs, "VLLM_HUMMING_USE_ORDERED_STREAM_K", enabled)
    monkeypatch.setattr(linear.envs, "VLLM_BATCH_INVARIANT", invariant)
    monkeypatch.setattr(linear, "_hm", None)
    assert linear._ordered_tuning_config(None, torch.device("cpu")) is None


def test_tma_requires_layer_support(tuning):
    layer = SimpleNamespace(supports_ordered_tma_stream_k=True)
    result = linear._ordered_tuning_config(layer, torch.device("cpu"))
    assert result is not None
    expected = json.loads(json.dumps(tuning))
    for index in (0, 2, 4):
        expected[index][2]["use_ordered_stream_k"] = True
    assert json.loads(result) == expected

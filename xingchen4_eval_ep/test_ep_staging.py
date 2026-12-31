"""Verify that each EP rank drops remote experts before accelerator transfer."""

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from torch import nn
from transformers import AutoConfig, AutoModelForCausalLM

sys.path.insert(0, str(Path(__file__).resolve().parent))
import model_loader as loader  # noqa: E402


@pytest.mark.parametrize("rank", [0, 1])
def test_prune_before_transfer(tmp_path, monkeypatch, rank):
    transfers = []

    class Verifier(nn.Module):
        def __init__(self):
            super().__init__()
            self.experts = nn.ModuleList([nn.Linear(1, 1) for _ in range(4)])
            self.dense = nn.Linear(1, 1)
            for i, expert in enumerate(self.experts):
                expert.weight.data.fill_(i)

        def moe(self):
            raise AssertionError

        def to(self, device):
            assert self.dense.weight.device.type == "cpu"
            transfers.append((device, [e.weight.item() for e in self.experts]))
            return self

    def load(_path, **kwargs):
        assert kwargs["device_map"] == {"": "cpu"}
        assert kwargs["dtype"] == torch.bfloat16
        return Verifier()

    monkeypatch.setenv("DSPARK_EP_LOAD_LOCK", str(tmp_path / "load.lock"))
    monkeypatch.setattr(AutoConfig, "from_pretrained", lambda *a, **kw: None)
    monkeypatch.setattr(AutoModelForCausalLM, "from_pretrained", load)
    monkeypatch.setattr(loader, "detect_expert_layout", lambda p: "modulelist")
    plan = SimpleNamespace(num_experts=4)
    monkeypatch.setattr(loader, "resolve_ep_plan", lambda config: plan)
    monkeypatch.setattr(loader, "validate_ep_plan", lambda *a, **kw: None)
    monkeypatch.setattr(loader, "write_ep_plan", lambda *a, **kw: None)
    context = SimpleNamespace(
        rank=rank,
        world_size=2,
        is_primary=rank == 0,
        device=f"npu:{rank}",
        device_mesh=SimpleNamespace(get_group=lambda: None),
        barrier=lambda: None,
    )
    model, _ = loader.load_expert_parallel_target(
        model_path=tmp_path,
        dtype="bfloat16",
        trust_remote_code=True,
        local_files_only=True,
        context=context,
        plan_output_path=tmp_path / "plan.json",
    )
    assert transfers == [(context.device, [rank * 2, rank * 2 + 1])]
    assert not model.training

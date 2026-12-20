import subprocess
import sys

import torch

from vxlm.config import ModelConfig
from vxlm.model import VXLM
from vxlm.gguf_export import load_checkpoint_model


def test_generate_uses_the_shared_checkpoint_loader():
    import scripts.generate as generate

    assert generate.load_checkpoint_model is load_checkpoint_model


def test_generate_cli_accepts_an_explicit_device(tmp_path):
    config = ModelConfig(block_size=8, n_embd=16, n_head=2, n_layer=1, dropout=0.0)
    model = VXLM(config)
    checkpoint = tmp_path / "tiny.pt"
    torch.save(
        {"model_config": config.__dict__, "model_state_dict": model.state_dict()},
        checkpoint,
    )
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "scripts.generate",
            "--checkpoint",
            str(checkpoint),
            "--prompt",
            "A",
            "--max-new-tokens",
            "1",
            "--device",
            "cpu",
            "--seed",
            "1",
        ],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.startswith("A")

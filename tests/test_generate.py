import sys

from scripts import generate
from vxlm.config import ModelConfig
from vxlm.model import VXLM


def test_generate_cli_reuses_checkpoint_loader_and_moves_model_to_device(monkeypatch, capsys):
    model = VXLM(ModelConfig(block_size=8, n_embd=16, n_head=2, n_layer=1, dropout=0.0))
    loaded = []

    def fake_load(path):
        loaded.append(path)
        return model

    monkeypatch.setattr(generate, "load_checkpoint_model", fake_load)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "generate",
            "--checkpoint", "checkpoints/example.pt",
            "--max-new-tokens", "0",
            "--device", "cpu",
        ],
    )

    generate.main()

    assert loaded == ["checkpoints/example.pt"]
    assert next(model.parameters()).device.type == "cpu"
    # The CLI's default prompt is one newline; print adds one more.
    assert capsys.readouterr().out == "\n\n"

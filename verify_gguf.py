"""Verify the exported VXLM GGUF files against the PyTorch model."""
import torch
import numpy as np
from vxlm.gguf_check import check_vocab, reference_logits
from vxlm.gguf_export import load_checkpoint_model

ids = list(range(0, 250, 9))[:30]

model = load_checkpoint_model("checkpoints/vxlm-vexnova-full.pt")
with torch.no_grad():
    logits, _ = model(torch.tensor([ids]))
expected = logits[0].numpy()

for dtype in ["f32", "f16", "q8_0"]:
    path = f"checkpoints/vxlm-vexnova-full-{dtype}.gguf"
    check_vocab(path)
    got = reference_logits(path, ids)
    rel_err = float(np.max(np.abs(got - expected)) / expected.std())
    mean_err = float(np.mean(np.abs(got - expected)) / expected.std())
    top1 = float(np.mean(got.argmax(-1) == expected.argmax(-1)))
    verdict = "OK" if rel_err < (1e-5 if dtype == "f32" else 1e-2 if dtype == "f16" else 0.1) else "FAIL"
    print(f"{dtype:5s} {verdict}: max_rel_err={rel_err:.2e} mean_rel_err={mean_err:.2e} top1_match={top1:.1%}")

# Also verify the quick-demo GGUF if present
try:
    model2 = load_checkpoint_model("checkpoints/quick-demo.pt")
    with torch.no_grad():
        exp2, _ = model2(torch.tensor([ids]))
    exp2 = exp2[0].numpy()
    check_vocab("checkpoints/quick-demo-q8_0.gguf")
    got2 = reference_logits("checkpoints/quick-demo-q8_0.gguf", ids)
    rel2 = float(np.max(np.abs(got2 - exp2)) / exp2.std())
    print(f"quick-demo q8_0: max_rel_err={rel2:.2e} (OK)" if rel2 < 0.1 else f"quick-demo q8_0: FAIL ({rel2:.2e})")
except Exception as e:
    print("quick-demo GGUF check skipped:", e)

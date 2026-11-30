"""Quantise a decision model's decoder layers onto the card as it loads, for models whose BF16 weights do not fit (pplx-decider
27B, Torchcast 31B on a 32 GB RTX 5090). The model is read into system RAM in BF16; each decoder layer is moved to the card and
its large linear layers quantised with torchao in turn, so the whole BF16 model never has to fit on the card. Embeddings, norms and
the vendor's decision readout stay unquantised.

Modes:
    mix  NVFP4 weights (BF16 activations) in the feed-forward layers, FP8 weights in attention. The catalog's choice: against
         BF16 (120 questions, 2026-11-29) pplx-decider gave the same top answer 120/120 (mean largest probability change 0.017)
         and Torchcast 31B 119/120 (0.018).
    w4   NVFP4 weights everywhere: smaller, slightly further from BF16 (118/120 for both).
    fp8  FP8 weights everywhere.
NVFP4 needs an RTX 50-series card (Blackwell). The FP8 here is weight-only: torch's row-scaled FP8 matrix products are not
available for the RTX 5090 in this build.
"""
import time

MODES = ("mix", "w4", "fp8")


def _big_linear(module, name):
    import torch
    return (isinstance(module, torch.nn.Linear) and module.in_features % 64 == 0 and module.out_features % 64 == 0
            and module.in_features * module.out_features >= 1 << 20)


def quantise_on_card(model, mode, body, log=print, device="cuda"):
    """Quantise `body.layers` onto `device` one layer at a time, then move the rest of `model` there."""
    import torch
    from torchao.prototype.mx_formats import NVFP4WeightOnlyConfig
    from torchao.quantization import Float8WeightOnlyConfig, quantize_

    if mode not in MODES:
        raise ValueError(f"quantize must be one of {', '.join(MODES)}")
    nvfp4, fp8 = NVFP4WeightOnlyConfig(), Float8WeightOnlyConfig()
    feed_forward = lambda name: "mlp" in name or "experts" in name
    started = time.perf_counter()
    for layer in body.layers:
        layer.to(device)
        if mode == "fp8":
            quantize_(layer, fp8, filter_fn=_big_linear)
        elif mode == "w4":
            quantize_(layer, nvfp4, filter_fn=_big_linear)
        else:
            quantize_(layer, nvfp4, filter_fn=lambda m, n: _big_linear(m, n) and feed_forward(n))
            quantize_(layer, fp8, filter_fn=lambda m, n: _big_linear(m, n) and not feed_forward(n))
    model.to(device)
    log(f"[worker] quantised {len(body.layers)} layers ({mode}) in {time.perf_counter() - started:.0f} s; "
        f"{torch.cuda.memory_allocated() / 2**30:.1f} GiB on the card")
    return model

import argparse
import json
import sys
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import pandas as pd
import torch
import torch.nn as nn

from config import cfg
from models import build_baseline_model, build_component_variant
from models.benchmark_models import BenchmarkClassifier

VALID_MODELS = ["dinov2", "siglip", "resnet50", "phikon", "uni"]
VALID_CONFIGS = ["A1", "A2", "B1", "B2", "C1", "C2", "D0", "D3", "D6", "D9", "D12"]
DEPTH_MAP: Dict[str, int] = {"D0": 0, "D3": 3, "D6": 6, "D9": 9, "D12": 12}


@contextmanager
def _unfused_attention(model: nn.Module):
    saved_fused = []
    saved_impl = []
    for mod in model.modules():
        if hasattr(mod, "fused_attn") and isinstance(mod.fused_attn, bool):
            saved_fused.append((mod, mod.fused_attn))
            mod.fused_attn = False
        if hasattr(mod, "config") and hasattr(mod.config, "_attn_implementation"):
            orig = mod.config._attn_implementation
            if orig != "eager":
                try:
                    mod.config._attn_implementation = "eager"
                    saved_impl.append((mod, orig))
                except Exception:
                    pass
    try:
        yield
    finally:
        for mod, val in saved_fused:
            mod.fused_attn = val
        for mod, val in saved_impl:
            mod.config._attn_implementation = val


def estimate_gflops(model: nn.Module, input_tensor: torch.Tensor) -> Tuple[Optional[float], str]:
    model.eval()
    with _unfused_attention(model):
        try:
            from fvcore.nn import FlopCountAnalysis

            analysis = FlopCountAnalysis(model, input_tensor)
            unsupported = analysis.unsupported_ops()
            if unsupported:
                print(
                    f"[warn] fvcore unsupported ops (FLOPs may be undercounted): {dict(unsupported)}",
                    file=sys.stderr,
                )
            total_macs = analysis.total()
            return float(2.0 * total_macs / 1e9), "fvcore_2xMAC"
        except ImportError:
            pass
        except Exception as exc:
            print(f"[warn] fvcore FLOP count failed: {exc}", file=sys.stderr)

        try:
            from thop import profile

            macs, _ = profile(model, inputs=(input_tensor,), verbose=False)
            return float(2.0 * macs / 1e9), "thop_2xMAC"
        except ImportError:
            pass
        except Exception as exc:
            print(f"[warn] thop FLOP count failed: {exc}", file=sys.stderr)

    print(
        "[warn] Neither fvcore nor thop succeeded; install fvcore or thop for GFLOPs.",
        file=sys.stderr,
    )
    return None, "unavailable"


def measure_latency_ms(
    model: nn.Module,
    image_size: int,
    device: str,
    use_amp: bool = False,
    warmup: int = 10,
    iters: int = 50,
) -> float:
    model.eval()
    x = torch.randn(1, 3, image_size, image_size, device=device)
    amp_enabled = use_amp and device.startswith("cuda")
    with torch.no_grad():
        for _ in range(warmup):
            with torch.amp.autocast("cuda", enabled=amp_enabled):
                _ = model(x)
        if device.startswith("cuda"):
            torch.cuda.synchronize()
        start = time.perf_counter()
        for _ in range(iters):
            with torch.amp.autocast("cuda", enabled=amp_enabled):
                _ = model(x)
        if device.startswith("cuda"):
            torch.cuda.synchronize()
        elapsed = time.perf_counter() - start
    del x
    return float(1000.0 * elapsed / iters)


def measure_memory_and_train_step(
    model: nn.Module,
    image_size: int,
    train_batch_size: int,
    infer_batch_size: int,
    device: str,
    use_amp: bool = True,
) -> Dict[str, Optional[float]]:
    amp_enabled = use_amp and device.startswith("cuda")
    infer_peak_gb: Optional[float] = None
    train_peak_gb: Optional[float] = None
    train_step_ms: Optional[float] = None

    if device.startswith("cuda"):
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

    model.eval()
    with torch.no_grad():
        x_inf = torch.randn(infer_batch_size, 3, image_size, image_size, device=device)
        with torch.amp.autocast("cuda", enabled=amp_enabled):
            _ = model(x_inf)
        if device.startswith("cuda"):
            torch.cuda.synchronize()
            infer_peak_gb = float(torch.cuda.max_memory_allocated() / (1024 ** 3))
    del x_inf

    if device.startswith("cuda"):
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

    model.train()
    param_groups = model.get_parameter_groups(
        backbone_lr=cfg.training.backbone_lr,
        head_lr=cfg.training.head_lr,
    )
    optimizer = torch.optim.AdamW(param_groups, weight_decay=cfg.training.weight_decay)
    scaler = torch.amp.GradScaler("cuda") if amp_enabled else None

    x_tr = torch.randn(train_batch_size, 3, image_size, image_size, device=device)
    y_tr = torch.randint(0, cfg.data.num_classes, (train_batch_size,), device=device)

    for step in range(2):
        if step == 1:
            if device.startswith("cuda"):
                torch.cuda.synchronize()
            t0 = time.perf_counter()

        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", enabled=amp_enabled):
            loss = nn.functional.cross_entropy(model(x_tr), y_tr)

        if scaler is not None:
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), cfg.training.grad_clip)
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), cfg.training.grad_clip)
            optimizer.step()

        if step == 1:
            if device.startswith("cuda"):
                torch.cuda.synchronize()
            train_step_ms = float(1000.0 * (time.perf_counter() - t0))

    if device.startswith("cuda"):
        train_peak_gb = float(torch.cuda.max_memory_allocated() / (1024 ** 3))

    optimizer.zero_grad(set_to_none=True)
    del optimizer, scaler, x_tr, y_tr, loss
    if device.startswith("cuda"):
        torch.cuda.empty_cache()

    return {
        "train_peak_gb": train_peak_gb,
        "infer_peak_gb": infer_peak_gb,
        "train_step_ms": train_step_ms,
    }


def _build_model(family: str, config_id: str) -> nn.Module:
    if family in ("resnet50", "phikon", "uni"):
        return BenchmarkClassifier(
            model_name=family,
            num_classes=cfg.data.num_classes,
            hidden_dim=cfg.model.hidden_dim,
            dropout_rate=cfg.model.dropout_rate,
            finetune_strategy="partial",
            pretrained=False,
        )
    if config_id in DEPTH_MAP:
        n_blocks = DEPTH_MAP[config_id]
        strategy = "frozen" if n_blocks == 0 else "partial"
        return build_baseline_model(
            model_family=family,
            num_classes=cfg.data.num_classes,
            hidden_dim=cfg.model.hidden_dim,
            dropout_rate=cfg.model.dropout_rate,
            finetune_strategy=strategy,
            unfreeze_last_n_blocks=n_blocks,
            pretrained=False,
        )
    return build_component_variant(
        model_family=family,
        config_id=config_id,
        num_classes=cfg.data.num_classes,
        hidden_dim=cfg.model.hidden_dim,
        dropout_rate=cfg.model.dropout_rate,
        pretrained=False,
    )


def parse_args():
    p = argparse.ArgumentParser(description="Benchmark compute cost for Tables 11 and 12")
    p.add_argument("--models", nargs="+", default=["dinov2", "siglip"], choices=VALID_MODELS)
    p.add_argument("--configs", nargs="+", default=["A1", "A2", "B1", "B2", "C1", "C2"], choices=VALID_CONFIGS)
    p.add_argument("--image_size", type=int, default=cfg.data.image_size)
    p.add_argument("--batch_size", type=int, default=cfg.training.batch_size)
    p.add_argument("--infer_batch_size", type=int, default=1)
    p.add_argument("--use_amp", action="store_true", default=cfg.training.use_amp)
    p.add_argument("--no_amp", action="store_false", dest="use_amp")
    p.add_argument("--warmup", type=int, default=10)
    p.add_argument("--iters", type=int, default=50)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--out_dir", default="results/compute_benchmark")
    return p.parse_args()


def main():
    args = parse_args()
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError(f"Requested device '{args.device}', but CUDA is not available.")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    rows: List[Dict] = []
    infer_mem_col = f"infer_peak_gb_bs{args.infer_batch_size}"
    train_mem_col = f"train_peak_gb_bs{args.batch_size}"

    for family in args.models:
        config_ids = ["baseline"] if family in ("resnet50", "phikon", "uni") else args.configs
        for cid in config_ids:
            model = _build_model(family, cid).to(args.device)

            total_m = sum(p.numel() for p in model.parameters()) / 1e6
            train_m = sum(p.numel() for p in model.parameters() if p.requires_grad) / 1e6

            x_flops = torch.randn(1, 3, args.image_size, args.image_size, device=args.device)
            gflops, flops_backend = estimate_gflops(model, x_flops)
            del x_flops

            stats = measure_memory_and_train_step(
                model=model,
                image_size=args.image_size,
                train_batch_size=args.batch_size,
                infer_batch_size=args.infer_batch_size,
                device=args.device,
                use_amp=args.use_amp,
            )
            latency_ms = measure_latency_ms(
                model=model,
                image_size=args.image_size,
                device=args.device,
                use_amp=args.use_amp,
                warmup=args.warmup,
                iters=args.iters,
            )

            row = {
                "model": family,
                "config_id": cid,
                "precision": "amp" if (args.use_amp and args.device.startswith("cuda")) else "fp32",
                "total_params_m": round(total_m, 2),
                "trainable_params_m": round(train_m, 2),
                "gflops": round(gflops, 2) if gflops is not None else None,
                "flops_backend": flops_backend,
                train_mem_col: round(stats["train_peak_gb"], 2) if stats["train_peak_gb"] is not None else None,
                infer_mem_col: round(stats["infer_peak_gb"], 2) if stats["infer_peak_gb"] is not None else None,
                "latency_ms_per_image": round(latency_ms, 2),
                "train_step_ms": round(stats["train_step_ms"], 2) if stats["train_step_ms"] is not None else None,
            }
            rows.append(row)
            print(row)
            del model
            if args.device.startswith("cuda"):
                torch.cuda.empty_cache()

    pd.DataFrame(rows).to_csv(out_dir / "table12_compute_benchmark.csv", index=False)
    with open(out_dir / "table12_compute_benchmark.json", "w", encoding="utf-8") as f:
        json.dump(rows, f, indent=2)
    print(f"\nSaved compute benchmark to: {out_dir}")


if __name__ == "__main__":
    main()

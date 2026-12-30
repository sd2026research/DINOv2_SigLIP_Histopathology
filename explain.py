import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from config import cfg
from data.dataset import get_dataloaders, get_normalization_stats
from explainability.gradcam_plus import (
    AttentionRollout,
    GradCAMPlusPlus,
    get_gradcam_target_layer,
    save_explainability_figure,
)
from models import build_baseline_model
from utils.embedding_analysis import EmbeddingAnalyzer

DISPLAY_CLASSES = ["Adenocarcinoma", "Squamous Cell", "Non-Malignant"]

def parse_args():
    p = argparse.ArgumentParser(description="Explainability (Grad-CAM++, Attention Rollout) & Embeddings (t-SNE, UMAP)")
    p.add_argument("--model", required=True, choices=["dinov2", "siglip"])
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--data_dir", required=True)
    p.add_argument("--n_blocks", type=int, default=cfg.model.unfreeze_last_n_blocks)
    p.add_argument("--num_samples", type=int, default=6)
    p.add_argument("--batch_size", type=int, default=cfg.training.batch_size)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--results_dir", default=None)
    return p.parse_args()

def _denormalize(tensor: torch.Tensor, model_family: str) -> np.ndarray:
    mean, std = get_normalization_stats(model_family)
    img = tensor.detach().cpu().permute(1, 2, 0).numpy()
    img = img * np.array(std) + np.array(mean)
    return np.clip(img * 255.0, 0, 255).astype(np.uint8)

def main():
    args = parse_args()
    out_dir = Path(args.results_dir or f"results/explainability/{args.model}")
    out_dir.mkdir(parents=True, exist_ok=True)

    loaders = get_dataloaders(
        data_dir=args.data_dir,
        model_family=args.model,
        image_size=cfg.data.image_size,
        batch_size=args.batch_size,
        num_workers=cfg.data.num_workers,
        use_weighted_sampler=False,
    )

    model = build_baseline_model(
        model_family=args.model,
        num_classes=cfg.data.num_classes,
        hidden_dim=cfg.model.hidden_dim,
        dropout_rate=cfg.model.dropout_rate,
        finetune_strategy="partial",
        unfreeze_last_n_blocks=args.n_blocks,
        pretrained=False,
    ).to(args.device)
    ckpt = torch.load(args.checkpoint, map_location="cpu")
    model.load_state_dict(ckpt.get("model_state_dict", ckpt), strict=True)
    model.eval()

    analyzer = EmbeddingAnalyzer(model, device=args.device)
    embeddings, labels = analyzer.extract(loaders["test"], normalize=True)
    rep_metrics = analyzer.evaluate_representations(
        embeddings=embeddings,
        labels=labels,
        out_dir=out_dir,
        model_label=args.model.upper(),
        tsne_perplexities=cfg.evaluation.tsne_perplexities,
        umap_grid=cfg.evaluation.umap_grid,
        umap_seeds=cfg.evaluation.umap_seeds,
        trust_neighbors=cfg.evaluation.trustworthiness_n_neighbors,
        run_umap=True,
    )
    with open(out_dir / "representation_metrics.json", "w", encoding="utf-8") as f:
        json.dump(rep_metrics, f, indent=2)

    target_layer = get_gradcam_target_layer(model, args.model)
    gcam = GradCAMPlusPlus(model, target_layer)
    rollout = AttentionRollout(
        model,
        model_family=args.model,
        discard_ratio=cfg.explainability.discard_ratio,
        head_fusion=cfg.explainability.head_fusion,
    )

    test_ds = loaders["test"].dataset
    saved = 0
    for idx in range(len(test_ds)):
        if saved >= args.num_samples:
            break
        img_tensor, true_lbl = test_ds[idx]
        inp = img_tensor.unsqueeze(0).to(args.device)
        with torch.no_grad():
            probs = F.softmax(model(inp), dim=1)[0]
            pred_cls = int(probs.argmax().item())
            conf = float(probs[pred_cls].item())

        cam = gcam.generate(inp, class_idx=pred_cls, image_size=(224, 224))
        att = rollout.generate(inp, image_size=(224, 224))
        orig = _denormalize(img_tensor, args.model)

        save_explainability_figure(
            orig, cam, att,
            pred_label=DISPLAY_CLASSES[pred_cls],
            confidence=conf,
            save_path=out_dir / f"sample_{saved:02d}_true_{DISPLAY_CLASSES[true_lbl]}.png",
        )
        saved += 1

    gcam.remove_hooks()
    print(f"Explainability and embedding figures saved to: {out_dir}")

if __name__ == "__main__":
    main()

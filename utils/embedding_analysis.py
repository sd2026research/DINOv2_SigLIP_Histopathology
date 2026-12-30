from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.manifold import TSNE, trustworthiness
from sklearn.metrics import calinski_harabasz_score, davies_bouldin_score, silhouette_score
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

CLASS_NAMES = ["LUAD", "LSCC", "Non-Malignant"]
CLASS_COLORS = ["#E63946", "#1E88E5", "#2E7D32"]


def compute_clustering_metrics(features: np.ndarray, labels: np.ndarray) -> Dict[str, float]:
    """Compute Silhouette, Calinski-Harabasz, and Davies-Bouldin scores."""
    return {
        "silhouette": float(silhouette_score(features, labels)),
        "calinski_harabasz": float(calinski_harabasz_score(features, labels)),
        "davies_bouldin": float(davies_bouldin_score(features, labels)),
    }


def summarize_metric_list(records: List[Dict[str, float]]) -> Dict[str, Dict[str, float]]:
    """Return mean and std for each numeric key across repeated projections."""
    keys = list(records[0].keys())
    return {
        k: {
            "mean": float(np.mean([r[k] for r in records])),
            "std": float(np.std([r[k] for r in records], ddof=0)),
        }
        for k in keys
    }


class EmbeddingAnalyzer:

    def __init__(self, model: nn.Module, device: str = "cuda"):
        self.model = model
        self.device = device
        self.model.eval()
        self.model.to(device)

    @torch.no_grad()
    def extract(self, dataloader: DataLoader, normalize: bool = True) -> Tuple[np.ndarray, np.ndarray]:
        feats_list, labels_list = [], []
        for images, labels in dataloader:
            images = images.to(self.device, non_blocking=True)
            feats = self.model.extract_features(images)
            if normalize:
                feats = F.normalize(feats, dim=1)
            feats_list.append(feats.cpu().numpy())
            labels_list.append(labels.numpy())
        return np.concatenate(feats_list, axis=0), np.concatenate(labels_list, axis=0)

    def _scatter(
        self,
        coords: np.ndarray,
        labels: np.ndarray,
        class_names: List[str],
        title: str,
        xlabel: str,
        ylabel: str,
        save_path: Path,
    ):
        fig, ax = plt.subplots(figsize=(6.5, 5.5))
        for idx, (name, color) in enumerate(zip(class_names, CLASS_COLORS)):
            mask = labels == idx
            ax.scatter(coords[mask, 0], coords[mask, 1], s=12, alpha=0.7, color=color, label=name)
        ax.set_title(title, fontweight="bold")
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
        ax.legend(markerscale=2)
        ax.grid(alpha=0.25)
        plt.tight_layout()
        save_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
        plt.close(fig)

    def plot_umap(
        self,
        embeddings: np.ndarray,
        labels: np.ndarray,
        save_path: Path,
        title: str,
        n_neighbors: int = 15,
        min_dist: float = 0.1,
        random_state: int = 42,
    ) -> np.ndarray:
        import umap
        reducer = umap.UMAP(
            n_neighbors=n_neighbors,
            min_dist=min_dist,
            n_components=2,
            metric="cosine",
            random_state=random_state,
        )
        coords = reducer.fit_transform(embeddings)
        self._scatter(coords, labels, CLASS_NAMES, title, "UMAP Dimension 1", "UMAP Dimension 2", save_path)
        return coords

    def plot_tsne(
        self,
        embeddings: np.ndarray,
        labels: np.ndarray,
        save_path: Path,
        title: str,
        perplexity: int = 30,
        random_state: int = 42,
    ) -> np.ndarray:
        reducer = TSNE(
            n_components=2,
            perplexity=perplexity,
            random_state=random_state,
            init="pca",
            learning_rate="auto",
        )
        coords = reducer.fit_transform(embeddings)
        self._scatter(coords, labels, CLASS_NAMES, title, "t-SNE Dimension 1", "t-SNE Dimension 2", save_path)
        return coords

    def evaluate_representations(
        self,
        embeddings: np.ndarray,
        labels: np.ndarray,
        out_dir: Path,
        model_label: str,
        tsne_perplexities: Sequence[int] = (15, 30, 50),
        umap_grid: Sequence[Tuple[int, float]] = ((10, 0.05), (15, 0.1), (30, 0.3)),
        umap_seeds: Sequence[int] = (42, 123, 999),
        trust_neighbors: int = 15,
        run_umap: bool = True,
    ) -> Dict:
        """Compute Table 6 separation and projection stability metrics (Section 3.10).

        - Original 768-D features: Silhouette, Calinski-Harabasz, Davies-Bouldin.
        - t-SNE stability across perplexities 15, 30, 50 (+ trustworthiness, k=15).
        - UMAP stability across (10, 0.05), (15, 0.1), (30, 0.3) and seeds 42, 123, 999.
        """
        out_dir.mkdir(parents=True, exist_ok=True)
        n_eff = min(trust_neighbors, max(1, (len(embeddings) - 1) // 2))

        original_metrics = compute_clustering_metrics(embeddings, labels)

        tsne_runs = []
        for perp in tsne_perplexities:
            p_eff = min(float(perp), max(2.0, len(embeddings) - 1.0))
            reducer = TSNE(
                n_components=2,
                perplexity=p_eff,
                random_state=42,
                init="pca",
                learning_rate="auto",
            )
            coords = reducer.fit_transform(embeddings)
            m = compute_clustering_metrics(coords, labels)
            m["trustworthiness"] = float(trustworthiness(embeddings, coords, n_neighbors=n_eff))
            m["perplexity"] = perp
            tsne_runs.append(m)
            self._scatter(
                coords,
                labels,
                CLASS_NAMES,
                f"{model_label} Feature Space — t-SNE (perplexity={perp})",
                "t-SNE Dimension 1",
                "t-SNE Dimension 2",
                out_dir / f"tsne_p{perp}.png",
            )

        tsne_numeric = [{k: v for k, v in r.items() if k != "perplexity"} for r in tsne_runs]
        result: Dict = {
            "original_features": original_metrics,
            "tsne_summary": summarize_metric_list(tsne_numeric),
            "tsne_runs": tsne_runs,
        }

        if run_umap:
            import umap
            umap_runs = []
            for n_nb, m_dist in umap_grid:
                for seed in umap_seeds:
                    reducer = umap.UMAP(
                        n_neighbors=n_nb,
                        min_dist=m_dist,
                        n_components=2,
                        metric="cosine",
                        random_state=seed,
                    )
                    coords = reducer.fit_transform(embeddings)
                    m = compute_clustering_metrics(coords, labels)
                    m["trustworthiness"] = float(trustworthiness(embeddings, coords, n_neighbors=n_eff))
                    m["n_neighbors"] = n_nb
                    m["min_dist"] = m_dist
                    m["seed"] = seed
                    umap_runs.append(m)
                    if (n_nb, m_dist) == (15, 0.1) and seed == 42:
                        self._scatter(
                            coords,
                            labels,
                            CLASS_NAMES,
                            f"{model_label} Feature Space — UMAP (n={n_nb}, d={m_dist})",
                            "UMAP Dimension 1",
                            "UMAP Dimension 2",
                            out_dir / "umap.png",
                        )

            umap_numeric = [
                {k: v for k, v in r.items() if k not in ("n_neighbors", "min_dist", "seed")}
                for r in umap_runs
            ]
            result["umap_summary"] = summarize_metric_list(umap_numeric)
            result["umap_runs"] = umap_runs

        return result

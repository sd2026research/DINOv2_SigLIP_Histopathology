from pathlib import Path
from typing import List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.manifold import TSNE
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

CLASS_NAMES = ["LUAD", "LSCC", "Non-Malignant"]
CLASS_COLORS = ["#E63946", "#1E88E5", "#2E7D32"]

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

    def _scatter(self, coords: np.ndarray, labels: np.ndarray, class_names: List[str], title: str, xlabel: str, ylabel: str, save_path: Path):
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

    def plot_umap(self, embeddings: np.ndarray, labels: np.ndarray, save_path: Path, title: str, n_neighbors: int = 15, min_dist: float = 0.1):
        import umap
        reducer = umap.UMAP(n_neighbors=n_neighbors, min_dist=min_dist, n_components=2, metric="cosine", random_state=42)
        coords = reducer.fit_transform(embeddings)
        self._scatter(coords, labels, CLASS_NAMES, title, "UMAP Dimension 1", "UMAP Dimension 2", save_path)

    def plot_tsne(self, embeddings: np.ndarray, labels: np.ndarray, save_path: Path, title: str, perplexity: int = 40):
        reducer = TSNE(n_components=2, perplexity=perplexity, random_state=42, init="pca", learning_rate="auto")
        coords = reducer.fit_transform(embeddings)
        self._scatter(coords, labels, CLASS_NAMES, title, "t-SNE Dimension 1", "t-SNE Dimension 2", save_path)

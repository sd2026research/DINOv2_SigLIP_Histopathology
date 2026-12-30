import argparse
import json
from pathlib import Path
from typing import Dict, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import binomtest, chi2, norm
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score, roc_curve

SHORT_CLASSES = ["LUAD", "LSCC", "Non-M"]

def parse_args():
    p = argparse.ArgumentParser(description="Statistical significance tests: DINOv2 vs SigLIP")
    p.add_argument("--dinov2_preds", default="results/baseline/dinov2/test_predictions.npz")
    p.add_argument("--siglip_preds", default="results/baseline/siglip/test_predictions.npz")
    p.add_argument("--out_dir", default="results/statistical_significance")
    p.add_argument("--n_bootstrap", type=int, default=2000)
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()

def paired_bootstrap_ci(
    y_true: np.ndarray,
    probs_d: np.ndarray,
    probs_s: np.ndarray,
    n_bootstrap: int = 2000,
    seed: int = 42,
) -> Dict:

    rng = np.random.default_rng(seed)
    n = len(y_true)
    preds_d = probs_d.argmax(axis=1)
    preds_s = probs_s.argmax(axis=1)

    obs_acc = 100.0 * (accuracy_score(y_true, preds_d) - accuracy_score(y_true, preds_s))
    obs_f1 = 100.0 * (f1_score(y_true, preds_d, average="macro") - f1_score(y_true, preds_s, average="macro"))
    obs_auc = 100.0 * (
        roc_auc_score(y_true, probs_d, multi_class="ovr", average="macro")
        - roc_auc_score(y_true, probs_s, multi_class="ovr", average="macro")
    )

    acc_diffs, f1_diffs, auc_diffs = [], [], []
    for _ in range(n_bootstrap):
        idx = rng.integers(0, n, size=n)
        yt = y_true[idx]
        if len(np.unique(yt)) < 3:
            continue
        pd_i, ps_i = preds_d[idx], preds_s[idx]
        prd_i, prs_i = probs_d[idx], probs_s[idx]

        acc_diffs.append(100.0 * (accuracy_score(yt, pd_i) - accuracy_score(yt, ps_i)))
        f1_diffs.append(100.0 * (f1_score(yt, pd_i, average="macro") - f1_score(yt, ps_i, average="macro")))
        auc_diffs.append(100.0 * (
            roc_auc_score(yt, prd_i, multi_class="ovr", average="macro")
            - roc_auc_score(yt, prs_i, multi_class="ovr", average="macro")
        ))

    def summarize(arr, obs):
        a = np.asarray(arr)
        return {
            "observed_pp": float(obs),
            "ci_95_low_pp": float(np.percentile(a, 2.5)),
            "ci_95_high_pp": float(np.percentile(a, 97.5)),
            "samples": a,
        }

    return {
        "accuracy": summarize(acc_diffs, obs_acc),
        "macro_f1": summarize(f1_diffs, obs_f1),
        "macro_auc": summarize(auc_diffs, obs_auc),
    }

def _compute_midrank(x: np.ndarray) -> np.ndarray:
    order = np.argsort(x)
    sorted_x = x[order]
    n = len(x)
    midranks = np.zeros(n, dtype=np.float64)
    i = 0
    while i < n:
        j = i
        while j < n and sorted_x[j] == sorted_x[i]:
            j += 1
        midranks[i:j] = 0.5 * (i + j - 1) + 1.0
        i = j
    out = np.empty(n, dtype=np.float64)
    out[order] = midranks
    return out

def delong_roc_test(y_binary: np.ndarray, scores_a: np.ndarray, scores_b: np.ndarray) -> Tuple[float, float, float, float]:

    pos = y_binary == 1
    neg = y_binary == 0
    m = int(pos.sum())
    n = int(neg.sum())

    preds = np.vstack([scores_a, scores_b])
    tx = np.vstack([_compute_midrank(p[pos]) for p in preds])
    ty = np.vstack([_compute_midrank(p[neg]) for p in preds])
    tz = np.vstack([_compute_midrank(p) for p in preds])

    aucs = (tz[:, :m].sum(axis=1) - m * (m + 1) / 2.0) / (m * n)

    ordered = np.hstack([preds[:, pos], preds[:, neg]])
    tz_ord = np.vstack([_compute_midrank(row) for row in ordered])
    aucs = (tz_ord[:, :m].sum(axis=1) - m * (m + 1) / 2.0) / (m * n)

    v01 = (tz_ord[:, :m] - tx) / n
    v10 = 1.0 - (tz_ord[:, m:] - ty) / m

    sx = np.cov(v01)
    sy = np.cov(v10)
    cov = sx / m + sy / n
    var_diff = cov[0, 0] + cov[1, 1] - 2.0 * cov[0, 1]
    z = (aucs[0] - aucs[1]) / np.sqrt(max(var_diff, 1e-12))
    p_val = float(2.0 * norm.sf(abs(z)))
    return float(aucs[0]), float(aucs[1]), float(z), p_val

def holm_bonferroni(p_values: list) -> list:
    """Apply Holm-Bonferroni step-down multiple-testing correction (Holm, 1979)."""
    m = len(p_values)
    order = np.argsort(p_values)
    adjusted = np.empty(m, dtype=np.float64)
    running_max = 0.0
    for rank, idx in enumerate(order):
        adj = min(1.0, (m - rank) * float(p_values[idx]))
        running_max = max(running_max, adj)
        adjusted[idx] = running_max
    return adjusted.tolist()

def mcnemar_test(preds_a: np.ndarray, preds_b: np.ndarray, y_true: np.ndarray) -> Dict:
    ca = preds_a == y_true
    cb = preds_b == y_true
    a = int(np.sum(ca & cb))
    b = int(np.sum(ca & ~cb))
    c = int(np.sum(~ca & cb))
    d = int(np.sum(~ca & ~cb))

    if b + c == 0:
        chi2_stat, p_chi2, p_exact = 0.0, 1.0, 1.0
    else:
        chi2_stat = ((abs(b - c) - 1.0) ** 2) / (b + c)
        p_chi2 = float(chi2.sf(chi2_stat, df=1))
        p_exact = float(binomtest(min(b, c), b + c, 0.5, alternative="two-sided").pvalue)

    return {
        "both_correct": a,
        "dinov2_only_correct": b,
        "siglip_only_correct": c,
        "both_incorrect": d,
        "chi2_yates": float(chi2_stat),
        "p_value_asymptotic": p_chi2,
        "p_value_exact_binomial": p_exact,
    }

def main():
    args = parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    d_data = np.load(args.dinov2_preds)
    s_data = np.load(args.siglip_preds)
    y_true = d_data["y_true"]
    assert np.array_equal(y_true, s_data["y_true"]), "Test labels do not match between DINOv2 and SigLIP."

    probs_d, probs_s = d_data["y_probs"], s_data["y_probs"]
    preds_d, preds_s = d_data["y_pred"], s_data["y_pred"]

    boot = paired_bootstrap_ci(y_true, probs_d, probs_s, n_bootstrap=args.n_bootstrap, seed=args.seed)
    delong_results = {}
    raw_pvals = []
    for i, name in enumerate(SHORT_CLASSES):
        auc_d, auc_s, z_stat, p_val = delong_roc_test((y_true == i).astype(int), probs_d[:, i], probs_s[:, i])
        delong_results[name] = {
            "dinov2_auc": auc_d,
            "siglip_auc": auc_s,
            "auc_diff": auc_d - auc_s,
            "z_stat": z_stat,
            "p_value": p_val,
        }
        raw_pvals.append(p_val)

    holm_pvals = holm_bonferroni(raw_pvals)
    for name, p_holm in zip(SHORT_CLASSES, holm_pvals):
        delong_results[name]["p_value_holm"] = float(p_holm)
        delong_results[name]["significant_holm_0_05"] = bool(p_holm < 0.05)

    mcnemar = mcnemar_test(preds_d, preds_s, y_true)

    summary = {
        "bootstrap_95ci": {
            k: {kk: vv for kk, vv in v.items() if kk != "samples"}
            for k, v in boot.items()
        },
        "delong_ovr": delong_results,
        "mcnemar": mcnemar,
    }
    with open(out_dir / "statistical_significance.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    for ax, (key, title) in zip(axes, [("accuracy", "Accuracy Diff (pp)"), ("macro_f1", "Macro-F1 Diff (pp)"), ("macro_auc", "Macro-AUC Diff (pp)")]):
        res = boot[key]
        ax.hist(res["samples"], bins=35, color="#457B9D", alpha=0.75, density=True)
        ax.axvline(0.0, color="black", linestyle=":", label="H0: 0")
        ax.axvline(res["observed_pp"], color="#E63946", lw=2, label=f"Obs: {res['observed_pp']:+.2f} pp")
        ax.axvline(res["ci_95_low_pp"], color="#2A9D8F", linestyle="--", label=f"95% CI: [{res['ci_95_low_pp']:+.2f}, {res['ci_95_high_pp']:+.2f}]")
        ax.axvline(res["ci_95_high_pp"], color="#2A9D8F", linestyle="--")
        ax.set_title(title, fontweight="bold")
        ax.legend(fontsize=8)
        ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_dir / "bootstrap_95ci.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    mat = np.array([[mcnemar["both_correct"], mcnemar["dinov2_only_correct"]],
                    [mcnemar["siglip_only_correct"], mcnemar["both_incorrect"]]])
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    im = ax.imshow(mat, cmap="Blues")
    plt.colorbar(im, ax=ax)
    labels_2d = [
        [f"Both Correct\nn = {mat[0,0]:,}", f"DINOv2 ✓ | SigLIP ✗\nn = {mat[0,1]:,}"],
        [f"DINOv2 ✗ | SigLIP ✓\nn = {mat[1,0]:,}", f"Both Incorrect\nn = {mat[1,1]:,}"],
    ]
    for i in range(2):
        for j in range(2):
            ax.text(j, i, labels_2d[i][j], ha="center", va="center",
                    color="white" if mat[i, j] > mat.max() * 0.5 else "black", fontweight="bold")
    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(["SigLIP Correct", "SigLIP Incorrect"])
    ax.set_yticklabels(["DINOv2 Correct", "DINOv2 Incorrect"])
    ax.set_title(f"McNemar's Test (χ²={mcnemar['chi2_yates']:.2f}, p={mcnemar['p_value_asymptotic']:.2e})", fontweight="bold")
    plt.tight_layout()
    plt.savefig(out_dir / "mcnemar_contingency.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    for ax, (idx, name) in zip(axes, enumerate(SHORT_CLASSES)):
        yb = (y_true == idx).astype(int)
        fpr_d, tpr_d, _ = roc_curve(yb, probs_d[:, idx])
        fpr_s, tpr_s, _ = roc_curve(yb, probs_s[:, idx])
        d_res = delong_results[name]
        ax.plot(fpr_d, tpr_d, color="#1E88E5", lw=2, label=f"DINOv2 (AUC={d_res['dinov2_auc']:.4f})")
        ax.plot(fpr_s, tpr_s, color="#E63946", lw=2, linestyle="--", label=f"SigLIP (AUC={d_res['siglip_auc']:.4f})")
        ax.plot([0, 1], [0, 1], "k:", lw=1)
        ax.set_title(
            f"{name} OvR ROC (raw p={d_res['p_value']:.4f}, Holm p={d_res['p_value_holm']:.4f})",
            fontweight="bold",
        )
        ax.set_xlabel("False Positive Rate")
        ax.set_ylabel("True Positive Rate")
        ax.legend(loc="lower right", fontsize=8)
        ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_dir / "delong_ovr_roc.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    print(f"Statistical significance results saved to: {out_dir}")

if __name__ == "__main__":
    main()

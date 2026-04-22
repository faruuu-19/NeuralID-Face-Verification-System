"""
run_experiments.py
==================
Master experiment script for the face verification assignment.

This version keeps the deep embedding backbones but replaces the final
cosine-threshold rule with a learned SVM comparator trained on top of
pairwise embedding features.
"""

from __future__ import annotations

import argparse
import sys
import warnings
from pathlib import Path

import cv2
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image, ImageEnhance, ImageFilter
from tqdm import tqdm

matplotlib.use("Agg")

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from data_loader import build_pairs, load_pairs, save_pairs
from embedder import get_embedder
from evaluator import (
    Evaluator,
    ReportPlotter,
    compute_far_frr_at_threshold,
    find_eer,
    threshold_sweep,
)
from face_detector import get_detector
from pair_classifier import (
    build_or_load_pair_embeddings,
    make_pair_features,
    train_or_load_svm_comparator,
)
from verifier import FaceVerifier

warnings.filterwarnings("ignore")


def apply_blur(img_path: str, radius: float = 3.0) -> np.ndarray:
    img = Image.open(img_path).convert("RGB")
    return np.array(img.filter(ImageFilter.GaussianBlur(radius=radius)))


def apply_low_resolution(img_path: str, scale: float = 0.25) -> np.ndarray:
    img = Image.open(img_path).convert("RGB")
    width, height = img.size
    small = img.resize(
        (max(1, int(width * scale)), max(1, int(height * scale))),
        Image.BILINEAR,
    )
    return np.array(small.resize((width, height), Image.BILINEAR))


def apply_dark(img_path: str, gamma: float = 2.5) -> np.ndarray:
    img = cv2.cvtColor(cv2.imread(img_path), cv2.COLOR_BGR2RGB)
    table = np.array(
        [((idx / 255.0) ** (1.0 / gamma)) * 255 for idx in range(256)],
        dtype=np.uint8,
    )
    return cv2.LUT(img, table)


def apply_bright(img_path: str, factor: float = 2.0) -> np.ndarray:
    img = ImageEnhance.Brightness(Image.open(img_path).convert("RGB")).enhance(factor)
    return np.clip(np.array(img), 0, 255).astype(np.uint8)


def prepare_pairs(lfw_root: Path, n_pairs: int, pairs_csv: Path) -> pd.DataFrame:
    if pairs_csv.exists():
        print(f"Loading existing pairs from {pairs_csv}")
        return load_pairs(str(pairs_csv))

    print("Building verification pairs from LFW...")
    df = build_pairs(lfw_root, n_pairs=n_pairs)
    save_pairs(df, str(pairs_csv))
    return df


def run_threshold_tuning(
    scores: np.ndarray,
    labels: np.ndarray,
    model_name: str,
    output_dir: Path,
    score_label: str,
) -> pd.DataFrame:
    print(f"\nThreshold sweep for [{model_name}]...")
    sweep_df = threshold_sweep(scores, labels)

    eer_val, eer_threshold = find_eer(scores, labels)

    strict_candidates = sweep_df.loc[sweep_df["far"] < 0.05, "threshold"]
    relaxed_candidates = sweep_df.loc[sweep_df["frr"] < 0.05, "threshold"]

    operating_points = {
        "Strict (low FAR)": strict_candidates.max()
        if not strict_candidates.empty
        else np.nan,
        "EER (balanced)": eer_threshold,
        "Relaxed (low FRR)": relaxed_candidates.min()
        if not relaxed_candidates.empty
        else np.nan,
    }

    print(
        f"\n  {'Operating Point':<22} {'Threshold':>10} {'Accuracy':>10} "
        f"{'FAR':>8} {'FRR':>8}"
    )
    print(f"  {'-' * 60}")

    rows = []
    for name, threshold in operating_points.items():
        if np.isnan(threshold):
            continue
        acc, far, frr = compute_far_frr_at_threshold(scores, labels, threshold)
        print(f"  {name:<22} {threshold:>10.4f} {acc:>10.4f} {far:>8.4f} {frr:>8.4f}")
        rows.append(
            {
                "operating_point": name,
                "threshold": threshold,
                "accuracy": acc,
                "far": far,
                "frr": frr,
            }
        )

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(sweep_df["threshold"], sweep_df["accuracy"], label="Accuracy", lw=2)
    ax.plot(sweep_df["threshold"], sweep_df["far"], label="FAR", lw=2)
    ax.plot(sweep_df["threshold"], sweep_df["frr"], label="FRR", lw=2)

    colors = {
        "Strict (low FAR)": "purple",
        "EER (balanced)": "black",
        "Relaxed (low FRR)": "green",
    }
    for name, threshold in operating_points.items():
        if not np.isnan(threshold):
            ax.axvline(
                threshold,
                ls="--",
                lw=1.2,
                color=colors[name],
                label=f"{name} ({threshold:.3f})",
            )

    ax.set_xlabel(f"{score_label} Threshold", fontsize=12)
    ax.set_ylabel("Rate", fontsize=12)
    ax.set_title(
        f"Threshold Analysis - {model_name.upper()}",
        fontsize=14,
        fontweight="bold",
    )
    ax.legend(fontsize=9)
    ax.grid(alpha=0.3)

    fig.tight_layout()
    output_path = output_dir / f"{model_name}_threshold_analysis.png"
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    print(f"Threshold analysis saved -> {output_path}")

    return pd.DataFrame(rows)


def run_robustness(
    pairs_df: pd.DataFrame,
    verifier: FaceVerifier,
    output_dir: Path,
    n: int = 50,
) -> pd.DataFrame:
    subset = pairs_df.sample(n=min(n, len(pairs_df)), random_state=42)
    augmentations = {
        "Original": lambda path: np.array(Image.open(path).convert("RGB")),
        "Blur": apply_blur,
        "Low-Res": apply_low_resolution,
        "Dark": apply_dark,
        "Bright": apply_bright,
    }

    rows = []
    for aug_name, augment in augmentations.items():
        scores = []
        labels = []

        for _, row in tqdm(
            subset.iterrows(),
            total=len(subset),
            desc=f"  [{aug_name}]",
            leave=False,
        ):
            try:
                img1 = augment(row["img1_path"])
                img2 = augment(row["img2_path"])
                result = verifier.verify(img1, img2)
            except Exception:
                continue

            if result.embedding1 is None or result.embedding2 is None:
                continue

            scores.append(result.score)
            labels.append(int(row["label"]))

        if not scores:
            continue

        acc, far, frr = compute_far_frr_at_threshold(
            np.asarray(scores),
            np.asarray(labels),
            verifier.threshold,
        )
        rows.append(
            {
                "augmentation": aug_name,
                "n": len(scores),
                "accuracy": acc,
                "far": far,
                "frr": frr,
            }
        )

    df = pd.DataFrame(rows)
    if df.empty:
        return df

    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    for ax, metric, color, title in zip(
        axes,
        ["accuracy", "far", "frr"],
        ["steelblue", "crimson", "darkorange"],
        ["Accuracy", "FAR", "FRR"],
    ):
        bars = ax.barh(df["augmentation"], df[metric], color=color, alpha=0.82)
        ax.bar_label(bars, fmt="%.3f", padding=3, fontsize=9)
        ax.set_xlim(0, 1.15)
        ax.set_title(title, fontsize=12, fontweight="bold")
        ax.grid(axis="x", alpha=0.3)

    fig.suptitle(
        f"Robustness - {verifier.embedder.name.upper()} ({verifier.comparator_name.upper()})",
        fontsize=14,
        fontweight="bold",
    )
    fig.tight_layout()

    output_path = output_dir / f"{verifier.embedder.name}_robustness.png"
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    print(f"Robustness plot saved -> {output_path}")

    df.to_csv(output_dir / f"{verifier.embedder.name}_robustness.csv", index=False)
    return df


def main() -> None:
    parser = argparse.ArgumentParser(description="Face Verification Experiments")
    parser.add_argument(
        "--lfw_root",
        type=str,
        default="data/lfw/lfw-deepfunneled",
        help="Path to extracted LFW folder",
    )
    parser.add_argument("--n_pairs", type=int, default=300)
    parser.add_argument(
        "--models",
        nargs="+",
        default=["facenet"],
        choices=["facenet", "arcface", "vggface"],
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=None,
        help="Override SVM probability threshold (default: 0.50)",
    )
    parser.add_argument(
        "--detector",
        type=str,
        default="mtcnn",
        choices=["mtcnn", "haar"],
    )
    parser.add_argument("--output", type=str, default="outputs/")
    parser.add_argument("--robustness_n", type=int, default=50)
    parser.add_argument("--skip_robustness", action="store_true")
    args = parser.parse_args()

    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    lfw_root = Path(args.lfw_root)
    pairs_csv = output_dir / "pairs.csv"
    detector = get_detector(args.detector)

    pairs_df = prepare_pairs(lfw_root, args.n_pairs, pairs_csv)
    print(
        f"\nDataset: {len(pairs_df)} pairs  |  "
        f"Positive={pairs_df['label'].sum()}  "
        f"Negative={(pairs_df['label'] == 0).sum()}"
    )

    summary_rows = []
    all_reports = []

    for model_name in args.models:
        print(f"\n{'=' * 55}\n  MODEL: {model_name.upper()}\n{'=' * 55}")

        embedder = get_embedder(model_name)
        pair_cache = output_dir / f"cache_{model_name}_{args.detector}_pairs.pkl"
        pair_payload = build_or_load_pair_embeddings(
            pairs_df,
            embedder,
            detector,
            pair_cache,
        )

        comparator_path = output_dir / f"{model_name}_{args.detector}_svm.pkl"
        comparator = train_or_load_svm_comparator(pair_payload, comparator_path)

        verifier = FaceVerifier(
            embedder,
            detector,
            threshold=args.threshold,
            pair_comparator=comparator,
        )
        evaluator = Evaluator(verifier)

        features = make_pair_features(pair_payload["emb1"], pair_payload["emb2"])
        scores = comparator.score_features(features)
        labels = pair_payload["pairs_df"]["label"].to_numpy(dtype=np.int32)

        report = evaluator.evaluate_from_arrays(
            scores=scores,
            labels=labels,
            model_name=model_name,
            threshold=verifier.threshold,
            score_label=verifier.score_label,
            comparator_name=verifier.comparator_name,
        )
        all_reports.append(report)

        run_threshold_tuning(
            scores,
            labels,
            model_name,
            output_dir,
            verifier.score_label,
        )

        if not args.skip_robustness:
            run_robustness(
                pair_payload["pairs_df"].reset_index(drop=True),
                verifier,
                output_dir,
                args.robustness_n,
            )

        summary_rows.append(
            {
                "model": model_name,
                "detector": args.detector,
                "comparator": verifier.comparator_name,
                "threshold": verifier.threshold,
                "accuracy": report.accuracy,
                "far": report.far,
                "frr": report.frr,
                "eer": report.eer,
                "auc_roc": report.auc_roc,
                "f1": report.f1,
            }
        )

    if len(all_reports) > 1:
        ReportPlotter.plot_roc(all_reports, str(output_dir / "roc_curve.png"))
        ReportPlotter.plot_model_comparison(
            all_reports, str(output_dir / "model_comparison.png")
        )

    for report in all_reports:
        ReportPlotter.plot_score_distribution(
            report, str(output_dir / f"{report.model_name}_score_distribution.png")
        )
        ReportPlotter.plot_far_frr(
            report, str(output_dir / f"{report.model_name}_far_frr.png")
        )
        ReportPlotter.plot_confusion_matrix(
            report, str(output_dir / f"{report.model_name}_confusion_matrix.png")
        )

    summary = pd.DataFrame(summary_rows)
    summary_path = output_dir / "summary_table.csv"
    summary.to_csv(summary_path, index=False)

    print("\n" + "=" * 55)
    print("  FINAL SUMMARY")
    print("=" * 55)
    print(summary.to_string(index=False, float_format="%.4f"))
    print(f"\nAll outputs saved to: {output_dir.resolve()}")


if __name__ == "__main__":
    main()

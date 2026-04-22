"""
evaluator.py
============
Evaluation helpers for the face verification system.

The evaluator is score-agnostic: it can work with cosine scores or with the
learned SVM match probability.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional, Tuple

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    auc,
    confusion_matrix,
    precision_recall_fscore_support,
    roc_curve,
)
from tqdm import tqdm

matplotlib.use("Agg")


@dataclass
class PairResult:
    img1: str
    img2: str
    true_label: int
    score: float
    predicted_label: int
    detection_failed: bool = False
    raw_similarity: Optional[float] = None


@dataclass
class EvaluationReport:
    model_name: str
    comparator_name: str
    score_label: str
    threshold: float
    n_pairs: int
    n_detected: int
    accuracy: float
    far: float
    frr: float
    eer: float
    precision: float
    recall: float
    f1: float
    auc_roc: float
    scores: np.ndarray
    labels: np.ndarray
    fpr_curve: np.ndarray
    tpr_curve: np.ndarray
    thresholds_roc: np.ndarray
    pair_results: List[PairResult] = field(default_factory=list)


def compute_far_frr_at_threshold(
    scores: np.ndarray,
    labels: np.ndarray,
    threshold: float,
) -> Tuple[float, float, float]:
    """Compute Accuracy, FAR, and FRR at a specific threshold."""
    preds = (scores >= threshold).astype(int)

    tp = np.sum((preds == 1) & (labels == 1))
    tn = np.sum((preds == 0) & (labels == 0))
    fp = np.sum((preds == 1) & (labels == 0))
    fn = np.sum((preds == 0) & (labels == 1))

    accuracy = (tp + tn) / (tp + tn + fp + fn + 1e-10)
    far = fp / (fp + tn + 1e-10)
    frr = fn / (fn + tp + 1e-10)

    return float(accuracy), float(far), float(frr)


def find_eer(scores: np.ndarray, labels: np.ndarray) -> Tuple[float, float]:
    """Find the Equal Error Rate and its threshold."""
    thresholds = np.linspace(0.0, 1.0, 1000)
    fars, frrs = [], []

    for threshold in thresholds:
        _, far, frr = compute_far_frr_at_threshold(scores, labels, threshold)
        fars.append(far)
        frrs.append(frr)

    fars = np.asarray(fars)
    frrs = np.asarray(frrs)
    idx = np.argmin(np.abs(fars - frrs))
    eer = float((fars[idx] + frrs[idx]) / 2.0)
    return eer, float(thresholds[idx])


class Evaluator:
    """Runs a FaceVerifier over pairs and computes summary metrics."""

    def __init__(self, verifier):
        self.verifier = verifier

    def evaluate(
        self,
        pairs_df: pd.DataFrame,
        threshold: Optional[float] = None,
        verbose: bool = True,
    ) -> EvaluationReport:
        """Evaluate the verifier directly on image pairs."""
        thr = self.verifier.threshold if threshold is None else threshold

        scores: List[float] = []
        labels: List[int] = []
        pair_results: List[PairResult] = []

        for _, row in tqdm(
            pairs_df.iterrows(),
            total=len(pairs_df),
            desc=f"Evaluating [{self.verifier.embedder.name}]",
            disable=not verbose,
        ):
            result = self.verifier.verify(
                row["img1_path"],
                row["img2_path"],
                threshold=thr,
            )

            detected = result.embedding1 is not None and result.embedding2 is not None

            scores.append(result.score)
            labels.append(int(row["label"]))
            pair_results.append(
                PairResult(
                    img1=row["img1_path"],
                    img2=row["img2_path"],
                    true_label=int(row["label"]),
                    score=result.score,
                    predicted_label=int(result.is_same_person),
                    detection_failed=not detected,
                    raw_similarity=result.similarity,
                )
            )

        report = self.evaluate_from_arrays(
            scores=np.asarray(scores),
            labels=np.asarray(labels),
            model_name=self.verifier.embedder.name,
            threshold=thr,
            score_label=self.verifier.score_label,
            comparator_name=self.verifier.comparator_name,
        )
        report.n_detected = sum(not item.detection_failed for item in pair_results)
        report.pair_results = pair_results
        return report

    def evaluate_from_arrays(
        self,
        scores: np.ndarray,
        labels: np.ndarray,
        model_name: str,
        threshold: float,
        score_label: str = "Match Score",
        comparator_name: str = "cosine",
    ) -> EvaluationReport:
        """Build an evaluation report from pre-computed score arrays."""
        acc, far, frr = compute_far_frr_at_threshold(scores, labels, threshold)
        eer_val, _ = find_eer(scores, labels)

        preds = (scores >= threshold).astype(int)
        precision, recall, f1, _ = precision_recall_fscore_support(
            labels, preds, average="binary", zero_division=0
        )

        fpr, tpr, roc_thresholds = roc_curve(labels, scores)
        roc_auc = auc(fpr, tpr)

        report = EvaluationReport(
            model_name=model_name,
            comparator_name=comparator_name,
            score_label=score_label,
            threshold=float(threshold),
            n_pairs=len(labels),
            n_detected=len(labels),
            accuracy=float(acc),
            far=float(far),
            frr=float(frr),
            eer=float(eer_val),
            precision=float(precision),
            recall=float(recall),
            f1=float(f1),
            auc_roc=float(roc_auc),
            scores=np.asarray(scores, dtype=np.float32),
            labels=np.asarray(labels, dtype=np.int32),
            fpr_curve=fpr,
            tpr_curve=tpr,
            thresholds_roc=roc_thresholds,
        )
        self._print_report(report)
        return report

    @staticmethod
    def _print_report(report: EvaluationReport) -> None:
        print(f"\n{'=' * 55}")
        print(f"  Model        : {report.model_name.upper()}")
        print(f"  Comparator   : {report.comparator_name.upper()}")
        print(f"  Score        : {report.score_label}")
        print(f"  Threshold    : {report.threshold:.4f}")
        print(f"  Pairs        : {report.n_pairs}  (detected: {report.n_detected})")
        print(f"{'-' * 55}")
        print(f"  Accuracy     : {report.accuracy:.4f}  ({report.accuracy * 100:.2f}%)")
        print(f"  FAR          : {report.far:.4f}")
        print(f"  FRR          : {report.frr:.4f}")
        print(f"  EER          : {report.eer:.4f}")
        print(f"{'-' * 55}")
        print(f"  Precision    : {report.precision:.4f}")
        print(f"  Recall       : {report.recall:.4f}")
        print(f"  F1-Score     : {report.f1:.4f}")
        print(f"  AUC-ROC      : {report.auc_roc:.4f}")
        print(f"{'=' * 55}\n")


class ReportPlotter:
    """Generates report plots from EvaluationReport objects."""

    PALETTE = {
        "facenet": "#4C72B0",
        "arcface": "#DD8452",
        "vggface": "#55A868",
    }

    @staticmethod
    def _color(model_name: str) -> str:
        return ReportPlotter.PALETTE.get(model_name.lower(), "#888888")

    @staticmethod
    def plot_roc(
        reports: List[EvaluationReport],
        output_path: str = "outputs/roc_curve.png",
    ) -> None:
        fig, ax = plt.subplots(figsize=(7, 6))
        ax.plot([0, 1], [0, 1], "k--", lw=1, label="Random (AUC=0.50)")

        for report in reports:
            color = ReportPlotter._color(report.model_name)
            ax.plot(
                report.fpr_curve,
                report.tpr_curve,
                label=f"{report.model_name.upper()} (AUC={report.auc_roc:.4f})",
                color=color,
                lw=2,
            )

            idx = np.argmin(np.abs(report.thresholds_roc - report.threshold))
            ax.scatter(
                report.fpr_curve[idx],
                report.tpr_curve[idx],
                marker="o",
                s=80,
                color=color,
                zorder=5,
            )

        ax.set_xlabel("False Positive Rate (FAR)", fontsize=12)
        ax.set_ylabel("True Positive Rate (1 - FRR)", fontsize=12)
        ax.set_title("ROC Curve - Face Verification", fontsize=14, fontweight="bold")
        ax.legend(fontsize=10)
        ax.grid(alpha=0.3)

        fig.tight_layout()
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_path, dpi=150)
        plt.close(fig)
        print(f"ROC curve saved -> {output_path}")

    @staticmethod
    def plot_far_frr(
        report: EvaluationReport,
        output_path: str = "outputs/far_frr_curve.png",
    ) -> None:
        thresholds = np.linspace(0.0, 1.0, 500)
        fars, frrs = [], []

        for threshold in thresholds:
            _, far, frr = compute_far_frr_at_threshold(
                report.scores, report.labels, threshold
            )
            fars.append(far)
            frrs.append(frr)

        eer_val, eer_threshold = find_eer(report.scores, report.labels)

        fig, ax = plt.subplots(figsize=(8, 5))
        color = ReportPlotter._color(report.model_name)

        ax.plot(thresholds, fars, label="FAR", color="crimson", lw=2)
        ax.plot(thresholds, frrs, label="FRR", color=color, lw=2)
        ax.axvline(
            eer_threshold,
            color="black",
            ls="--",
            lw=1.2,
            label=f"EER = {eer_val:.4f} (thr={eer_threshold:.3f})",
        )
        ax.axvline(
            report.threshold,
            color="green",
            ls=":",
            lw=1.5,
            label=f"Chosen thr = {report.threshold:.3f}",
        )

        ax.set_xlabel("Threshold", fontsize=12)
        ax.set_ylabel("Rate", fontsize=12)
        ax.set_title(
            f"FAR / FRR Trade-off - {report.model_name.upper()}",
            fontsize=14,
            fontweight="bold",
        )
        ax.legend(fontsize=10)
        ax.grid(alpha=0.3)

        fig.tight_layout()
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_path, dpi=150)
        plt.close(fig)
        print(f"FAR/FRR curve saved -> {output_path}")

    @staticmethod
    def plot_score_distribution(
        report: EvaluationReport,
        output_path: str = "outputs/score_distribution.png",
    ) -> None:
        same_scores = report.scores[report.labels == 1]
        diff_scores = report.scores[report.labels == 0]

        fig, ax = plt.subplots(figsize=(8, 5))
        bins = np.linspace(0, 1, 40)

        ax.hist(
            same_scores,
            bins=bins,
            alpha=0.6,
            color="steelblue",
            label="Same person",
            density=True,
        )
        ax.hist(
            diff_scores,
            bins=bins,
            alpha=0.6,
            color="tomato",
            label="Different people",
            density=True,
        )
        ax.axvline(
            report.threshold,
            color="black",
            ls="--",
            lw=1.5,
            label=f"Threshold = {report.threshold:.3f}",
        )

        ax.set_xlabel(report.score_label, fontsize=12)
        ax.set_ylabel("Density", fontsize=12)
        ax.set_title(
            f"Score Distribution - {report.model_name.upper()}",
            fontsize=14,
            fontweight="bold",
        )
        ax.legend(fontsize=10)
        ax.grid(alpha=0.3)

        fig.tight_layout()
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_path, dpi=150)
        plt.close(fig)
        print(f"Distribution plot saved -> {output_path}")

    @staticmethod
    def plot_confusion_matrix(
        report: EvaluationReport,
        output_path: str = "outputs/confusion_matrix.png",
    ) -> None:
        preds = (report.scores >= report.threshold).astype(int)
        matrix = confusion_matrix(report.labels, preds)

        fig, ax = plt.subplots(figsize=(5, 4))
        sns.heatmap(
            matrix,
            annot=True,
            fmt="d",
            cmap="Blues",
            xticklabels=["Different (0)", "Same (1)"],
            yticklabels=["Different (0)", "Same (1)"],
            ax=ax,
        )
        ax.set_xlabel("Predicted", fontsize=12)
        ax.set_ylabel("Actual", fontsize=12)
        ax.set_title(
            f"Confusion Matrix - {report.model_name.upper()}\n"
            f"(thr={report.threshold:.3f})",
            fontsize=13,
            fontweight="bold",
        )

        fig.tight_layout()
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_path, dpi=150)
        plt.close(fig)
        print(f"Confusion matrix saved -> {output_path}")

    @staticmethod
    def plot_model_comparison(
        reports: List[EvaluationReport],
        output_path: str = "outputs/model_comparison.png",
    ) -> None:
        metrics = ["accuracy", "far", "frr", "eer", "auc_roc"]
        labels = ["Accuracy", "FAR", "FRR", "EER", "AUC-ROC"]
        n_models = len(reports)
        x = np.arange(len(metrics))
        width = 0.8 / max(n_models, 1)

        fig, ax = plt.subplots(figsize=(10, 5))
        for idx, report in enumerate(reports):
            values = [getattr(report, metric) for metric in metrics]
            color = ReportPlotter._color(report.model_name)
            bars = ax.bar(
                x + idx * width - (n_models - 1) * width / 2,
                values,
                width,
                label=report.model_name.upper(),
                color=color,
                alpha=0.85,
            )
            ax.bar_label(bars, fmt="%.3f", fontsize=8, padding=2)

        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=11)
        ax.set_ylabel("Score", fontsize=12)
        ax.set_ylim(0, 1.15)
        ax.set_title("Model Comparison", fontsize=14, fontweight="bold")
        ax.legend(fontsize=10)
        ax.grid(axis="y", alpha=0.3)

        fig.tight_layout()
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_path, dpi=150)
        plt.close(fig)
        print(f"Model comparison saved -> {output_path}")

    @classmethod
    def plot_all(
        cls,
        reports: List[EvaluationReport],
        output_dir: str = "outputs/",
    ) -> None:
        root = output_dir.rstrip("/")
        cls.plot_roc(reports, f"{root}/roc_curve.png")
        cls.plot_model_comparison(reports, f"{root}/model_comparison.png")

        for report in reports:
            model_name = report.model_name
            cls.plot_score_distribution(
                report, f"{root}/{model_name}_score_distribution.png"
            )
            cls.plot_far_frr(report, f"{root}/{model_name}_far_frr.png")
            cls.plot_confusion_matrix(
                report, f"{root}/{model_name}_confusion_matrix.png"
            )


def threshold_sweep(
    scores: np.ndarray,
    labels: np.ndarray,
    thresholds: Optional[np.ndarray] = None,
) -> pd.DataFrame:
    """Compute Accuracy, FAR, and FRR across a threshold range."""
    if thresholds is None:
        thresholds = np.linspace(0.0, 1.0, 200)

    rows = []
    for threshold in thresholds:
        acc, far, frr = compute_far_frr_at_threshold(scores, labels, threshold)
        rows.append(
            {
                "threshold": threshold,
                "accuracy": acc,
                "far": far,
                "frr": frr,
            }
        )

    return pd.DataFrame(rows)

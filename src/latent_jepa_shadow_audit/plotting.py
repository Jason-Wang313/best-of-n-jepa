"""Regenerate plots from CSV artifacts."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


def plot_curves(csv_path: str | Path, out_path: str | Path, title: str) -> None:
    df = pd.read_csv(csv_path)
    real_col = "exact_selected_real" if "exact_selected_real" in df.columns else "exact_selected_real_mean"
    score_col = "exact_selected_score" if "exact_selected_score" in df.columns else "exact_selected_score_mean"
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(9.0, 3.6), constrained_layout=True)
    for scorer, group in df.groupby("scorer"):
        group = group.sort_values("N")
        axes[0].plot(group["N"], group[real_col], marker="o", label=scorer)
        axes[1].plot(group["N"], group[score_col], marker="o", label=scorer)
    axes[0].set_xscale("log", base=2)
    axes[1].set_xscale("log", base=2)
    axes[0].set_xlabel("N")
    axes[1].set_xlabel("N")
    axes[0].set_ylabel("Exact selected real utility")
    axes[1].set_ylabel("Exact selected latent score")
    axes[0].set_title("Real utility")
    axes[1].set_title("Latent score")
    axes[0].grid(True, alpha=0.25)
    axes[1].grid(True, alpha=0.25)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=min(4, max(1, len(labels))), fontsize=8)
    fig.suptitle(title)
    fig.savefig(out, dpi=180)
    plt.close(fig)


def plot_hallucination(csv_path: str | Path, out_path: str | Path, scorer: str, title: str) -> None:
    """Plot selected latent score and real utility for one scorer."""

    df = pd.read_csv(csv_path)
    group = df[df["scorer"] == scorer].sort_values("N")
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig, ax_real = plt.subplots(figsize=(6.2, 3.8), constrained_layout=True)
    ax_score = ax_real.twinx()
    real = group["exact_selected_real_mean"] if "exact_selected_real_mean" in group else group["exact_selected_real"]
    score = group["exact_selected_score_mean"] if "exact_selected_score_mean" in group else group["exact_selected_score"]
    ax_real.plot(group["N"], real, color="#b23a48", marker="o", label="selected real utility")
    ax_score.plot(group["N"], score, color="#2563eb", marker="s", label="selected latent score")
    ax_real.set_xscale("log", base=2)
    ax_real.set_xlabel("N")
    ax_real.set_ylabel("Real utility", color="#b23a48")
    ax_score.set_ylabel("Latent score", color="#2563eb")
    ax_real.grid(True, alpha=0.25)
    fig.suptitle(title)
    lines = ax_real.get_lines() + ax_score.get_lines()
    labels = [line.get_label() for line in lines]
    ax_real.legend(lines, labels, loc="best", fontsize=8)
    fig.savefig(out, dpi=180)
    plt.close(fig)


def plot_repair_comparison(
    csv_path: str | Path,
    out_path: str | Path,
    scorers: list[str],
    title: str,
) -> None:
    """Plot exact selected real utility curves for repair comparisons."""

    df = pd.read_csv(csv_path)
    real_col = "exact_selected_real_mean" if "exact_selected_real_mean" in df.columns else "exact_selected_real"
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(6.4, 3.9), constrained_layout=True)
    for scorer in scorers:
        group = df[df["scorer"] == scorer].sort_values("N")
        if group.empty:
            continue
        ax.plot(group["N"], group[real_col], marker="o", label=scorer)
    ax.set_xscale("log", base=2)
    ax.set_xlabel("N")
    ax.set_ylabel("Exact selected real utility")
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=8)
    fig.suptitle(title)
    fig.savefig(out, dpi=180)
    plt.close(fig)


def plot_tail_diagnostics(csv_path: str | Path, out_path: str | Path, title: str) -> None:
    """Plot tail rank correlation and latent-real tail gap by scorer."""

    df = pd.read_csv(csv_path)
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    tail_col = "tail_rank_correlation_mean" if "tail_rank_correlation_mean" in df.columns else "tail_rank_correlation"
    gap_col = "latent_tail_real_gap_mean" if "latent_tail_real_gap_mean" in df.columns else "latent_tail_real_gap"
    latest = df[df["N"] == df["N"].max()].sort_values("scorer")
    fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.8), constrained_layout=True)
    axes[0].bar(latest["scorer"], latest[tail_col], color="#3b82f6")
    axes[1].bar(latest["scorer"], latest[gap_col], color="#0f766e")
    axes[0].axhline(0.0, color="black", linewidth=0.8)
    axes[1].axhline(0.0, color="black", linewidth=0.8)
    axes[0].set_ylabel("Tail rank correlation")
    axes[1].set_ylabel("Tail real-utility uplift")
    for ax in axes:
        ax.tick_params(axis="x", rotation=45, labelsize=7)
        ax.grid(True, axis="y", alpha=0.2)
    fig.suptitle(title)
    fig.savefig(out, dpi=180)
    plt.close(fig)


def plot_exact_law_validation(csv_path: str | Path, out_path: str | Path, title: str) -> None:
    """Plot exact finite-pool selected utility against Monte Carlo estimates."""

    df = pd.read_csv(csv_path)
    exact_col = "exact_selected_real_mean" if "exact_selected_real_mean" in df.columns else "exact_selected_real"
    mc_col = "mc_selected_real_mean_mean" if "mc_selected_real_mean_mean" in df.columns else "mc_selected_real_mean"
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(4.4, 4.0), constrained_layout=True)
    ax.scatter(df[exact_col], df[mc_col], s=28, alpha=0.75)
    lo = float(min(df[exact_col].min(), df[mc_col].min()))
    hi = float(max(df[exact_col].max(), df[mc_col].max()))
    ax.plot([lo, hi], [lo, hi], color="black", linewidth=1.0)
    ax.set_xlabel("Exact finite-pool expectation")
    ax.set_ylabel("Monte Carlo estimate")
    ax.grid(True, alpha=0.25)
    fig.suptitle(title)
    fig.savefig(out, dpi=180)
    plt.close(fig)

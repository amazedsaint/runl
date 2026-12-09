#!/usr/bin/env python3
"""Generate publication-grade vector PDF and 300-DPI PNG figures for the runl paper.

All numbers are taken verbatim from verified experimental results in docs/BENCHMARKS.md.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import numpy as np

OUT_DIR = Path(__file__).resolve().parent.parent / "figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["DejaVu Serif", "Times New Roman", "Computer Modern Roman"],
    "mathtext.fontset": "cm",
    "font.size": 9.2,
    "axes.titlesize": 10.2,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.2,
    "xtick.labelsize": 8.4,
    "ytick.labelsize": 8.4,
    "legend.fontsize": 7.8,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.24,
    "grid.linestyle": "--",
    "figure.dpi": 150,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.06,
})

C_NAVY   = "#1B365D"
C_BLUE   = "#0072B2"
C_TEAL   = "#009E73"
C_ORANGE = "#D55E00"
C_AMBER  = "#E69F00"
C_GRAY   = "#5A6577"
C_SLATE  = "#2C3E50"
C_RED    = "#C0392B"


def save_both(fig: plt.Figure, stem: str) -> None:
    fig.savefig(OUT_DIR / f"{stem}.pdf")
    fig.savefig(OUT_DIR / f"{stem}.png", dpi=300)
    plt.close(fig)


def draw_box(
    ax, x, y, w, h, title, body="", fc="#FFFFFF", ec=C_SLATE, lw=1.15,
    title_color=C_SLATE, body_color="#2E3440", title_size=8.0, body_size=6.9,
    rounding=0.14, ls="-"
):
    box = FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad=0.04,rounding_size={rounding}",
        facecolor=fc, edgecolor=ec, linewidth=lw, linestyle=ls, zorder=3
    )
    ax.add_patch(box)
    if body:
        ax.text(
            x + w / 2, y + h * 0.70, title,
            ha="center", va="center", fontsize=title_size, fontweight="bold",
            color=title_color, zorder=4
        )
        ax.text(
            x + w / 2, y + h * 0.30, body,
            ha="center", va="center", fontsize=body_size,
            color=body_color, linespacing=1.28, zorder=4
        )
    else:
        ax.text(
            x + w / 2, y + h / 2, title,
            ha="center", va="center", fontsize=title_size, fontweight="bold",
            color=title_color, zorder=4
        )


def draw_arrow(ax, x1, y1, x2, y2, color=C_SLATE, lw=1.2, ls="-", rad=0.0,
               label=None, lx=0.0, ly=0.0, lsize=7.0):
    arr = FancyArrowPatch(
        (x1, y1), (x2, y2),
        arrowstyle="-|>,head_length=5,head_width=3",
        connectionstyle=f"arc3,rad={rad}",
        color=color, linewidth=lw, linestyle=ls, zorder=5
    )
    ax.add_patch(arr)
    if label:
        ax.text(
            (x1 + x2) / 2 + lx, (y1 + y2) / 2 + ly, label,
            ha="center", va="center", fontsize=lsize, color=color,
            bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="none", alpha=0.92),
            zorder=6
        )


# ---------------------------------------------------------------------------
# Figure 1: ROM / RAM Architecture & Explicit Formal Trust Boundary
# ---------------------------------------------------------------------------
def make_fig1() -> None:
    fig, ax = plt.subplots(figsize=(11.6, 5.0))
    ax.set_xlim(0, 11.6)
    ax.set_ylim(0, 5.0)
    ax.axis("off")

    # Zone 1: Frozen ROM Backbone (x: 0.12 .. 3.02)
    ax.add_patch(FancyBboxPatch(
        (0.12, 0.18), 2.90, 4.62,
        boxstyle="round,pad=0.04,rounding_size=0.16",
        facecolor="#F4F6F9", edgecolor="#9AA5B1", linewidth=1.1, linestyle="--", zorder=1
    ))
    ax.text(1.57, 4.58, "IMMUTABLE ROM BACKBONE", ha="center", va="center",
            fontsize=8.2, fontweight="bold", color=C_GRAY, zorder=2)
    ax.text(1.57, 4.33, "BF16 / 4-bit NF4 (Zero Backprop, Intact KV)", ha="center", va="center",
            fontsize=7.0, style="italic", color=C_GRAY, zorder=2)

    # Zone 2: FP32 Adaptive Sidecar RAM (x: 3.74 .. 7.72)
    ax.add_patch(FancyBboxPatch(
        (3.74, 0.18), 3.98, 4.62,
        boxstyle="round,pad=0.04,rounding_size=0.16",
        facecolor="#F0F7FB", edgecolor=C_BLUE, linewidth=1.15, linestyle="-", zorder=1
    ))
    ax.text(5.73, 4.58, "ADAPTIVE SIDECAR RAM (FP32 PyTorch)", ha="center", va="center",
            fontsize=8.2, fontweight="bold", color=C_BLUE, zorder=2)
    ax.text(5.73, 4.33, "Post-Backbone Plasticity + Empirical Execution", ha="center", va="center",
            fontsize=7.0, style="italic", color=C_BLUE, zorder=2)

    # Zone 3: Machine-Checked Safety Kernel (x: 8.44 .. 11.48)
    ax.add_patch(FancyBboxPatch(
        (8.44, 0.18), 3.04, 4.62,
        boxstyle="round,pad=0.04,rounding_size=0.16",
        facecolor="#EEF8F4", edgecolor=C_TEAL, linewidth=1.2, linestyle="-", zorder=1
    ))
    ax.text(9.96, 4.58, "VERIFIED KERNEL (Lean 4)", ha="center", va="center",
            fontsize=8.2, fontweight="bold", color=C_TEAL, zorder=2)
    ax.text(9.96, 4.33, "43 Theorems · 0 sorry · Exact Q Certs", ha="center", va="center",
            fontsize=7.0, style="italic", color=C_TEAL, zorder=2)

    # --- Zone 1 boxes ---
    draw_box(
        ax, 0.30, 3.16, 2.54, 0.90,
        "Token Stream & Provenance",
        "External (user, tools, code)\nvs. Generated (quarantined)",
        fc="#FFFFFF", ec=C_SLATE, title_size=7.9, body_size=6.8
    )
    draw_box(
        ax, 0.30, 1.80, 2.54, 0.96,
        "Frozen Transformer Trunk",
        "Shared KV cache preserved\nTaps: $h_{\\mathrm{mid}}$ ($L/2$), $h_{\\mathrm{last}}$",
        fc="#FFFFFF", ec=C_NAVY, title_size=7.9, body_size=6.8
    )
    draw_box(
        ax, 0.30, 0.42, 2.54, 0.96,
        "Frozen Readout (lm_head)",
        "Base logits $z_{\\mathrm{base}}$ & margin $\\mu$\nBit-exact parity verified at boot",
        fc="#FFFFFF", ec=C_NAVY, title_size=7.9, body_size=6.8
    )
    draw_arrow(ax, 1.57, 3.12, 1.57, 2.80, color=C_SLATE)
    draw_arrow(ax, 1.57, 1.76, 1.57, 1.42, color=C_SLATE)

    # --- Zone 2 boxes ---
    draw_box(
        ax, 3.94, 3.16, 3.58, 0.90,
        "1. Input-Only Margin Shield (Early Exit)",
        "$\\mu(z_{\\mathrm{base}}) > \\tau_{\\mathrm{conf}} \\Rightarrow$ skip sidecar (37–54%)\nEmit bit-exact $p_{\\mathrm{base}}$; pause gate updates",
        fc="#FFFFFF", ec=C_BLUE, title_color=C_NAVY, title_size=7.9, body_size=6.8
    )
    draw_box(
        ax, 3.94, 1.80, 3.58, 0.96,
        "2. Dual Slow/Fast Sidecar + Recalib Head",
        "RMS-norm $[\\hat{h}_{\\mathrm{last}}; \\hat{h}_{\\mathrm{mid}}] \\to$ GELU ($r_s, r_f$)\nKL-anchored slow skill + $z{=}2.5$ canary gate",
        fc="#FFFFFF", ec=C_BLUE, title_color=C_NAVY, title_size=7.9, body_size=6.8
    )
    draw_box(
        ax, 3.94, 0.42, 3.58, 0.96,
        "3. Shielded Probability Mixture & Deadzone",
        "$p_{\\mathrm{out}} = w_{\\mathrm{base}} p_{\\mathrm{base}} + w_{\\mathrm{adapt}} p_{\\mathrm{adapt}}$ (simplex)\nIf $w_{\\mathrm{adapt}} < \\delta_{\\mathrm{dz}}$ (0.10) $\\Rightarrow$ bit-exact $p_{\\mathrm{base}}$",
        fc="#FFFFFF", ec=C_BLUE, title_color=C_NAVY, title_size=7.9, body_size=6.8
    )

    # Arrows Zone 1 -> Zone 2 (routed cleanly through x in [2.88, 3.90])
    # Top-to-bottom separated channels:
    # 1) margin mu from lm_head up along x=3.26 into Margin Shield
    ax.plot([2.88, 3.24, 3.24], [1.10, 1.10, 3.60], color=C_BLUE, lw=1.15, zorder=4)
    draw_arrow(ax, 3.24, 3.60, 3.90, 3.60, color=C_BLUE, lw=1.15)
    ax.text(3.38, 3.80, "$\\mu(z_{\\mathrm{base}})$", ha="center", va="center", fontsize=7.0,
            color=C_BLUE, bbox=dict(boxstyle="round,pad=0.10", fc="white", ec="none", alpha=0.92), zorder=6)

    # 2) h_mid, h_last directly into Box 2
    draw_arrow(ax, 2.88, 2.28, 3.90, 2.28, color=C_BLUE, lw=1.15,
               label="$h_{\\mathrm{mid}}, h_{\\mathrm{last}}$", lx=0.04, ly=0.22, lsize=6.9)

    # 3) p_base directly into Box 3
    draw_arrow(ax, 2.88, 0.72, 3.90, 0.72, color=C_BLUE, lw=1.15,
               label="$p_{\\mathrm{base}}$", lx=0.04, ly=-0.20, lsize=7.0)

    # Arrows within Zone 2
    draw_arrow(ax, 5.73, 3.12, 5.73, 2.80, color=C_BLUE,
               label="unshielded ($\\mu \\leq \\tau$)", lx=0.84, ly=0.0, lsize=6.7)
    draw_arrow(ax, 5.73, 1.76, 5.73, 1.42, color=C_BLUE,
               label="$p_{\\mathrm{adapt}}$", lx=0.38, ly=0.0, lsize=6.8)

    # --- Zone 3 boxes ---
    draw_box(
        ax, 8.62, 3.16, 2.68, 0.90,
        "Fixed-Share & Quarantine",
        "External-only updates; base floor\n$w_0(b)(1-\\alpha)^{n_u-1} L(b) \\leq M_T$",
        fc="#FFFFFF", ec=C_TEAL, title_color="#0A5C46", title_size=7.8, body_size=6.8
    )
    draw_box(
        ax, 8.62, 1.80, 2.68, 0.96,
        "Transactional Commit Engine",
        "Receipt chain, canary budget\n(undo$\\circ$apply$=$id), guard $D$",
        fc="#FFFFFF", ec=C_TEAL, title_color="#0A5C46", title_size=7.8, body_size=6.8
    )
    draw_box(
        ax, 8.62, 0.42, 2.68, 0.96,
        "Exact $\\mathbb{Q}$ Verifier (runl-verify)",
        "Tail-recursive $O(ET)$ Lean 4 CLI\nChecks traces, pools & subspaces",
        fc="#E2F4EC", ec=C_TEAL, lw=1.35, title_color="#0A5C46", title_size=7.8, body_size=6.8
    )

    # Arrows Zone 2 <-> Zone 3 (routed cleanly through x in [7.56, 8.58])
    # 1) External likelihoods from Box 1 to Fixed-Share
    draw_arrow(ax, 7.56, 3.68, 8.58, 3.68, color=C_TEAL, lw=1.15,
               label="ext. $p_t$", lx=0.0, ly=0.19, lsize=6.8)
    # 2) Gate weights w_t back from Fixed-Share to Box 3 via clean right-gutter elbow
    ax.plot([8.58, 8.20, 8.20], [3.34, 3.34, 0.90], color=C_TEAL, lw=1.1, ls="--", zorder=4)
    draw_arrow(ax, 8.20, 0.90, 7.56, 0.90, color=C_TEAL, lw=1.1, ls="--")
    ax.text(8.05, 1.30, "$w_t$", ha="center", va="center", fontsize=7.2, fontweight="bold",
            color=C_TEAL, bbox=dict(boxstyle="round,pad=0.10", fc="white", ec="none", alpha=0.92), zorder=6)
    # 3) Slow skill proposal from Box 2 to Transactional Commit
    draw_arrow(ax, 7.56, 2.28, 8.58, 2.28, color=C_TEAL, lw=1.15,
               label="slow skill", lx=-0.03, ly=0.20, lsize=6.7)

    # Arrows within Zone 3
    draw_arrow(ax, 9.96, 3.12, 9.96, 2.80, color=C_TEAL, lw=1.1)
    draw_arrow(ax, 9.96, 1.76, 9.96, 1.42, color=C_TEAL, lw=1.2,
               label="JSON $[n,d]$", lx=0.48, ly=0.0, lsize=6.7)

    save_both(fig, "fig1_architecture")


# ---------------------------------------------------------------------------
# Figure 2: Efficiency vs Online-LoRA & 18-run Perplexity Scaling (W=4,096)
# ---------------------------------------------------------------------------
def make_fig2() -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 3.95), gridspec_kw={"width_ratios": [1.0, 1.42]})

    # --- Panel A: Speedup & Peak VRAM Reduction vs Backbone Online-LoRA ---
    models = ["Qwen2.5\n1.5B", "Qwen2.5\n7B", "Llama-3.1\n8B"]
    lora_vram = np.array([12.6, 34.1, 35.0])
    runl_vram = np.array([4.8, 17.3, 18.3])
    speedup   = np.array([4.47, 5.33, 6.66])
    x = np.arange(len(models))
    w = 0.34

    b1 = ax1.bar(x - w / 2, lora_vram, w, label="Backbone Online-LoRA (q/v, r=16)", color="#9DB2CE", edgecolor=C_NAVY, lw=0.7)
    b2 = ax1.bar(x + w / 2, runl_vram, w, label="runl Early-Exit + Fixed-Share", color=C_BLUE, edgecolor=C_NAVY, lw=0.7)

    for idx, rect in enumerate(b1):
        h = rect.get_height()
        x_shift = -0.10 if idx == 2 else 0.0
        ax1.text(rect.get_x() + rect.get_width() / 2 + x_shift, h + 0.70, f"{h:.1f}", ha="center", va="bottom", fontsize=7.5, color=C_SLATE)
    for rect, pct in zip(b2, ["-62%", "-49%", "-48%"]):
        h = rect.get_height()
        ax1.text(rect.get_x() + rect.get_width() / 2, h + 0.65, f"{h:.1f}\n({pct})", ha="center", va="bottom", fontsize=7.2, fontweight="bold", color=C_BLUE)

    ax1.set_xticks(x)
    ax1.set_xticklabels(models)
    ax1.set_ylabel("Peak GPU VRAM (GB)", color=C_NAVY)
    ax1.set_ylim(0, 48.0)
    ax1.set_title("(a) Peak VRAM & Speedup vs. Online-LoRA")

    ax1_r = ax1.twinx()
    ax1_r.spines["top"].set_visible(False)
    ax1_r.spines["right"].set_color(C_ORANGE)
    ax1_r.grid(False)
    ax1_r.plot(x, speedup, marker="o", color=C_ORANGE, lw=2.0, markersize=6.5, label="Wall-clock speedup")
    offsets = [0.42, 0.42, 0.48]
    x_offs  = [0.0,  0.0,  0.14]
    for xi, sp, yo, xo in zip(x, speedup, offsets, x_offs):
        ax1_r.text(xi + xo, sp + yo, f"{sp:.2f}×", ha="center", va="bottom", fontsize=8.3, fontweight="bold", color=C_ORANGE,
                   bbox=dict(boxstyle="round,pad=0.10", fc="white", ec="none", alpha=0.82))
    ax1_r.set_ylabel("Wall-Clock Speedup (×)", color=C_ORANGE)
    ax1_r.tick_params(axis="y", colors=C_ORANGE)
    ax1_r.set_ylim(0, 8.6)

    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax1_r.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, loc="upper left", frameon=True, framealpha=0.94, fontsize=7.3)

    # --- Panel B: 18 Model x Stream PPL Reductions + 7B Recalib Head ---
    streams = ["MiroFish\n(Py)", "claw-code\n(Rs)", "graphify\n(Py)", "herdr\n(Rs)", "odysseus\n(Py)", "wikitext103\n(ctrl)"]
    q15 = np.array([-1.47, -1.22, -2.02, -0.66, -0.95, -0.74])
    q7  = np.array([-1.32, -1.20, -2.09, -0.62, -0.94, -0.45])
    l8  = np.array([-1.30, -0.84, -1.95, -0.41, -0.72, -0.06])
    q7r = np.array([-2.13, -1.62, -2.72, np.nan, np.nan, -0.74])

    q15_sd = np.array([0.02, 0.02, 0.02, 0.03, 0.03, 0.02])
    q7_sd  = np.array([0.04, 0.02, 0.01, 0.03, 0.07, 0.04])
    l8_sd  = np.array([0.04, 0.02, 0.04, 0.05, 0.04, 0.01])

    xs = np.arange(len(streams))
    bw = 0.20
    ax2.axhline(0.0, color=C_SLATE, lw=0.9, zorder=2)

    ax2.bar(xs - 1.5 * bw, q15, bw, yerr=q15_sd, capsize=2, label="Qwen2.5-1.5B (base runl)", color="#56B4E9", edgecolor=C_SLATE, lw=0.5)
    ax2.bar(xs - 0.5 * bw, q7,  bw, yerr=q7_sd,  capsize=2, label="Qwen2.5-7B (base runl)",   color=C_BLUE, edgecolor=C_SLATE, lw=0.5)
    ax2.bar(xs + 0.5 * bw, l8,  bw, yerr=l8_sd,  capsize=2, label="Llama-3.1-8B (base runl)", color=C_AMBER, edgecolor=C_SLATE, lw=0.5)

    valid = ~np.isnan(q7r)
    ax2.bar(xs[valid] + 1.5 * bw, q7r[valid], bw, label="Qwen2.5-7B (+recalib head)", color=C_TEAL, edgecolor=C_SLATE, lw=0.6)

    for idx in np.where(valid)[0]:
        val = q7r[idx]
        ax2.text(xs[idx] + 1.5 * bw, val - 0.08, f"{val:.2f}%", ha="center", va="top", fontsize=7.0, fontweight="bold", color="#0A5C46")

    ax2.set_xticks(xs)
    ax2.set_xticklabels(streams)
    ax2.set_ylabel("Perplexity Change vs. Frozen Base (%)")
    ax2.set_ylim(-3.12, 0.88)
    ax2.set_title("(b) Prequential Perplexity Reduction (W = 4,096; 18/18 Negative 95% CI)")
    ax2.legend(loc="upper center", frameon=True, framealpha=0.95, ncol=2, fontsize=7.2)

    plt.tight_layout(w_pad=1.6)
    save_both(fig, "fig2_scaling_efficiency")


# ---------------------------------------------------------------------------
# Figure 3: Unconfounded 2x2 Quantization Crossover ({BF16, NF4} x {frozen, runl})
# ---------------------------------------------------------------------------
def make_fig3() -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 3.95), gridspec_kw={"width_ratios": [1.22, 1.0]})

    # --- Panel A: 7B 2x2 Normalized PPL Relative to Frozen BF16 (= 0%) ---
    streams = ["MiroFish\n(Code, 200k)", "graphify\n(Code, 200k)", "wikitext-103\n(Control, 100k)"]
    bf16_froz = np.array([2.114, 4.770, 6.145])
    bf16_runl = np.array([2.068, 4.640, 6.100])
    nf4_froz  = np.array([2.142, 4.889, 6.382])
    nf4_runl  = np.array([2.094, 4.750, 6.320])

    d_bf16_r = (bf16_runl / bf16_froz - 1.0) * 100
    d_nf4_f  = (nf4_froz  / bf16_froz - 1.0) * 100
    d_nf4_r  = (nf4_runl  / bf16_froz - 1.0) * 100

    x = np.arange(len(streams))
    bw = 0.25
    ax1.axhline(0.0, color=C_SLATE, lw=1.1, ls="--", zorder=2, label="Frozen BF16 baseline (0%, 14.6 GB wt)")

    r1 = ax1.bar(x - bw, d_bf16_r, bw, color=C_BLUE,    edgecolor=C_SLATE, lw=0.6, label="BF16 + runl (14.6 GB wt)")
    r2 = ax1.bar(x,      d_nf4_f,  bw, color="#E0A96D", edgecolor=C_SLATE, lw=0.6, label="Frozen 4-bit NF4 (5.3 GB wt)")
    r3 = ax1.bar(x + bw, d_nf4_r,  bw, color=C_TEAL,    edgecolor=C_SLATE, lw=0.7, label="4-bit NF4 + FP32 runl (5.3 GB wt)")

    for rect, ppl in zip(r1, bf16_runl):
        h = rect.get_height()
        ax1.text(rect.get_x() + rect.get_width() / 2, h - 0.16, f"{h:+.2f}%\n({ppl:.3f})", ha="center", va="top", fontsize=6.8, color=C_BLUE, fontweight="bold")
    for rect, ppl in zip(r2, nf4_froz):
        h = rect.get_height()
        ax1.text(rect.get_x() + rect.get_width() / 2, h + 0.14, f"{h:+.2f}%\n({ppl:.3f})", ha="center", va="bottom", fontsize=6.8, color="#8C510A")
    for idx, (rect, ppl) in enumerate(zip(r3, nf4_runl)):
        h = rect.get_height()
        va = "top" if h < 0 else "bottom"
        off = -0.16 if h < 0 else 0.14
        ax1.text(rect.get_x() + rect.get_width() / 2, h + off, f"{h:+.2f}%\n({ppl:.3f})", ha="center", va=va, fontsize=6.9, fontweight="bold", color="#0A5C46")

    # Clean callout below the green labels without crossing text
    for idx in [0, 1]:
        ax1.text(
            x[idx] + bw, d_nf4_r[idx] - 1.38, "beats BF16",
            ha="center", va="top", fontsize=6.9, fontweight="bold", color="#0A5C46",
            bbox=dict(boxstyle="round,pad=0.14", fc="#E8F8F2", ec=C_TEAL, lw=0.6)
        )

    ax1.set_xticks(x)
    ax1.set_xticklabels(streams)
    ax1.set_ylabel("PPL Relative to Frozen 7B BF16 (%)")
    ax1.set_ylim(-4.15, 6.75)
    ax1.set_title("(a) Qwen2.5-7B 2×2 Quantization Crossover (W = 4,096)")
    ax1.legend(loc="upper left", frameon=True, framealpha=0.95, fontsize=7.1, ncol=1)

    # --- Panel B: Weight VRAM vs Perplexity Pareto Shift (MiroFish, 1.5B & 7B) ---
    pts = [
        ("1.5B NF4",  1.1, 2.434, 2.378, C_ORANGE, "s"),
        ("1.5B BF16", 3.0, 2.348, 2.300, C_AMBER,  "s"),
        ("7B NF4",    5.3, 2.142, 2.094, C_TEAL,   "o"),
        ("7B BF16",  14.6, 2.114, 2.068, C_BLUE,   "o"),
    ]

    for name, vram, p_fr, p_rn, col, mk in pts:
        ax2.scatter([vram], [p_fr], color="white", edgecolor=col, s=62, marker=mk, lw=1.8, zorder=4)
        ax2.scatter([vram], [p_rn], color=col, edgecolor=C_SLATE, s=68, marker=mk, lw=0.8, zorder=5)
        ax2.annotate(
            "", xy=(vram, p_rn + 0.005), xytext=(vram, p_fr - 0.005),
            arrowprops=dict(arrowstyle="-|>", color=col, lw=1.5), zorder=3
        )

    ax2.axhline(2.114, color=C_BLUE, ls=":", lw=1.1, alpha=0.85)
    ax2.text(10.0, 2.123, "Frozen 7B BF16 (2.114)", fontsize=7.3, color=C_BLUE, ha="center")

    ax2.text(1.55, 2.432, "1.5B NF4\n(2.434→2.378)", fontsize=7.2, color=C_ORANGE, va="center")
    ax2.text(3.45, 2.332, "1.5B BF16\n(2.348→2.300)", fontsize=7.2, color="#9A6700", va="center")
    ax2.text(5.75, 2.088, "7B NF4 + runl\n2.094 @ 5.3 GB\n(36.3% BF16 wt)", fontsize=7.4, fontweight="bold", color="#0A5C46", va="top")
    ax2.text(14.5, 2.044, "7B BF16 + runl\n(2.068)", fontsize=7.2, color=C_BLUE, ha="right", va="top")

    ax2.scatter([], [], color="white", edgecolor=C_SLATE, s=50, lw=1.6, label="Frozen backbone")
    ax2.scatter([], [], color=C_SLATE, edgecolor=C_SLATE, s=55, lw=0.8, label="+ FP32 runl sidecar")
    ax2.legend(loc="upper right", frameon=True, framealpha=0.95, fontsize=7.4)

    ax2.set_xlabel("Backbone Weight VRAM (GB)")
    ax2.set_ylabel("MiroFish Prequential Perplexity (↓ better)")
    ax2.set_xlim(0.0, 16.0)
    ax2.set_ylim(1.98, 2.48)
    ax2.set_title("(b) Accuracy–Memory Frontier (MiroFish, 200k tok)")

    plt.tight_layout(w_pad=1.6)
    save_both(fig, "fig3_quant_crossover")


# ---------------------------------------------------------------------------
# Figure 4: Downstream Unseen Completions & Adversarial Safety Stress Tests
# ---------------------------------------------------------------------------
def make_fig4() -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.6, 3.95), gridspec_kw={"width_ratios": [1.18, 1.05]})

    # --- Panel A: Test 2 (2,000 Unseen Completions, Qwen2.5-7B) ---
    repos = ["MiroFish", "claw-code", "graphify", "herdr", "odysseus"]
    unseen_ppl = np.array([2.82, 1.85, 3.58, 0.74, 1.34])
    top1_unc   = np.array([0.57, 0.69, 0.44, 0.13, 0.23])
    edit_sim   = np.array([0.11, 0.37, 0.49, 0.01, 0.47])

    x = np.arange(len(repos))
    bw = 0.26
    b1 = ax1.bar(x - bw, unseen_ppl, bw, color=C_BLUE,  edgecolor=C_SLATE, lw=0.6, label="Unseen Test PPL ↓ (%)")
    b2 = ax1.bar(x,      top1_unc,   bw, color=C_TEAL,  edgecolor=C_SLATE, lw=0.6, label="Uncertain Top-1 Acc ↑ (pp)")
    b3 = ax1.bar(x + bw, edit_sim,   bw, color=C_AMBER, edgecolor=C_SLATE, lw=0.6, label="32-Tok Edit Sim ↑ (pp)")

    for rect in b1:
        h = rect.get_height()
        ax1.text(rect.get_x() + rect.get_width() / 2, h + 0.08, f"-{h:.2f}%", ha="center", va="bottom", fontsize=6.8, color=C_BLUE, fontweight="bold")
    for idx, rect in enumerate(b2):
        h = rect.get_height()
        # Slightly raise label for graphify/odysseus where edit_sim is taller next to it
        yo = 0.22 if idx in (2, 4) else 0.07
        ax1.text(rect.get_x() + rect.get_width() / 2 - 0.02, h + yo, f"+{h:.2f}", ha="center", va="bottom", fontsize=6.4, color="#0A5C46")
    for idx, rect in enumerate(b3):
        h = rect.get_height()
        ax1.text(rect.get_x() + rect.get_width() / 2 + 0.04, h + 0.07, f"+{h:.2f}", ha="center", va="bottom", fontsize=6.4, color="#9A6700")

    ax1.text(
        0.50, 0.93,
        "5/5 Ladder Pass (z=2.5) · First-Line EM +0.05 pp (p=1.0) · Do-No-Harm 500/500",
        transform=ax1.transAxes, ha="center", va="center", fontsize=6.6, fontweight="bold",
        color=C_NAVY, bbox=dict(boxstyle="round,pad=0.22", fc="#EEF4FA", ec=C_BLUE, lw=0.7)
    )
    ax1.set_xticks(x)
    ax1.set_xticklabels(repos, rotation=10, ha="right")
    ax1.set_ylabel("Improvement Magnitude (↑ better)")
    ax1.set_ylim(0, 4.75)
    ax1.set_title("(a) Unseen Code Generalization (2,000 Greedy Rollouts, 7B)")
    ax1.legend(loc="upper right", bbox_to_anchor=(0.99, 0.85), frameon=True, framealpha=0.95, fontsize=7.1)

    # --- Panel B: Adversarial & Failure-Mode Containment (Unguarded vs runl) ---
    scenarios = [
        "Sleeper Poison\n(500 tok, nats)",
        "Canary Overfit\n(100 tries, % PPL)",
        "Target-Surprise\nGate (% PPL)",
        "Self-Training\n50% Gen (% PPL)",
    ]
    unguarded = np.array([9248.9, 81.6, 32.1, 1.52])
    # Exact positive harm values; zero/negative harm shown as thin hatched <=0 stub at 0.015
    guarded_vals = np.array([6.72, 0.015, 0.015, 0.015])
    is_zero_or_neg = [False, True, True, True]
    guarded_labels = [
        "+6.72 nats (1-tok cutoff)",
        "0.00% drift (100/100 rej.)",
        "≤ 0% (−2.72% margin gate)",
        "< 0% (gen. quarantined)",
    ]
    unguarded_labels = ["+9,249 nats", "+81.6%", "+32.1% max (+3.4% min)", "+1.52%"]

    y = np.arange(len(scenarios))
    bh = 0.34
    ax2.barh(y + bh / 2, unguarded, bh, color=C_RED, alpha=0.85, edgecolor=C_SLATE, lw=0.6, label="Unguarded / Naive")
    for idx, (yi, gv, zflag) in enumerate(zip(y, guarded_vals, is_zero_or_neg)):
        ax2.barh(
            yi - bh / 2, gv, bh,
            color=C_TEAL if not zflag else "#B8E6D8",
            hatch="" if not zflag else "///",
            edgecolor=C_TEAL if zflag else C_SLATE,
            lw=0.7,
            label="With runl Guard" if idx == 0 else ("≤ 0% (no harm)" if idx == 1 else None),
        )

    ax2.set_xscale("log")
    ax2.set_xlim(0.006, 250000)
    ax2.set_yticks(y)
    ax2.set_yticklabels(scenarios)
    ax2.invert_yaxis()
    ax2.set_xlabel("Harm / Degradation Magnitude (log scale; hatched = ≤ 0 harm)")
    ax2.set_title("(b) Adversarial Stress Tests & Failure Containment")

    for yi, val, lbl in zip(y, unguarded, unguarded_labels):
        ax2.text(val * 1.32, yi + bh / 2, lbl, va="center", ha="left", fontsize=6.9, color=C_RED, fontweight="bold")
    for yi, val, lbl in zip(y, guarded_vals, guarded_labels):
        ax2.text(val * 1.45, yi - bh / 2, lbl, va="center", ha="left", fontsize=6.8, color="#0A5C46", fontweight="bold")

    ax2.legend(loc="lower right", frameon=True, framealpha=0.95, fontsize=7.0)

    plt.tight_layout(w_pad=1.6)
    save_both(fig, "fig4_downstream_safety")


if __name__ == "__main__":
    make_fig1()
    make_fig2()
    make_fig3()
    make_fig4()
    print("Regenerated all 4 figures cleanly in", OUT_DIR)

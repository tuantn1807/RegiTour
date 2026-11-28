#!/usr/bin/env python3
"""
Generate publication-grade architectural diagram for RA-HE-DLinear.
Outputs both PDF (vector) and PNG (300 DPI) to paper/figures/.
Strictly architectural: Focuses on model design, tensor flow, mathematical operations,
and theoretical safeguards WITHOUT mixing in post-hoc empirical results.
"""

from pathlib import Path
import matplotlib.pyplot as plt
import matplotlib.patches as patches

FIGURES_DIR = Path("paper/figures")
FIGURES_DIR.mkdir(parents=True, exist_ok=True)


def draw_card(ax, x, y, w, h, title, subtitle="", bg="#FFFFFF", border="#2563EB", lw=1.3, rx=0.02,
              title_color="#0F172A", title_size=9.2, sub_size=7.8):
    box = patches.FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad=0.012,rounding_size={rx}",
        ec=border, fc=bg, lw=lw, zorder=2
    )
    ax.add_patch(box)
    if subtitle:
        ax.text(x + w / 2, y + h * 0.74, title, ha="center", va="center", weight="bold", color=title_color, fontsize=title_size, zorder=3)
        ax.text(x + w / 2, y + h * 0.33, subtitle, ha="center", va="center", color="#334155", fontsize=sub_size, linespacing=1.25, zorder=3)
    else:
        ax.text(x + w / 2, y + h / 2, title, ha="center", va="center", weight="bold", color=title_color, fontsize=title_size, zorder=3)


def draw_arrow(ax, x1, y1, x2, y2, label="", color="#475569", lw=1.5, mutation_scale=10, label_pos=0.5, label_offset=0.015, label_bg=True):
    ax.annotate(
        "", xy=(x2, y2), xytext=(x1, y1),
        arrowprops=dict(arrowstyle="-|>", color=color, lw=lw, mutation_scale=mutation_scale),
        zorder=4
    )
    if label:
        mx = x1 + (x2 - x1) * label_pos
        my = y1 + (y2 - y1) * label_pos + label_offset
        bbox_dict = dict(boxstyle="round,pad=0.18", fc="white", ec="#CBD5E1", lw=0.6, alpha=0.95) if label_bg else None
        ax.text(mx, my, label, ha="center", va="center", fontsize=7.6, color="#0F172A", weight="bold",
                bbox=bbox_dict, zorder=5)


def draw_elbow_arrow(ax, points, label="", color="#475569", lw=1.5, mutation_scale=10, label_idx=1, label_offset=0.015):
    for i in range(len(points) - 1):
        p1 = points[i]
        p2 = points[i + 1]
        is_last = (i == len(points) - 2)
        if is_last:
            ax.annotate(
                "", xy=p2, xytext=p1,
                arrowprops=dict(arrowstyle="-|>", color=color, lw=lw, mutation_scale=mutation_scale),
                zorder=4
            )
        else:
            ax.plot([p1[0], p2[0]], [p1[1], p2[1]], color=color, lw=lw, zorder=4)

    if label and len(points) >= 2:
        p1 = points[label_idx - 1]
        p2 = points[label_idx]
        mx = (p1[0] + p2[0]) / 2
        my = (p1[1] + p2[1]) / 2 + label_offset
        ax.text(mx, my, label, ha="center", va="center", fontsize=7.6, color="#0F172A", weight="bold",
                bbox=dict(boxstyle="round,pad=0.18", fc="white", ec="#CBD5E1", lw=0.6, alpha=0.95), zorder=5)


def generate_architecture():
    # 13.5 x 7.5 aspect ratio: wide, spacious, elegant
    fig, ax = plt.subplots(figsize=(13.6, 7.5), dpi=300)
    ax.set_xlim(0, 1.0)
    ax.set_ylim(0, 1.0)
    ax.axis("off")

    # Clean modern color palette
    c_input_bg = "#F8FAFC"
    c_temp_bg = "#FFFBEB"
    c_temp_bd = "#D97706"
    c_spatial_bg = "#EEF2FF"
    c_spatial_bd = "#4F46E5"
    c_regime_bg = "#FDF2F8"
    c_regime_bd = "#DB2777"
    c_fusion_bg = "#F5F3FF"
    c_fusion_bd = "#7C3AED"
    c_cons_bg = "#ECFDF5"
    c_cons_bd = "#059669"
    c_conf_bg = "#F0FDF4"
    c_conf_bd = "#16A34A"
    c_out_bg = "#F8FAFC"
    c_out_bd = "#0F172A"

    # =========================================================================
    # 1. MULTI-SOURCE INPUTS (Left: x = 0.02 to 0.23)
    # =========================================================================
    input_box = patches.FancyBboxPatch(
        (0.018, 0.03), 0.215, 0.94,
        boxstyle="round,pad=0.01,rounding_size=0.025",
        ec="#94A3B8", fc="#F8FAFC", lw=1.4, linestyle="--"
    )
    ax.add_patch(input_box)
    ax.text(0.125, 0.945, "1. MULTI-SOURCE INPUTS", ha="center", va="center", weight="bold", color="#334155", fontsize=9.8)

    draw_card(ax, 0.028, 0.68, 0.195, 0.23,
              "Target Tourism Series",
              "Endogenous panel: $\\mathbf{Y}_{t-L+1:t}$\n"
              "Dual targets: Arrivals $Y^{\\mathrm{arr}}$ & Stays $Y^{\\mathrm{nig}}$\n"
              "Lookback: $L=24$m (Monthly) / $4$y (Annual)",
              c_input_bg, "#0284C7", rx=0.02)

    draw_card(ax, 0.028, 0.37, 0.195, 0.25,
              "Future Calendar Covariates",
              "Deterministic features: $\\mathbf{x}^{\\mathrm{fut}}_{t+1:t+H}$\n"
              "Holidays, weekends, bridge days, events\n"
              "Horizon: $H=12$m (Monthly) / $1$y (Annual)",
              c_input_bg, "#0284C7", rx=0.02)

    draw_card(ax, 0.028, 0.06, 0.195, 0.25,
              "Past Exogenous Indicators",
              "Macro covariates: $\\mathbf{X}^{\\mathrm{past}}_{t-L+1:t}$\n"
              "HICP lodging inflation, health stringency,\n"
              "GDP growth, unemployment, exchange rates\n"
              "(Prefix-only window, causal)",
              c_input_bg, "#0284C7", rx=0.02)

    # =========================================================================
    # 2. HMM REGIME CONDITIONING (Top-Center: x = 0.28 to 0.63)
    # =========================================================================
    draw_card(ax, 0.28, 0.81, 0.35, 0.16,
              "2. Causal HMM Regime Conditioning",
              "Gaussian HMM ($K=3$: Tranquil, Shock, Recovery) on macro $\\mathbf{u}_t^{(o)}$\n"
              "Forward-filtered causal state: $\\hat{s}_o = \\arg\\max_k \\alpha_o^{(o)}(k)$\n"
              "Learned regime embedding: $\\mathbf{e}_r = \\mathbf{E}_{\\hat{s}_o, :} \\in \\mathbb{R}^8$ (Parametric lookup)",
              c_regime_bg, c_regime_bd, rx=0.025, title_color="#9D174D", title_size=9.2, sub_size=7.6)

    # =========================================================================
    # 3. REGIME-AWARE TEMPORAL CORE (Center: x = 0.27 to 0.64)
    # =========================================================================
    temp_box = patches.FancyBboxPatch(
        (0.27, 0.18), 0.37, 0.59,
        boxstyle="round,pad=0.012,rounding_size=0.03",
        ec=c_temp_bd, fc=c_temp_bg, lw=1.6, linestyle="--"
    )
    ax.add_patch(temp_box)
    ax.text(0.455, 0.745, "3. REGIME-AWARE TEMPORAL CORE (RA-Exo-DLinear)", ha="center", va="center", weight="bold", color="#B45309", fontsize=9.8)

    draw_card(ax, 0.285, 0.575, 0.34, 0.145,
              "Linear Trend-Seasonal Decomposition",
              "$\\mathbf{X}_{\\mathrm{trend}} = \\mathrm{AvgPool}(\\mathbf{X}, K_{\\mathrm{ma}}=13), \\quad \\mathbf{X}_{\\mathrm{seas}} = \\mathbf{X} - \\mathbf{X}_{\\mathrm{trend}}$\n"
              "Boundary replication padding of $(K_{\\mathrm{ma}}-1)/2 = 6$ steps on both ends\n"
              "Linear projections $\\mathbf{W}_T^{(0)}$ (persistence) & $\\mathbf{W}_S$ (12-lag replication)",
              "#FFFFFF", c_temp_bd, rx=0.02, title_size=8.8, sub_size=7.4)

    draw_card(ax, 0.285, 0.385, 0.34, 0.155,
              "Soft Mixture-of-Linear-Experts (Soft-MoE)",
              "Expert router: $\\mathbf{p} = \\mathrm{Softmax}(\\mathbf{W}_r \\mathbf{e}_r + \\mathbf{b}_r)$, Shock gate: $g_r = \\sigma(\\mathbf{w}_g^T \\mathbf{e}_r - 3.0)$\n"
              "Regime-conditioned trend experts: $\\mathbf{z}_{T,k}^{(j)} = \\mathbf{z}_{T,k}^{(0)} + \\alpha \\tanh(\\mathbf{W}_T^{(j)} \\mathbf{X}_{\\mathrm{trend}} + \\mathbf{b}) \\odot \\mathbf{z}_{T,k}^{(0)}$\n"
              "Blended trend: $f_{\\mathrm{trend},k} = (1 - g_r) \\mathbf{z}_{T,k}^{(0)} + g_r \\sum_{j=1}^{K-1} p_j \\mathbf{z}_{T,k}^{(j)}$",
              "#FFFBEB", c_regime_bd, rx=0.02, title_color="#9D174D", title_size=8.8, sub_size=7.3)

    draw_card(ax, 0.285, 0.20, 0.34, 0.155,
              "Orthogonal Exogenous Modulations",
              "Future calendar: $\\boldsymbol{\\delta}_{\\mathrm{fut},k} = \\alpha_F \\tanh(\\mathbf{W}_F \\mathbf{x}^{\\mathrm{fut}} + \\mathbf{b}_F)$\n"
              "Past macro window: $\\boldsymbol{\\delta}_{\\mathrm{past},k} = \\alpha_P \\tanh(\\mathbf{W}_P \\mathrm{vec}(\\mathbf{X}^{\\mathrm{past}}) + \\mathbf{b}_P)$\n"
              "Baseline-scaled temporal output: $\\hat{\\mathbf{Y}}_{\\mathrm{temporal}} = \\mathrm{ReLU}(f_{\\mathrm{trend}} + \\mathbf{W}_S \\mathbf{X}_{\\mathrm{seas}} + \\mathbf{S}_{\\mathrm{base}} \\odot \\boldsymbol{\\delta})$",
              "#FFFFFF", c_temp_bd, rx=0.02, title_size=8.8, sub_size=7.3)

    # =========================================================================
    # 4. CROSS-COUNTRY SPATIAL FACTORIZATION (Bottom-Center: x = 0.28 to 0.63)
    # =========================================================================
    draw_card(ax, 0.28, 0.03, 0.35, 0.125,
              "4. Cross-Country Spatial Factorization (TRMF)",
              "Temporal Regularized Matrix Factorization: $\\widetilde{\\mathbf{Y}}_k \\approx \\mathbf{W}_k \\mathbf{X}_k^T$ (Rank $R=4$)\n"
              "Autoregressive lag regularizer $\\mathcal{L}=\\{1, 2, 12\\}$ (monthly) / $\\{1, 2\\}$ (annual)\n"
              "Models cross-border co-movement $\\rightarrow$ Spatial projection $\\hat{\\mathbf{Y}}_{\\mathrm{spatial}}$",
              c_spatial_bg, c_spatial_bd, rx=0.025, title_color="#3730A3", title_size=8.8, sub_size=7.3)

    # =========================================================================
    # 5. ARBITRATION, CONSISTENCY & UNCERTAINTY (Right: x = 0.69 to 0.98)
    # =========================================================================
    pipe_box = patches.FancyBboxPatch(
        (0.685, 0.03), 0.295, 0.94,
        boxstyle="round,pad=0.01,rounding_size=0.025",
        ec="#475569", fc="#F8FAFC", lw=1.4, linestyle="--"
    )
    ax.add_patch(pipe_box)
    ax.text(0.832, 0.945, "5. FUSION, SAFEGUARD & UNCERTAINTY", ha="center", va="center", weight="bold", color="#334155", fontsize=9.8)

    draw_card(ax, 0.695, 0.68, 0.275, 0.23,
              "Calibrated Convex Shrinkage &\nAdaptive Spatio-Temporal Fusion",
              "Convex component combination on calibration fold:\n"
              "$\\hat{\\mathbf{Y}}_{\\mathrm{temporal}} = w_d \\hat{\\mathbf{Y}}_{\\mathrm{dlin}} + w_e \\hat{\\mathbf{Y}}_{\\mathrm{exo}} + w_c \\hat{\\mathbf{Y}}_{\\mathrm{core}}, \\; \\mathbf{w} \\in \\Delta^2$\n\n"
              "Adaptive spatial blending ($w_{\\mathrm{time}} \\in [0.7, 1.0]$):\n"
              "$\\hat{\\mathbf{Y}}_{\\mathrm{fused}} = w_{\\mathrm{time}} \\hat{\\mathbf{Y}}_{\\mathrm{temporal}} + (1 - w_{\\mathrm{time}}) \\hat{\\mathbf{Y}}_{\\mathrm{spatial}}$\n"
              "Fallback: selects $w_{\\mathrm{time}}=1.0$ if validation gain $\\leq \\epsilon$",
              c_fusion_bg, c_fusion_bd, rx=0.02, title_color="#5B21B6", title_size=8.8, sub_size=7.4)

    draw_card(ax, 0.695, 0.36, 0.275, 0.28,
              "Operational Consistency Safeguards ($\\Pi_{\\mathcal{C}}$)",
              "Training regularizer (Coupled Loss, $\\lambda_{\\mathrm{cons}}=0.2$):\n"
              "$\\mathcal{L}_{\\mathrm{total}} = \\mathcal{L}_{\\mathrm{base}} + \\lambda_{\\mathrm{cons}} \\left\\| \\frac{\\mathrm{ReLU}(\\hat{\\mathbf{Y}}^{\\mathrm{arr}} - \\hat{\\mathbf{Y}}^{\\mathrm{nig}})}{\\mathbf{S}_{\\mathrm{base}, \\mathrm{arr}}} \\right\\|_2^2$\n\n"
              "Inference safety floor projection:\n"
              "$\\Pi_{\\mathcal{C}}(\\hat{Y}^{\\mathrm{arr}}, \\hat{Y}^{\\mathrm{nig}}) = (\\hat{Y}^{\\mathrm{arr}}, \\; \\max(\\hat{Y}^{\\mathrm{nig}}, \\hat{Y}^{\\mathrm{arr}} \\times 1.0))$\n"
              "Enforces adopted accounting floor ($\\mathrm{LOS} \\geq 1.0$)",
              c_cons_bg, c_cons_bd, rx=0.02, title_color="#065F46", title_size=8.8, sub_size=7.4)

    draw_card(ax, 0.695, 0.06, 0.275, 0.26,
              "Empirical Residual-Based Calibration",
              "Absolute residuals on calibration fold (shared with weights):\n"
              "$s_{i,k} = |y_{i,k} - \\hat{Y}^*_{i,k}|$\n\n"
              "Order-statistic quantile: $\\hat{Q}_{1-\\alpha, k} = s_{(r)}$\n"
              "Empirical prediction intervals (nominal $1-\\alpha=90\\%$):\n"
              "$\\hat{\\mathcal{I}}_{1-\\alpha,k} = [\\max(0, \\hat{Y}_k^* - \\hat{Q}_{1-\\alpha,k}), \\; \\hat{Y}_k^* + \\hat{Q}_{1-\\alpha,k}]$\n"
              "Evaluates descriptive empirical coverage across regimes",
              c_conf_bg, c_conf_bd, rx=0.02, title_color="#16A34A", title_size=8.8, sub_size=7.4)

    # =========================================================================
    # FLOW ARROWS & DATA CONNECTIONS
    # =========================================================================
    # Inputs -> HMM
    draw_arrow(ax, 0.233, 0.83, 0.28, 0.87, "Macro $\\mathbf{u}_t^{(o)}$")

    # Inputs -> Temporal Engine
    draw_arrow(ax, 0.233, 0.74, 0.285, 0.65, "Targets $\\mathbf{Y}$")
    draw_arrow(ax, 0.233, 0.48, 0.285, 0.28, "Calendar $\\mathbf{x}^{\\mathrm{fut}}$")
    draw_arrow(ax, 0.233, 0.18, 0.285, 0.24, "Macro $\\mathbf{X}^{\\mathrm{past}}$")

    # Inputs -> TRMF Spatial
    draw_arrow(ax, 0.233, 0.70, 0.28, 0.10, "Panel $\\widetilde{\\mathbf{Y}}$", label_pos=0.6)

    # Trend connection: Decomposition -> Soft-MoE
    draw_arrow(ax, 0.455, 0.575, 0.455, 0.540, "Trend $\\mathbf{X}_{\\mathrm{trend}}$", color="#D97706", lw=1.5, label_offset=0.012)

    # HMM -> Soft-MoE router (clean elbow around the right edge of temporal block)
    draw_elbow_arrow(ax, [(0.63, 0.87), (0.652, 0.87), (0.652, 0.46), (0.625, 0.46)],
                     label="Embedding $\\mathbf{e}_r$", color="#DB2777", lw=1.6, label_idx=2, label_offset=0.015)

    # Temporal & Spatial -> Fusion
    draw_arrow(ax, 0.625, 0.28, 0.695, 0.78, "$\\hat{\\mathbf{Y}}_{\\mathrm{temporal}}$", lw=1.5)
    draw_arrow(ax, 0.630, 0.09, 0.695, 0.71, "$\\hat{\\mathbf{Y}}_{\\mathrm{spatial}}$", lw=1.5, label_pos=0.65)

    # Fusion -> Operational Consistency Projection
    draw_arrow(ax, 0.832, 0.68, 0.832, 0.64, "Fused forecast $\\hat{\\mathbf{Y}}_{\\mathrm{fused}}$", lw=1.6)

    # Consistency Projection -> Conformal Calibration
    draw_arrow(ax, 0.832, 0.36, 0.832, 0.32, "Coherent point forecast $\\hat{\\mathbf{Y}}^*$", lw=1.6)

    # Conformal Calibration -> Final Outputs
    draw_arrow(ax, 0.832, 0.06, 0.832, 0.028, "", color="#0F172A", lw=1.6, mutation_scale=11)

    # Final outputs indicator at bottom right
    ax.text(0.832, 0.014, "Final Outputs: Projected Forecasts $\\hat{\\mathbf{Y}}^*$ ($\\mathrm{LOS} \\geq 1.0$) & Empirical Intervals $\\hat{\\mathcal{I}}_{1-\\alpha}$",
            ha="center", va="center", fontsize=8.6, weight="bold", color="#0F172A",
            bbox=dict(boxstyle="round,pad=0.28", fc="#EFF6FF", ec="#2563EB", lw=1.2))

    # Save outputs
    pdf_path = FIGURES_DIR / "section4_architecture.pdf"
    png_path = FIGURES_DIR / "section4_architecture.png"
    plt.savefig(pdf_path, bbox_inches="tight")
    plt.savefig(png_path, dpi=300, bbox_inches="tight")
    # Also save to old names for backwards compatibility
    plt.savefig(FIGURES_DIR / "ra_he_dlinear_architecture_en.png", dpi=300, bbox_inches="tight")
    plt.savefig(FIGURES_DIR / "ra_he_dlinear_architecture.png", dpi=300, bbox_inches="tight")
    plt.close()
    print(f"✅ Generated pure architectural diagram:\n  - {pdf_path}\n  - {png_path}")


if __name__ == "__main__":
    generate_architecture()

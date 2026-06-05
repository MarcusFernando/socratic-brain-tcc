"""
Script de Geração de Gráficos — Métricas Ragas
================================================

Gera gráficos profissionais das métricas de avaliação do Ragas
para inclusão na apresentação e no documento do TCC.

Uso:
    python scripts/generate_charts.py

Saída:
    docs/charts/ragas_barras.png
    docs/charts/ragas_radar.png
"""

import sys
sys.stdout.reconfigure(encoding="utf-8")

import matplotlib
matplotlib.use('Agg')  # Backend sem GUI

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
from pathlib import Path


# ── Dados da Avaliação Ragas ──────────────────────────────────────
METRICS = {
    "Faithfulness": 1.0,
    "Context\nPrecision": 0.9630,
    "Answer\nRelevancy": 0.9815,
}

METRICS_RADAR = {
    "Faithfulness": 1.0,
    "Context Precision": 0.9630,
    "Answer Relevancy": 0.9815,
}

# Paleta de cores
COLORS = {
    "bg": "#0E1117",
    "card_bg": "#1A1D29",
    "text": "#E8E8E8",
    "text_dim": "#9CA3AF",
    "accent": "#6C63FF",
    "green": "#34D399",
    "yellow": "#FBBF24",
    "blue": "#60A5FA",
    "gradient": ["#6C63FF", "#34D399", "#60A5FA"],
}


def create_bar_chart(output_path: Path):
    """Gera gráfico de barras comparativo das métricas Ragas."""
    fig, ax = plt.subplots(figsize=(10, 6))
    fig.patch.set_facecolor(COLORS["bg"])
    ax.set_facecolor(COLORS["bg"])

    metrics = list(METRICS.keys())
    values = list(METRICS.values())
    colors = COLORS["gradient"]

    bars = ax.bar(
        metrics, values,
        color=colors,
        width=0.5,
        edgecolor=COLORS["bg"],
        linewidth=2,
        zorder=3
    )

    # Adicionar valores nas barras
    for bar, val in zip(bars, values):
        ax.text(
            bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.015,
            f"{val:.2f}",
            ha='center', va='bottom',
            fontsize=16, fontweight='bold',
            color=COLORS["text"],
            fontfamily='sans-serif'
        )

    # Linha de referência (threshold mínimo aceitável)
    ax.axhline(y=0.7, color=COLORS["text_dim"], linestyle='--', alpha=0.4, zorder=1)
    ax.text(
        len(metrics) - 0.5, 0.71, "Threshold mínimo (0.70)",
        fontsize=9, color=COLORS["text_dim"], ha='right',
        fontstyle='italic'
    )

    # Estilo dos eixos
    ax.set_ylim(0, 1.12)
    ax.set_ylabel("Score", fontsize=12, color=COLORS["text"], fontweight='500')
    ax.tick_params(axis='x', colors=COLORS["text"], labelsize=12)
    ax.tick_params(axis='y', colors=COLORS["text_dim"], labelsize=10)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.spines['left'].set_color(COLORS["text_dim"])
    ax.spines['left'].set_alpha(0.3)
    ax.spines['bottom'].set_color(COLORS["text_dim"])
    ax.spines['bottom'].set_alpha(0.3)
    ax.yaxis.grid(True, alpha=0.1, color=COLORS["text_dim"])
    ax.set_axisbelow(True)

    # Título
    ax.set_title(
        "Avaliação Quantitativa — Métricas Ragas (n=3 perguntas)",
        fontsize=14, fontweight='bold', color=COLORS["text"],
        pad=20
    )

    plt.tight_layout()
    fig.savefig(output_path, dpi=200, bbox_inches='tight', facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"✅ Gráfico de barras salvo em: {output_path}")


def create_radar_chart(output_path: Path):
    """Gera gráfico radar (spider) das métricas Ragas."""
    fig, ax = plt.subplots(figsize=(8, 8), subplot_kw=dict(polar=True))
    fig.patch.set_facecolor(COLORS["bg"])
    ax.set_facecolor(COLORS["bg"])

    metrics = list(METRICS_RADAR.keys())
    values = list(METRICS_RADAR.values())

    # Fechar o polígono
    num_vars = len(metrics)
    angles = np.linspace(0, 2 * np.pi, num_vars, endpoint=False).tolist()
    values_closed = values + [values[0]]
    angles_closed = angles + [angles[0]]

    # Plotar área preenchida
    ax.fill(angles_closed, values_closed, color=COLORS["accent"], alpha=0.15)
    ax.plot(angles_closed, values_closed, color=COLORS["accent"], linewidth=2.5, marker='o', markersize=8)

    # Pontos destacados
    for angle, val, color in zip(angles, values, COLORS["gradient"]):
        ax.plot(angle, val, 'o', color=color, markersize=12, zorder=5)
        ax.annotate(
            f"{val:.2f}",
            xy=(angle, val),
            xytext=(0, 18),
            textcoords='offset points',
            ha='center', va='bottom',
            fontsize=13, fontweight='bold',
            color=COLORS["text"]
        )

    # Labels dos eixos
    ax.set_xticks(angles)
    ax.set_xticklabels(metrics, fontsize=11, color=COLORS["text"], fontweight='500')

    # Estilo do grid
    ax.set_ylim(0, 1.1)
    ax.set_yticks([0.25, 0.5, 0.75, 1.0])
    ax.set_yticklabels(["0.25", "0.50", "0.75", "1.00"], fontsize=8, color=COLORS["text_dim"])
    ax.yaxis.grid(True, alpha=0.15, color=COLORS["text_dim"])
    ax.xaxis.grid(True, alpha=0.15, color=COLORS["text_dim"])
    ax.spines['polar'].set_color(COLORS["text_dim"])
    ax.spines['polar'].set_alpha(0.2)

    # Título
    ax.set_title(
        "Perfil de Qualidade — Avaliação Ragas\n",
        fontsize=14, fontweight='bold', color=COLORS["text"],
        pad=30
    )

    plt.tight_layout()
    fig.savefig(output_path, dpi=200, bbox_inches='tight', facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"✅ Gráfico radar salvo em: {output_path}")


if __name__ == "__main__":
    output_dir = Path("docs/charts")
    output_dir.mkdir(parents=True, exist_ok=True)

    create_bar_chart(output_dir / "ragas_barras.png")
    create_radar_chart(output_dir / "ragas_radar.png")

    print("\n🎉 Todos os gráficos gerados com sucesso!")

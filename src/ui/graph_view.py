"""
Grafo do Cofre (wikilinks) — visualização tipo Obsidian para a interface.
=========================================================================

OBSERVAÇÃO DE AUDITORIA (TCC):
    Reconstrói o grafo explícito de relações entre notas a partir dos wikilinks
    [[...]] (o mesmo grafo extraído na ingestão) e DESTACA as notas efetivamente
    recuperadas na última consulta — tornando visível o "caminho percorrido"
    pelo SocraticBrain na base de conhecimento pessoal.

    É um componente puramente de visualização: lê o cofre diretamente e não toca
    no fluxo de consulta (RAG/LLM). Falhas são contidas para nunca quebrar o chat.
"""
from __future__ import annotations

import re
from functools import lru_cache
from pathlib import Path

# Mesma regra usada na ingestão (parsers.py): [[nota]] e [[nota|alias]]
_WIKILINK = re.compile(r"\[\[([^\]|]+)(?:\|[^\]]+)?\]\]")


@lru_cache(maxsize=8)
def build_vault_graph(vault_dir: str) -> tuple[tuple[tuple[str, str], ...],
                                               tuple[tuple[str, str], ...],
                                               frozenset[str]]:
    """
    Lê o cofre e devolve (nós, arestas, conjunto-de-arquivos).

    nós   = ((id_lower, rotulo), ...)
    arestas = ((origem_lower, destino_lower), ...)
    arquivos = {id_lower das notas que existem como arquivo .md}
    """
    vault = Path(vault_dir)
    nodes: dict[str, str] = {}
    file_set: set[str] = set()

    for md in sorted(vault.glob("*.md")):
        stem = md.stem
        low = stem.lower()
        nodes[low] = stem
        file_set.add(low)

    edges: list[tuple[str, str]] = []
    for md in sorted(vault.glob("*.md")):
        try:
            content = md.read_text(encoding="utf-8", errors="ignore")
        except Exception:
            continue
        src = md.stem.lower()
        for target in _WIKILINK.findall(content):
            t = target.split("/")[-1].strip()
            if not t:
                continue
            tl = t.lower()
            if tl not in nodes:
                nodes[tl] = t  # nó "fantasma": referenciado, sem arquivo
            edges.append((src, tl))

    return (tuple(nodes.items()), tuple(edges), frozenset(file_set))


def render_graph_png(vault_dir: str, retrieved_sources: list[str],
                     fig_w: float = 3.6, fig_h: float = 4.3) -> bytes:
    """
    Renderiza o grafo do cofre como imagem PNG (networkx + matplotlib).

    Estático e 100% confiável dentro da barra lateral (st.image) — sem iframes.
    O layout usa semente fixa: as notas ficam sempre na mesma posição e apenas
    MUDAM DE COR quando recuperadas, produzindo o efeito de "acender o caminho"
    a cada consulta. Notas recuperadas = laranja; notas do cofre = azul;
    referenciadas sem arquivo = cinza.
    """
    import io
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import networkx as nx

    nodes, edges, file_set = build_vault_graph(vault_dir)
    retrieved = {Path(s).stem.lower() for s in (retrieved_sources or [])}

    G = nx.Graph()
    labels: dict[str, str] = {}
    for low, disp in nodes:
        G.add_node(low)
        labels[low] = disp
    for a, b in edges:
        if a != b:
            G.add_edge(a, b)

    pos = nx.spring_layout(G, seed=42, k=0.9, iterations=90)

    node_colors, node_sizes = [], []
    for n in G.nodes():
        if n in retrieved:
            node_colors.append("#F59E0B"); node_sizes.append(430)
        elif n in file_set:
            node_colors.append("#60A5FA"); node_sizes.append(170)
        else:
            node_colors.append("#4B5563"); node_sizes.append(60)

    edge_colors, edge_widths = [], []
    for a, b in G.edges():
        hot = a in retrieved or b in retrieved
        edge_colors.append("#F59E0B" if hot else "#374151")
        edge_widths.append(1.8 if hot else 0.6)

    fig, ax = plt.subplots(figsize=(fig_w, fig_h), facecolor="#0E1117")
    ax.set_facecolor("#0E1117")
    nx.draw_networkx_edges(G, pos, ax=ax, edge_color=edge_colors, width=edge_widths, alpha=0.75)
    nx.draw_networkx_nodes(G, pos, ax=ax, node_color=node_colors, node_size=node_sizes, linewidths=0)
    # Rotula apenas notas que existem como arquivo (evita poluição com fantasmas)
    file_labels = {n: labels[n] for n in G.nodes() if n in file_set}
    nx.draw_networkx_labels(G, pos, labels=file_labels, ax=ax, font_size=6, font_color="#CBD5E1")
    ax.axis("off")
    fig.tight_layout(pad=0.1)

    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=170, facecolor="#0E1117", bbox_inches="tight")
    plt.close(fig)
    buf.seek(0)
    return buf.getvalue()

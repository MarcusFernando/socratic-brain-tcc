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


def render_graph_html(vault_dir: str, retrieved_sources: list[str], height: int = 430) -> str:
    """
    Gera o HTML interativo (pyvis/vis.js, embutido — funciona offline) do grafo,
    com as notas recuperadas em destaque.
    """
    from pyvis.network import Network

    nodes, edges, file_set = build_vault_graph(vault_dir)
    retrieved = {Path(s).stem.lower() for s in (retrieved_sources or [])}

    net = Network(
        height=f"{height}px", width="100%",
        bgcolor="#0E1117", font_color="#E5E7EB",
        directed=False, cdn_resources="in_line",
    )
    net.barnes_hut(gravity=-5500, central_gravity=0.3, spring_length=110, spring_strength=0.04)

    for low, disp in nodes:
        if low in retrieved:
            color, size = "#F59E0B", 26   # recuperada AGORA (destaque)
        elif low in file_set:
            color, size = "#60A5FA", 15   # nota do cofre
        else:
            color, size = "#4B5563", 9    # referenciada (sem arquivo)
        net.add_node(low, label=disp, color=color, size=size)

    seen: set[tuple[str, str]] = set()
    for a, b in edges:
        if a == b:
            continue
        key = (a, b) if a < b else (b, a)
        if key in seen:
            continue
        seen.add(key)
        hot = a in retrieved or b in retrieved
        net.add_edge(a, b, color="#F59E0B" if hot else "#374151", width=2 if hot else 1)

    try:
        return net.generate_html(notebook=False)
    except Exception:
        import os
        import tempfile
        tmp = os.path.join(tempfile.gettempdir(), "vault_graph.html")
        net.write_html(tmp, notebook=False, open_browser=False)
        return Path(tmp).read_text(encoding="utf-8")

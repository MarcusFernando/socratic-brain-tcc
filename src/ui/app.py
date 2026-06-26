import os
import sys
import streamlit as st
import streamlit.components.v1 as components
import requests
from dotenv import load_dotenv

# Permite importar módulos irmãos (graph_view) quando rodado via `streamlit run`
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import graph_view

# Carrega variáveis
load_dotenv()

# Configuração da página
st.set_page_config(
    page_title="SocraticBrain — Assistente Socrático",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ─── CSS CUSTOMIZADO ──────────────────────────────────────────────
st.markdown("""
<style>
    /* ── Reset e tipografia ── */
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif;
    }

    /* ── Header hero ── */
    .hero-container {
        background: linear-gradient(135deg, #1a1d29 0%, #2d1b69 50%, #1a1d29 100%);
        border-radius: 16px;
        padding: 2rem 2.5rem;
        margin-bottom: 1.5rem;
        border: 1px solid rgba(108, 99, 255, 0.2);
        position: relative;
        overflow: hidden;
    }
    .hero-container::before {
        content: '';
        position: absolute;
        top: -50%;
        right: -20%;
        width: 300px;
        height: 300px;
        background: radial-gradient(circle, rgba(108,99,255,0.15) 0%, transparent 70%);
        border-radius: 50%;
    }
    .hero-title {
        font-size: 1.8rem;
        font-weight: 700;
        color: #E8E8E8;
        margin: 0;
        letter-spacing: -0.02em;
    }
    .hero-subtitle {
        font-size: 0.95rem;
        color: #9CA3AF;
        margin-top: 0.5rem;
        line-height: 1.5;
    }
    .hero-badge {
        display: inline-block;
        background: rgba(108, 99, 255, 0.2);
        color: #A5A0FF;
        padding: 0.25rem 0.75rem;
        border-radius: 20px;
        font-size: 0.75rem;
        font-weight: 500;
        margin-top: 0.75rem;
        border: 1px solid rgba(108, 99, 255, 0.3);
    }

    /* ── Cards de telemetria ── */
    .telemetry-card {
        background: linear-gradient(145deg, #1E2130 0%, #171923 100%);
        border: 1px solid rgba(108, 99, 255, 0.15);
        border-radius: 12px;
        padding: 1rem 1.2rem;
        margin-bottom: 0.75rem;
        transition: border-color 0.3s ease;
    }
    .telemetry-card:hover {
        border-color: rgba(108, 99, 255, 0.4);
    }
    .telemetry-source {
        font-weight: 600;
        color: #E8E8E8;
        font-size: 0.85rem;
        margin-bottom: 0.3rem;
    }
    .telemetry-path {
        color: #6C63FF;
        font-size: 0.78rem;
        font-family: 'Courier New', monospace;
        margin-bottom: 0.5rem;
    }

    /* ── Barra de distância vetorial ── */
    .distance-container {
        display: flex;
        align-items: center;
        gap: 0.5rem;
    }
    .distance-bar-bg {
        flex: 1;
        height: 6px;
        background: rgba(255,255,255,0.08);
        border-radius: 3px;
        overflow: hidden;
    }
    .distance-bar-fill {
        height: 100%;
        border-radius: 3px;
        transition: width 0.5s ease;
    }
    .distance-label {
        font-size: 0.72rem;
        color: #9CA3AF;
        min-width: 45px;
        text-align: right;
        font-family: 'Courier New', monospace;
    }

    /* ── Badge socrático ── */
    .socratic-badge {
        display: inline-block;
        padding: 0.2rem 0.6rem;
        border-radius: 6px;
        font-size: 0.7rem;
        font-weight: 600;
        letter-spacing: 0.03em;
        text-transform: uppercase;
    }
    .badge-clarificacao { background: rgba(59,130,246,0.2); color: #60A5FA; }
    .badge-evidencia { background: rgba(16,185,129,0.2); color: #34D399; }
    .badge-pressuposto { background: rgba(245,158,11,0.2); color: #FBBF24; }
    .badge-implicacao { background: rgba(239,68,68,0.2); color: #F87171; }
    .badge-perspectiva { background: rgba(168,85,247,0.2); color: #C084FC; }
    .badge-meta { background: rgba(236,72,153,0.2); color: #F472B6; }

    /* ── Métricas da sidebar ── */
    .metric-row {
        display: flex;
        justify-content: space-between;
        align-items: center;
        padding: 0.6rem 0;
        border-bottom: 1px solid rgba(255,255,255,0.06);
    }
    .metric-label {
        font-size: 0.78rem;
        color: #9CA3AF;
    }
    .metric-value {
        font-size: 0.85rem;
        font-weight: 600;
        color: #E8E8E8;
        font-family: 'Courier New', monospace;
    }

    /* ── Thinking expander ── */
    .thinking-header {
        background: linear-gradient(90deg, rgba(108,99,255,0.1) 0%, transparent 100%);
        border-left: 3px solid #6C63FF;
        padding: 0.5rem 1rem;
        border-radius: 0 8px 8px 0;
        margin-bottom: 0.5rem;
        font-size: 0.8rem;
        color: #A5A0FF;
    }

    /* ── Chat input refinamento ── */
    .stChatInput > div {
        border-radius: 12px !important;
        border: 1px solid rgba(108, 99, 255, 0.3) !important;
    }
    .stChatInput > div:focus-within {
        border-color: #6C63FF !important;
        box-shadow: 0 0 0 2px rgba(108, 99, 255, 0.15) !important;
    }

    /* ── Status pills ── */
    .status-online {
        display: inline-flex;
        align-items: center;
        gap: 0.4rem;
        font-size: 0.75rem;
        color: #34D399;
    }
    .status-dot {
        width: 6px;
        height: 6px;
        background: #34D399;
        border-radius: 50%;
        animation: pulse 2s infinite;
    }
    @keyframes pulse {
        0%, 100% { opacity: 1; }
        50% { opacity: 0.4; }
    }

    /* ── Sidebar refinamento ── */
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #0E1117 0%, #131620 100%);
        border-right: 1px solid rgba(108, 99, 255, 0.1);
    }
    [data-testid="stSidebar"] h1, [data-testid="stSidebar"] h2, [data-testid="stSidebar"] h3 {
        font-size: 1rem !important;
    }

    /* ── Esconder branding ── */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    header[data-testid="stHeader"] {visibility: hidden;}
    /* O header é ocultado acima, mas o botão de recolher/expandir a sidebar vive
       nele — reexpomos só esses controles para a barra nunca ficar "presa". */
    [data-testid="stSidebarCollapseButton"],
    [data-testid="stExpandSidebarButton"],
    [data-testid="collapsedControl"] {
        visibility: visible !important;
        opacity: 1 !important;
    }
</style>
""", unsafe_allow_html=True)

# ─── HEADER HERO ──────────────────────────────────────────────────
st.markdown("""
<div class="hero-container">
    <p class="hero-title">🧠 SocraticBrain</p>
    <p class="hero-subtitle">
        Assistente pedagógico com RAG que utiliza suas anotações pessoais como base de conhecimento
        e responde com a metodologia Socrática — guiando o aprendizado profundo por meio de perguntas.
    </p>
    <span class="hero-badge">RAG + PKM + Chain-of-Thought</span>
</div>
""", unsafe_allow_html=True)

# ─── FUNÇÕES AUXILIARES ───────────────────────────────────────────

def detect_socratic_category(thinking_text: str) -> tuple[str, str]:
    """Detecta a categoria socrática a partir do pensamento da LLM."""
    if not thinking_text:
        return "meta", "Meta-questão"

    text_lower = thinking_text.lower()
    categories = [
        ("clarificação", "clarificacao", "Clarificação"),
        ("evidência", "evidencia", "Evidência"),
        ("pressuposto", "pressuposto", "Pressuposto"),
        ("implicação", "implicacao", "Implicação"),
        ("perspectiva", "perspectiva", "Perspectiva"),
        ("meta-questão", "meta", "Meta-questão"),
        ("meta questão", "meta", "Meta-questão"),
    ]
    for keyword, css_class, label in categories:
        if keyword in text_lower:
            return css_class, label
    return "meta", "Meta-questão"


def render_distance_bar(distance: float) -> str:
    """Renderiza uma barra visual de distância vetorial."""
    # Distância menor = mais relevante. Normalizar para 0-100%
    # Distâncias típicas do ChromaDB ficam entre 0.2 e 1.8
    relevance = max(0, min(100, (1.0 - distance / 2.0) * 100))

    if relevance > 75:
        color = "#34D399"  # Verde — alta relevância
    elif relevance > 50:
        color = "#FBBF24"  # Amarelo — média
    else:
        color = "#F87171"  # Vermelho — baixa

    return f"""
    <div class="distance-container">
        <div class="distance-bar-bg">
            <div class="distance-bar-fill" style="width:{relevance:.0f}%; background:{color};"></div>
        </div>
        <span class="distance-label">{distance:.4f}</span>
    </div>
    """

def render_telemetry_card(idx: int, chunk: dict, category_class: str, category_label: str) -> str:
    """Renderiza um card de telemetria para um chunk recuperado."""
    meta = chunk.get("metadata", {})
    distance = chunk.get("distance", 999.0)
    source = meta.get("source_path", "Desconhecido")
    heading = meta.get("heading_path", "Raiz")

    return f"""
    <div class="telemetry-card">
        <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:0.4rem;">
            <span class="telemetry-source">📄 [{idx}] {source}</span>
            <span class="socratic-badge badge-{category_class}">{category_label}</span>
        </div>
        <div class="telemetry-path">📍 {heading}</div>
        {render_distance_bar(distance)}
    </div>
    """


# ─── INICIALIZAÇÃO DE ESTADO ─────────────────────────────────────
if "messages" not in st.session_state:
    st.session_state.messages = []

if "total_queries" not in st.session_state:
    st.session_state.total_queries = 0

if "last_chunks" not in st.session_state:
    st.session_state.last_chunks = []

if "last_category" not in st.session_state:
    st.session_state.last_category = ("meta", "Meta-questão")


# ─── SIDEBAR (Telemetria RAG) ────────────────────────────────────
with st.sidebar:
    # Status do sistema
    st.markdown("""
    <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:1rem;">
        <span style="font-size:1.1rem; font-weight:600; color:#E8E8E8;">🔭 Telemetria RAG</span>
        <span class="status-online"><span class="status-dot"></span> Online</span>
    </div>
    """, unsafe_allow_html=True)

    st.markdown(f"""
    <div class="metric-row">
        <span class="metric-label">Consultas realizadas</span>
        <span class="metric-value">{st.session_state.total_queries}</span>
    </div>
    <div class="metric-row">
        <span class="metric-label">Provedor LLM</span>
        <span class="metric-value">Groq</span>
    </div>
    <div class="metric-row">
        <span class="metric-label">Modelo</span>
        <span class="metric-value">llama-3.3-70b</span>
    </div>
    <div class="metric-row">
        <span class="metric-label">Embeddings</span>
        <span class="metric-value">MiniLM-L6-v2</span>
    </div>
    """, unsafe_allow_html=True)

    st.divider()

    # Container dinâmico para os chunks
    st.markdown("<span style='font-size:0.85rem; font-weight:600; color:#9CA3AF;'>Últimos Chunks Recuperados</span>", unsafe_allow_html=True)
    context_container = st.empty()

    # Renderizar chunks salvos do estado
    if st.session_state.last_chunks:
        cat_class, cat_label = st.session_state.last_category
        cards_html = ""
        for idx, chunk in enumerate(st.session_state.last_chunks, 1):
            cards_html += render_telemetry_card(idx, chunk, cat_class, cat_label)
        with context_container.container():
            st.markdown(cards_html, unsafe_allow_html=True)
    else:
        with context_container.container():
            st.markdown("""
            <div style="text-align:center; padding:2rem 0; color:#4B5563;">
                <div style="font-size:2rem; margin-bottom:0.5rem;">📡</div>
                <div style="font-size:0.8rem;">Aguardando primeira consulta...</div>
            </div>
            """, unsafe_allow_html=True)

# ─── GRAFO DO CONHECIMENTO (interativo — área principal) ──────────
with st.expander("🕸️ Grafo do Conhecimento — caminho percorrido nas notas", expanded=False):
    st.caption("As notas usadas na última consulta acendem em laranja. Arraste os nós para explorar.")
    _g_sources = [c["metadata"].get("source_path", "") for c in st.session_state.last_chunks]
    try:
        components.html(graph_view.render_graph_html("data/raw", _g_sources, height=450),
                        height=480, scrolling=False)
    except Exception:
        try:
            st.image(graph_view.render_graph_png("data/raw", _g_sources), use_container_width=True)
        except Exception as _ge2:
            st.caption(f"(grafo indisponível: {_ge2})")


# ─── HISTÓRICO DE CHAT ───────────────────────────────────────────
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        if message["role"] == "assistant" and message.get("thinking"):
            cat_class, cat_label = detect_socratic_category(message["thinking"])
            st.markdown(
                f'<div class="thinking-header">🤔 Chain-of-Thought — <span class="socratic-badge badge-{cat_class}">{cat_label}</span></div>',
                unsafe_allow_html=True
            )
            with st.expander("Expandir Raciocínio Investigativo"):
                st.markdown(message["thinking"])
        st.markdown(message["content"])


# ─── INPUT DO USUÁRIO ─────────────────────────────────────────────
if prompt := st.chat_input("Faça uma pergunta sobre suas anotações..."):
    # 1. Adiciona e exibe mensagem do usuário
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    # 2. Monta histórico
    history_str = "\n".join(
        [f"{m['role']}: {m['content']}" for m in st.session_state.messages[-5:]]
    )

    # 3. Chama a API
    with st.chat_message("assistant"):
        with st.spinner("⏳ Recuperando contexto e gerando raciocínio socrático..."):
            try:
                res = requests.post(
                    f"{os.getenv('BACKEND_URL', 'http://localhost:8000')}/query",
                    json={"query": prompt, "history": history_str},
                    timeout=90
                )

                if res.status_code == 200:
                    data = res.json()
                    response_text = data["response"]
                    thinking_text = data["thinking"]
                    chunks = data["chunks"]

                    # Atualizar contadores
                    st.session_state.total_queries += 1
                    st.session_state.last_chunks = chunks

                    # Detectar categoria socrática
                    cat_class, cat_label = detect_socratic_category(thinking_text)
                    st.session_state.last_category = (cat_class, cat_label)

                    # Renderizar Chain-of-Thought
                    if thinking_text:
                        st.markdown(
                            f'<div class="thinking-header">🤔 Chain-of-Thought — <span class="socratic-badge badge-{cat_class}">{cat_label}</span></div>',
                            unsafe_allow_html=True
                        )
                        with st.expander("Expandir Raciocínio Investigativo"):
                            st.markdown(thinking_text)

                    st.markdown(response_text)

                    # Salvar no histórico
                    st.session_state.messages.append({
                        "role": "assistant",
                        "content": response_text,
                        "thinking": thinking_text
                    })

                    # Atualizar sidebar com telemetria
                    with context_container.container():
                        if chunks:
                            cards_html = ""
                            for idx, chunk in enumerate(chunks, 1):
                                cards_html += render_telemetry_card(idx, chunk, cat_class, cat_label)
                            st.markdown(cards_html, unsafe_allow_html=True)
                        else:
                            st.markdown("""
                            <div style="text-align:center; padding:1rem; color:#4B5563;">
                                <div style="font-size:0.8rem;">Nenhum chunk recuperado</div>
                            </div>
                            """, unsafe_allow_html=True)

                else:
                    try:
                        error_detail = res.json().get("detail", res.text)
                    except Exception:
                        error_detail = res.text
                    st.error(f"⚠️ Erro da API ({res.status_code}): {error_detail}")

            except requests.exceptions.ConnectionError:
                st.error(
                    "🔌 **Falha de conexão:** A API FastAPI não está rodando.\n\n"
                    "Inicie o backend com:\n"
                    "```\n"
                    ".\\.venv\\Scripts\\python.exe -m uvicorn src.api.main:app --host 127.0.0.1 --port 8000\n"
                    "```"
                )
            except Exception as e:
                st.error(f"❌ Erro inesperado: {str(e)}")

import os
import streamlit as st
import requests
from dotenv import load_dotenv

# Carrega variáveis
load_dotenv()

# Configuração da página e design (Streamlit)
st.set_page_config(
    page_title="Assistente Socrático", 
    page_icon="🧠", 
    layout="wide",
    initial_sidebar_state="expanded"
)

st.title("🧠 Assistente Socrático (RAG + PKM)")
st.markdown("Bem-vindo! Este assistente utiliza suas anotações pessoais como base de conhecimento e responde utilizando a metodologia Socrática.")

# Inicializa estado do histórico
if "messages" not in st.session_state:
    st.session_state.messages = []

# --- Barra Lateral (Telemetria RAG) ---
with st.sidebar:
    st.header("🔭 Telemetria do RAG")
    st.markdown("Monitoramento do contexto recuperado no ChromaDB.")
    st.divider()
    context_container = st.empty()

# --- Renderização do Histórico de Chat ---
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        if message["role"] == "assistant" and message.get("thinking"):
            # Expansor de Telemetria Socrática (Chain-of-Thought)
            with st.expander("🤔 Raciocínio (Chain-of-Thought)"):
                st.markdown(message["thinking"])
        st.markdown(message["content"])

# --- Captura de Input do Usuário ---
if prompt := st.chat_input("Faça uma pergunta para o Assistente..."):
    # 1. Adiciona e exibe pergunta do usuário
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    # 2. Monta string simples do histórico para contexto socrático
    history_str = "\n".join(
        [f"{m['role']}: {m['content']}" for m in st.session_state.messages[-5:]]
    )

    # 3. Chama a API e exibe o loader
    with st.chat_message("assistant"):
        with st.spinner("Processando busca vetorial e inferência socrática..."):
            try:
                res = requests.post(
                    f"{os.getenv('BACKEND_URL', 'http://localhost:8000')}/query",
                    json={"query": prompt, "history": history_str},
                    timeout=60 # Timeout razoável para LLMs
                )
                
                if res.status_code == 200:
                    data = res.json()
                    response_text = data["response"]
                    thinking_text = data["thinking"]
                    chunks = data["chunks"]

                    # Renderiza expansor de pensamento
                    if thinking_text:
                        with st.expander("🤔 Raciocínio (Chain-of-Thought)"):
                            st.markdown(thinking_text)
                    
                    st.markdown(response_text)
                    
                    # Salva no histórico
                    st.session_state.messages.append({
                        "role": "assistant",
                        "content": response_text,
                        "thinking": thinking_text
                    })

                    # Atualiza a barra lateral com metadados detalhados
                    with context_container.container():
                        if chunks:
                            st.success(f"**{len(chunks)}** Chunks recuperados.")
                            for idx, chunk in enumerate(chunks, 1):
                                meta = chunk.get("metadata", {})
                                distance = chunk.get("distance", 999.0)
                                source = meta.get("source_path", "Desconhecido")
                                heading = meta.get("heading_path", "Raiz")
                                
                                st.markdown(f"**[{idx}] {source}**")
                                st.caption(f"📍 `#{heading}`")
                                st.caption(f"🎯 Distância Vetorial: `{distance:.4f}`")
                                st.divider()
                        else:
                            st.info("Nenhum chunk recuperado.")

                else:
                    try:
                        error_detail = res.json().get("detail", res.text)
                    except:
                        error_detail = res.text
                    st.error(f"Erro da API Socrática ({res.status_code}): {error_detail}")
                    
            except requests.exceptions.ConnectionError:
                st.error("Falha de conexão: A API FastAPI (http://localhost:8000) não está rodando. Por favor, inicie o backend primeiro.")
            except Exception as e:
                st.error(f"Ocorreu um erro inesperado: {str(e)}")

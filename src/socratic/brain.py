"""
Socratic Brain — Motor de Inferência Dialética e RAG
===================================================

OBSERVAÇÃO DE AUDITORIA (TCC):
    A classe `SocraticBrain` orquestra a lógica socrática de perguntas guiadas.
    
    Princípios SOLID:
    - S (Single Responsibility): Apenas orquestra o loop de raciocínio da LLM
      e delega a busca vetorial para o ChromaVectorStore.
    - D (Dependency Inversion): Depende do ChromaVectorStore genérico e de
      uma interface unificada de LLM.

    Engenharia de Prompt e Telemetria (Observabilidade):
    - CoT (Chain-of-Thought): Força a LLM a raciocinar primeiro e expor seu pensamento
      dentro da tag <thinking> antes de gerar o diálogo final.
    - Tracing: Registra em log estruturado (Loguru) a árvore de execução completa
      (chunks recuperados, scores de distância e logs de pensamento).
"""

from __future__ import annotations

import os
import re
from loguru import logger
import chromadb

from src.indexing.vector_store import ChromaVectorStore
from src.socratic.prompts import SOCRATIC_SYSTEM_PROMPT, SOCRATIC_USER_TEMPLATE


class SocraticBrain:
    """
    Motor socrático que combina busca RAG com inferência guiada de LLM.
    """

    def __init__(
        self,
        vector_store: ChromaVectorStore,
        provider: str = "groq",
        model: str = "llama-3.3-70b-versatile",
        temperature: float = 0.3,
        top_k: int = 3,
    ) -> None:
        self.vector_store = vector_store
        self.provider = provider.lower()
        self.model = model
        self.temperature = temperature
        self.top_k = top_k

        logger.info(
            "Cérebro Socrático inicializado | Provedor: {} | "
            "Modelo: {} | Temp: {} | Top-K: {}",
            self.provider,
            self.model,
            self.temperature,
            self.top_k,
        )

    def query(self, user_query: str, history: str = "") -> tuple[str, str, list[dict]]:
        """
        Executa a busca RAG e o Loop Socrático.

        Returns:
            Tupla (conteúdo_thinking, conteúdo_response, chunks_recuperados)
        """
        # 1. Recuperar contexto do banco vetorial
        chunks = self.vector_store.similarity_search(user_query, top_k=self.top_k)

        # Tracing de Observabilidade (Executando a árvore de telemetria local)
        logger.info("🔭 TELEMETRIA RAG | Consulta do Usuário: '{}'", user_query)
        logger.info("🗄️ Documentos recuperados do ChromaDB (Top-{}):", len(chunks))
        
        for idx, chunk in enumerate(chunks, 1):
            source = chunk["metadata"].get("source_path", "unknown")
            headings = chunk["metadata"].get("heading_path", "Sem Cabeçalho")
            distance = chunk.get("distance", 999.0)
            logger.info(
                "   [{}] Fonte: {} | Caminho: {} | Distância/Score: {:.4f}",
                idx, source, headings, distance
            )

        # Formata o contexto das notas para o prompt
        formatted_context_list = []
        for idx, chunk in enumerate(chunks, 1):
            source = chunk["metadata"].get("source_path", "unknown")
            headings = chunk["metadata"].get("heading_path", "Sem Cabeçalho")
            tags = chunk["metadata"].get("tags", "")
            formatted_context_list.append(
                f"Documento [{idx}]: {source}\n"
                f"Caminho: {headings}\n"
                f"Tags: {tags}\n"
                f"Conteúdo:\n{chunk['content']}\n"
                f"--------------------------------------------------"
            )
        context_str = "\n".join(formatted_context_list) or "Nenhum contexto relevante encontrado no seu banco vetorial."

        # 2. Montar prompt otimizado para Prompt Caching (KV Cache)
        # O system prompt estático vai no topo da chamada e o user template dinâmico vai no final.
        user_prompt = SOCRATIC_USER_TEMPLATE.format(
            context=context_str,
            history=history,
            query=user_query
        )

        # 3. Invocar a LLM correspondente
        logger.info("🧠 Solicitando raciocínio socrático da LLM ({}/{})...", self.provider, self.model)
        raw_output = self._call_llm(SOCRATIC_SYSTEM_PROMPT, user_prompt)

        # 4. Dividir pensamento e resposta (Tags <thinking> e <response>)
        thinking = self._extract_tag(raw_output, "thinking")
        response = self._extract_tag(raw_output, "response")

        # Fallback caso a LLM não use as tags estruturadas (Fail-Safe)
        if not response:
            logger.warning("⚠️ LLM não utilizou a tag estruturada <response>. Limpando o retorno bruto.")
            # Remove o bloco de pensamento e tags soltas para o CoT não vazar na resposta.
            cleaned = re.sub(r"<thinking>.*?</thinking>", "", raw_output, flags=re.DOTALL)
            cleaned = re.sub(r"</?(thinking|response)>", "", cleaned).strip()
            response = cleaned or raw_output

        # Blindagem final: nenhuma tag estrutural deve aparecer na resposta exibida.
        response = re.sub(r"</?(thinking|response)>", "", response).strip()

        # Exibir no log o pensamento para fins de telemetria e depuração
        if thinking:
            logger.info("🔭 TELEMETRIA LLM | Pensamento Investigativo (CoT):\n{}", thinking)

        return thinking, response, chunks

    def _call_llm(self, system_prompt: str, user_prompt: str) -> str:
        """
        Wrapper que unifica a chamada de LLM entre diferentes provedores.
        """
        provider = self.provider.lower()

        if provider == "gemini":
            import google.generativeai as genai
            api_key = os.environ.get("GEMINI_API_KEY")
            if not api_key:
                raise ValueError("GEMINI_API_KEY não encontrada nas variáveis de ambiente.")
            genai.configure(api_key=api_key)
            
            model = genai.GenerativeModel(
                model_name=self.model,
                system_instruction=system_prompt
            )
            response = model.generate_content(
                user_prompt,
                generation_config={"temperature": self.temperature}
            )
            try:
                return response.text
            except ValueError:
                if response.candidates and response.candidates[0].content.parts:
                    return response.candidates[0].content.parts[0].text
                return "<response>Erro na geração do Gemini.</response>"

        elif provider in ("groq", "openai", "ollama"):
            from openai import OpenAI
            api_key = None
            base_url = None

            if provider == "groq":
                api_key = os.environ.get("GROQ_API_KEY")
                base_url = "https://api.groq.com/openai/v1"
                if not api_key:
                    raise ValueError("GROQ_API_KEY não encontrada nas variáveis de ambiente.")
            elif provider == "openai":
                api_key = os.environ.get("OPENAI_API_KEY")
                if not api_key:
                    raise ValueError("OPENAI_API_KEY não encontrada nas variáveis de ambiente.")
            elif provider == "ollama":
                api_key = "ollama"  # Valor fictício obrigatório na lib
                base_url = os.environ.get("OLLAMA_BASE_URL", "http://localhost:11434/v1")

            client = OpenAI(api_key=api_key, base_url=base_url)

            completion = client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt}
                ],
                temperature=self.temperature
            )
            return completion.choices[0].message.content

        else:
            raise ValueError(f"LLM Provider '{self.provider}' não é suportado pelo Cérebro Socrático.")

    def _extract_tag(self, text: str, tag_name: str) -> str:
        """
        Extrai o conteúdo de uma tag XML/HTML simples, tolerando malformação.

        Robustez (TCC): LLMs às vezes omitem a tag de fechamento. Tentamos primeiro
        o bloco completo <tag>...</tag>; se não houver fechamento, capturamos da tag
        de abertura até o fim do texto — evitando que a saída crua vaze para a UI.
        """
        # 1) Bloco completo <tag>...</tag>
        match = re.search(f"<{tag_name}>(.*?)</{tag_name}>", text, re.DOTALL)
        if match:
            return match.group(1).strip()
        # 2) Abertura sem fechamento → captura até o fim
        match = re.search(f"<{tag_name}>(.*)", text, re.DOTALL)
        if match:
            # Remove um eventual bloco de outra tag que tenha vindo junto.
            content = re.sub(r"<(thinking|response)>.*", "", match.group(1), flags=re.DOTALL)
            return content.strip() or match.group(1).strip()
        return ""

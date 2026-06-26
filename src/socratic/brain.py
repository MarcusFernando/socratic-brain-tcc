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
import json
from loguru import logger
import chromadb

from src.indexing.vector_store import ChromaVectorStore
from src.socratic.prompts import (
    SOCRATIC_SYSTEM_PROMPT,
    SOCRATIC_USER_TEMPLATE,
    SOCRATIC_SYSTEM_PROMPT_TOOLS,
    SOCRATIC_USER_TEMPLATE_TOOLS,
)


# Esquema da ferramenta de recuperação exposta ao LLM (interface retrieve(query)).
# Mesmo contrato pretendido para reuso no ECO (vault_search v2): query -> {match, contexto}.
BUSCAR_NOTAS_TOOL = {
    "type": "function",
    "function": {
        "name": "buscar_notas",
        "description": (
            "Recupera trechos relevantes das notas pessoais do usuário (cofre) por "
            "busca híbrida (semântica + léxica BM25) com expansão Small-to-Big. "
            "Use para ancorar a pergunta socrática em evidências reais das notas."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "Termo, conceito ou pergunta para buscar nas notas.",
                }
            },
            "required": ["query"],
        },
    },
}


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
        Executa o Loop Socrático.

        OBSERVAÇÃO DE AUDITORIA (TCC):
            Para provedores compatíveis com OpenAI (Groq, OpenAI, Ollama) a recuperação
            é feita por TOOL CALLING — o modelo decide QUANDO chamar `buscar_notas`
            (lazy retrieval / retrieve-on-demand), economizando tokens. Para o Gemini,
            mantém-se a recuperação eager (fallback).

        Returns:
            Tupla (thinking, response, chunks_recuperados)
        """
        logger.info("🔭 TELEMETRIA RAG | Consulta do Usuário: '{}'", user_query)
        if self.provider in ("groq", "openai", "ollama"):
            return self._query_with_tools(user_query, history)
        return self._query_eager(user_query, history)

    def _query_with_tools(self, user_query: str, history: str) -> tuple[str, str, list[dict]]:
        """Loop socrático com recuperação SOB DEMANDA via tool calling."""
        from openai import OpenAI

        api_key, base_url = self._openai_credentials()
        client = OpenAI(api_key=api_key, base_url=base_url)

        messages: list[dict] = [
            {"role": "system", "content": SOCRATIC_SYSTEM_PROMPT_TOOLS},
            {"role": "user",
             "content": SOCRATIC_USER_TEMPLATE_TOOLS.format(history=history, query=user_query)},
        ]
        retrieved: list[dict] = []
        raw_output = ""

        logger.info("🧠 Raciocínio socrático com tool calling ({}/{})...", self.provider, self.model)
        for _ in range(3):  # no máximo 3 rodadas de recuperação
            completion = client.chat.completions.create(
                model=self.model, messages=messages,
                tools=[BUSCAR_NOTAS_TOOL], tool_choice="auto",
                temperature=self.temperature,
            )
            msg = completion.choices[0].message
            if not msg.tool_calls:
                raw_output = msg.content or ""
                break

            messages.append({
                "role": "assistant",
                "content": msg.content or "",
                "tool_calls": [
                    {"id": tc.id, "type": "function",
                     "function": {"name": tc.function.name, "arguments": tc.function.arguments}}
                    for tc in msg.tool_calls
                ],
            })
            for tc in msg.tool_calls:
                try:
                    args = json.loads(tc.function.arguments or "{}")
                except json.JSONDecodeError:
                    args = {}
                q = args.get("query") or user_query
                logger.info("🛠️ buscar_notas(query='{}')", q)
                chunks = self.vector_store.similarity_search(q, top_k=self.top_k)
                retrieved.extend(chunks)
                self._log_chunks(chunks)
                messages.append({
                    "role": "tool", "tool_call_id": tc.id, "name": "buscar_notas",
                    "content": self._format_context(chunks),
                })
        else:
            logger.warning("Limite de rodadas de ferramenta atingido; forçando resposta final.")
            completion = client.chat.completions.create(
                model=self.model, messages=messages, temperature=self.temperature)
            raw_output = completion.choices[0].message.content or ""

        thinking, response = self._split_output(raw_output)
        if thinking:
            logger.info("🔭 TELEMETRIA LLM | Pensamento Investigativo (CoT):\n{}", thinking)
        return thinking, response, self._dedup_chunks(retrieved)

    def _query_eager(self, user_query: str, history: str) -> tuple[str, str, list[dict]]:
        """Loop socrático com recuperação eager (usado pelo provedor Gemini)."""
        chunks = self.vector_store.similarity_search(user_query, top_k=self.top_k)
        self._log_chunks(chunks)

        user_prompt = SOCRATIC_USER_TEMPLATE.format(
            context=self._format_context(chunks), history=history, query=user_query)

        logger.info("🧠 Solicitando raciocínio socrático ({}/{})...", self.provider, self.model)
        raw_output = self._call_llm(SOCRATIC_SYSTEM_PROMPT, user_prompt)

        thinking, response = self._split_output(raw_output)
        if thinking:
            logger.info("🔭 TELEMETRIA LLM | Pensamento Investigativo (CoT):\n{}", thinking)
        return thinking, response, chunks

    # ── Helpers ──────────────────────────────────────────────────────
    def _openai_credentials(self) -> tuple[str, str | None]:
        """Resolve api_key e base_url para provedores compatíveis com OpenAI."""
        if self.provider == "groq":
            key = os.environ.get("GROQ_API_KEY")
            if not key:
                raise ValueError("GROQ_API_KEY não encontrada nas variáveis de ambiente.")
            return key, "https://api.groq.com/openai/v1"
        if self.provider == "openai":
            key = os.environ.get("OPENAI_API_KEY")
            if not key:
                raise ValueError("OPENAI_API_KEY não encontrada nas variáveis de ambiente.")
            return key, None
        if self.provider == "ollama":
            return "ollama", os.environ.get("OLLAMA_BASE_URL", "http://localhost:11434/v1")
        raise ValueError(f"Provider '{self.provider}' não suportado para tool calling.")

    def _format_context(self, chunks: list[dict]) -> str:
        """Formata os chunks recuperados como contexto textual para o LLM."""
        if not chunks:
            return "Nenhum contexto relevante encontrado no banco vetorial."
        parts = []
        for idx, chunk in enumerate(chunks, 1):
            md = chunk["metadata"]
            parts.append(
                f"Documento [{idx}]: {md.get('source_path', 'unknown')}\n"
                f"Caminho: {md.get('heading_path', 'Sem Cabeçalho')}\n"
                f"Tags: {md.get('tags', '')}\n"
                f"Conteúdo:\n{chunk['content']}\n"
                f"--------------------------------------------------"
            )
        return "\n".join(parts)

    def _log_chunks(self, chunks: list[dict]) -> None:
        logger.info("🗄️ Documentos recuperados (Top-{}):", len(chunks))
        for idx, chunk in enumerate(chunks, 1):
            md = chunk["metadata"]
            logger.info("   [{}] Fonte: {} | Caminho: {} | Distância: {:.4f}",
                        idx, md.get("source_path", "unknown"),
                        md.get("heading_path", "Sem Cabeçalho"), chunk.get("distance", 999.0))

    def _split_output(self, raw_output: str) -> tuple[str, str]:
        """Extrai <thinking>/<response> de forma robusta, sem vazar tags na resposta."""
        thinking = self._extract_tag(raw_output, "thinking")
        response = self._extract_tag(raw_output, "response")
        if not response:
            logger.warning("⚠️ LLM não utilizou a tag <response>. Limpando o retorno bruto.")
            cleaned = re.sub(r"<thinking>.*?</thinking>", "", raw_output, flags=re.DOTALL)
            cleaned = re.sub(r"</?(thinking|response)>", "", cleaned).strip()
            response = cleaned or raw_output
        response = re.sub(r"</?(thinking|response)>", "", response).strip()
        return thinking, response

    @staticmethod
    def _dedup_chunks(chunks: list[dict]) -> list[dict]:
        """Remove chunks duplicados (mesmo id) preservando a ordem de chegada."""
        seen: set = set()
        out: list[dict] = []
        for c in chunks:
            cid = c.get("id")
            if cid in seen:
                continue
            seen.add(cid)
            out.append(c)
        return out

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

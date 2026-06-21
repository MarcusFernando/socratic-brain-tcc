import os
import sys
import types

sys.stdout.reconfigure(encoding="utf-8")
mock_vertexai = types.ModuleType('langchain_community.chat_models.vertexai')
mock_vertexai.ChatVertexAI = type('ChatVertexAI', (object,), {})
sys.modules['langchain_community.chat_models.vertexai'] = mock_vertexai

from pathlib import Path
from dotenv import load_dotenv
from loguru import logger
from datasets import Dataset

# Ragas imports
from ragas import evaluate
from ragas.metrics import (
    faithfulness,
    answer_relevancy,
    context_precision,
)
from ragas.llms import LangchainLLMWrapper
from ragas.embeddings import LangchainEmbeddingsWrapper

# Langchain wrappers para o Ragas
from langchain_groq import ChatGroq
from langchain_google_genai import GoogleGenerativeAIEmbeddings

# Imports do Projeto
from src.indexing.vector_store import ChromaVectorStore
from src.socratic.brain import SocraticBrain

import nest_asyncio
nest_asyncio.apply()

def run_evaluation():
    logger.info("Iniciando avaliação quantitativa Ragas...")
    
    # 1. Carrega variáveis de ambiente
    load_dotenv()
    
    if not os.getenv("GROQ_API_KEY"):
        logger.error("GROQ_API_KEY não encontrada no .env")
        sys.exit(1)
        
    if not os.getenv("GEMINI_API_KEY"):
        logger.error("GEMINI_API_KEY não encontrada no .env")
        sys.exit(1)

    # 2. Inicializa o Cérebro Socrático
    logger.info("Inicializando SocraticBrain e Vector Store...")
    vector_store = ChromaVectorStore(persist_dir="data/processed/chroma")
    brain = SocraticBrain(vector_store=vector_store, provider="groq", model="llama-3.3-70b-versatile")
    
    # 3. Conjunto de Teste (Ground Truths)
    test_cases = [
        {
            "question": "O que é encapsulamento e quais as suas vantagens?",
            "ground_truth": "Encapsulamento é como uma conteinerização que cria uma fronteira. Suas vantagens incluem diminuir a carga mental, facilitar testes (mocking) e centralizar regras de integridade."
        },
        {
            "question": "O que a classe NoteLoader faz no Diagrama UML?",
            "ground_truth": "A classe NoteLoader possui o atributo path, e os métodos load_markdown e extract_frontmatter."
        },
        {
            "question": "Se um produto nunca pode ter estoque negativo, qual vantagem do encapsulamento se aplica?",
            "ground_truth": "Aplica-se a vantagem de centralizar regras de integridade: a regra de que o estoque não pode ser negativo é colocada dentro do próprio método de acesso (ex.: atualizarEstoque()), de modo que o encapsulamento barra qualquer operação que tente violá-la, em vez de exigir que cada módulo lembre da regra."
        }
    ]
    
    questions = []
    answers = []
    contexts = []
    ground_truths = []
    
    # 4. Geração de Respostas (Inference)
    logger.info(f"Executando {len(test_cases)} perguntas contra o SocraticBrain...")
    
    for case in test_cases:
        query = case["question"]
        logger.info(f"Q: {query}")
        
        # A inferência real
        thinking, response_text, sources = brain.query(query)
        
        # O SocraticBrain retorna thinking, response, chunks
        # Ragas avalia a resposta final.
        answer_text = response_text
            
        # Pegar os textos dos contextos recuperados
        retrieved_contexts = [source["content"] for source in sources]
        
        questions.append(query)
        answers.append(answer_text)
        contexts.append(retrieved_contexts)
        ground_truths.append(case["ground_truth"])
        
    # 5. Formatar como Dataset HuggingFace
    data = {
        "question": questions,
        "answer": answers,
        "contexts": contexts,
        "ground_truth": ground_truths
    }
    
    dataset = Dataset.from_dict(data)
    
    # 6. Configurar Modelos Juízes do Ragas (LLM-as-a-judge)
    logger.info("Configurando Modelos Juízes (Groq LLM e Gemini Embeddings)...")
    
    from langchain_google_genai import ChatGoogleGenerativeAI
    
    # Juiz para avaliar as métricas baseadas em texto (LLM)
    judge_llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash", temperature=0.0)
    ragas_llm = LangchainLLMWrapper(judge_llm)
    
    from langchain_community.embeddings import HuggingFaceEmbeddings
    
    # Juiz para avaliar as métricas baseadas em embeddings (local, sem limite de cota)
    judge_embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    ragas_embeddings = LangchainEmbeddingsWrapper(judge_embeddings)
    
    # 7. Rodar a Avaliação
    logger.info("Executando métricas Ragas (Faithfulness, Context Precision, Answer Relevancy)...")
    
    metrics = [
        faithfulness,
        context_precision,
        answer_relevancy,
    ]
    
    result = evaluate(
        dataset=dataset,
        metrics=metrics,
        llm=ragas_llm,
        embeddings=ragas_embeddings
    )
    
    # 8. Exportar Resultados
    logger.info("Avaliação concluída!")
    df = result.to_pandas()
    
    # 8. Exportar Resultados
    md_table = df.to_markdown(index=False)
    
    print("\n\n" + "="*80)
    print("🏆 RESULTADOS DA AVALIAÇÃO RAGAS (Copiável para TCC)")
    print("="*80 + "\n")
    print(md_table)
    print("\n" + "="*80)
    
    # Salvar em arquivo docs/avaliacao_ragas.md
    out_path = Path("docs/avaliacao_ragas.md")
    out_path.parent.mkdir(exist_ok=True)
    
    with open(out_path, "w", encoding="utf-8") as f:
        f.write("# Resultados da Avaliação (Ragas)\n\n")
        f.write(md_table)
        f.write("\n")
        
    logger.info(f"Tabela salva em: {out_path}")


if __name__ == "__main__":
    run_evaluation()

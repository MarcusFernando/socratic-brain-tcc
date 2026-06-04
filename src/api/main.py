import os
import sys
from contextlib import asynccontextmanager
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from dotenv import load_dotenv
from loguru import logger

# Adiciona o diretório raiz ao PYTHONPATH para os imports
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(__file__))))

from src.indexing.vector_store import ChromaVectorStore
from src.socratic.brain import SocraticBrain

# Carrega variáveis de ambiente (.env)
load_dotenv()

# Instâncias globais da API
vector_store: ChromaVectorStore = None
socratic_brain: SocraticBrain = None

@asynccontextmanager
async def lifespan(app: FastAPI):
    global vector_store, socratic_brain
    logger.info("Inicializando recursos da API Socrática...")
    
    # Inicializa o Vector Store do ChromaDB
    try:
        vector_store = ChromaVectorStore(persist_dir="data/processed/chroma")
        # Inicia o Cérebro Socrático com Groq (padrão — economia de quota)
        socratic_brain = SocraticBrain(vector_store=vector_store)
        logger.info("Recursos da API Socrática carregados com sucesso.")
    except Exception as e:
        logger.error(f"Erro ao inicializar dependências: {e}")
        # Mesmo com erro, subimos a API para não quebrar silentamente,
        # mas as requisições falharão apropriadamente
    
    yield
    
    logger.info("Encerrando recursos da API Socrática...")

app = FastAPI(
    title="Assistente Socrático API",
    description="API do Motor Socrático e RAG baseada em Notas PKM",
    version="1.0.0",
    lifespan=lifespan
)

class QueryRequest(BaseModel):
    query: str
    history: str = ""

class QueryResponse(BaseModel):
    thinking: str
    response: str
    chunks: list[dict]

@app.post("/query", response_model=QueryResponse)
async def ask_socratic(request: QueryRequest):
    """
    Endpoint principal para inferência do Assistente Socrático.
    Recebe a pergunta do usuário, o histórico de chat e retorna o raciocínio (thinking),
    a resposta final formatada e os chunks recuperados para telemetria.
    """
    if not socratic_brain:
        raise HTTPException(status_code=503, detail="Motor socrático não está disponível no momento.")
        
    try:
        thinking, response, chunks = socratic_brain.query(request.query, request.history)
        return QueryResponse(
            thinking=thinking,
            response=response,
            chunks=chunks
        )
    except ValueError as ve:
        logger.error(f"Erro de validação (ex: API key ausente): {ve}")
        raise HTTPException(status_code=400, detail=str(ve))
    except Exception as e:
        logger.exception("Erro interno na consulta socrática:")
        raise HTTPException(status_code=500, detail=f"Erro interno do servidor: {str(e)}")

@app.get("/health")
async def health_check():
    status = "healthy" if socratic_brain is not None else "degraded"
    return {"status": status}

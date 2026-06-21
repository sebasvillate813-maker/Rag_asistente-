"""
Configuración centralizada del sistema RAG.
Ajusta aquí el nombre del asistente, el documento fuente y los parámetros
de chunking / recuperación.
"""

import os
from dotenv import load_dotenv

load_dotenv()

# --- Identidad del asistente -------------------------------------------------
ASSISTANT_NAME = "Feynman"
ASSISTANT_ROLE = (
    "asistente técnico especializado en física universitaria "
    "(mecánica, ondas y termodinámica)"
)

# --- Documento fuente ---------------------------------------------------------
PDF_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "documento.pdf")
DOCUMENT_LABEL = "University Physics, Volume 1 (OpenStax)"

# --- Chunking ------------------------------------------------------------------
CHUNK_SIZE = 1000          # caracteres aproximados por fragmento
CHUNK_OVERLAP = 150        # solapamiento entre fragmentos consecutivos

# --- Embeddings y almacenamiento vectorial -------------------------------------
EMBEDDING_MODEL = "all-MiniLM-L6-v2"   # modelo local (sentence-transformers), sin costo de API
CHROMA_DB_DIR = os.path.join(os.path.dirname(__file__), "..", "chroma_db")
COLLECTION_NAME = "documento_especializado"

# --- Recuperación ----------------------------------------------------------------
TOP_K = 5                  # número de fragmentos recuperados por pregunta

# --- Modelo generador (LLM) ------------------------------------------------------
# Soporta dos proveedores intercambiables, definidos en LLM_PROVIDER (.env):
#   - "ollama" (RECOMENDADO): modelo corriendo localmente, 100% gratis, sin API key,
#     sin límites de cuota. Requiere tener Ollama instalado (https://ollama.com).
#   - "gemini": API en la nube de Google, gratis con límites diarios bajos.
# Si no se define LLM_PROVIDER, se usa "ollama" por defecto.

OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "llama3.2:3b")
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")

GEMINI_MODEL = "gemini-2.0-flash"
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")

_provider_env = os.getenv("LLM_PROVIDER", "").strip().lower()
if _provider_env in {"ollama", "gemini"}:
    LLM_PROVIDER = _provider_env
else:
    LLM_PROVIDER = "ollama"  # valor por defecto: gratis, local, sin cuotas

ACTIVE_MODEL = OLLAMA_MODEL if LLM_PROVIDER == "ollama" else GEMINI_MODEL

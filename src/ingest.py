"""
Pipeline de ingestión del documento:
1. Carga del PDF (página por página, conservando el número de página).
2. División en chunks con solapamiento.
3. Generación de embeddings (modelo local sentence-transformers).
4. Almacenamiento persistente en ChromaDB.

Ejecutar como script independiente:
    python src/ingest.py
"""

import os
import re
import sys

from pypdf import PdfReader
from tqdm import tqdm
import chromadb
from chromadb.utils import embedding_functions

import config

# Patrones heurísticos para detectar capítulo y sección en libros técnicos
# (ajusta o agrega patrones según el formato de tu documento).
PATRON_CAPITULO = re.compile(
    r"(CAP[IÍ]TULO\s+\d+|CHAPTER\s+\d+)", re.IGNORECASE
)
PATRON_SECCION = re.compile(
    r"\b(\d{1,2}\.\d{1,2})\b"
)


def detectar_capitulo_seccion(texto: str):
    """
    Busca en el texto referencias de capítulo (p. ej. 'Chapter 5') y
    sección/ecuación (p. ej. '5.3') usando expresiones regulares simples.
    Devuelve (capitulo, seccion) o (None, None) si no se encuentran.
    """
    capitulo = None
    seccion = None

    m_cap = PATRON_CAPITULO.search(texto)
    if m_cap:
        capitulo = m_cap.group(1).strip()

    m_sec = PATRON_SECCION.search(texto)
    if m_sec:
        seccion = m_sec.group(1).strip()

    return capitulo, seccion


def cargar_pdf(pdf_path: str):
    """Carga el PDF y devuelve una lista de (texto, numero_pagina)."""
    if not os.path.exists(pdf_path):
        sys.exit(
            f"[ERROR] No se encontró el PDF en: {pdf_path}\n"
            f"Coloca tu documento (mínimo 30 páginas) en la carpeta 'data/' "
            f"con el nombre 'documento.pdf', o ajusta PDF_PATH en config.py."
        )

    reader = PdfReader(pdf_path)
    paginas = []
    for i, page in enumerate(reader.pages, start=1):
        texto = page.extract_text() or ""
        texto = texto.strip()
        if texto:
            paginas.append((texto, i))

    if len(paginas) < 30:
        print(
            f"[AVISO] El documento tiene {len(paginas)} páginas con texto extraíble. "
            f"Se recomienda un documento con al menos 30 páginas."
        )

    return paginas


def chunkear_texto(paginas, chunk_size=1000, overlap=150):
    """
    Divide el texto de cada página en fragmentos (chunks) con solapamiento.
    Cada chunk conserva el número de página de origen, y el capítulo/sección
    detectados heurísticamente, para trazabilidad fina (útil en libros técnicos
    que numeran ecuaciones y secciones, ej. 'Ecuación 5.3').
    """
    chunks = []
    for texto, num_pagina in paginas:
        capitulo, seccion = detectar_capitulo_seccion(texto)
        inicio = 0
        while inicio < len(texto):
            fin = inicio + chunk_size
            fragmento = texto[inicio:fin].strip()
            if fragmento:
                cap_frag, sec_frag = detectar_capitulo_seccion(fragmento)
                chunks.append({
                    "texto": fragmento,
                    "pagina": num_pagina,
                    "capitulo": cap_frag or capitulo,
                    "seccion": sec_frag or seccion,
                })
            inicio += chunk_size - overlap
    return chunks


def construir_base_vectorial(chunks):
    """Genera embeddings y los almacena en una colección persistente de ChromaDB."""
    cliente = chromadb.PersistentClient(path=config.CHROMA_DB_DIR)

    funcion_embedding = embedding_functions.SentenceTransformerEmbeddingFunction(
        model_name=config.EMBEDDING_MODEL
    )

    try:
        cliente.delete_collection(config.COLLECTION_NAME)
    except Exception:
        pass

    coleccion = cliente.create_collection(
        name=config.COLLECTION_NAME,
        embedding_function=funcion_embedding,
        metadata={"hnsw:space": "cosine"},
    )

    lote = 100
    for i in tqdm(range(0, len(chunks), lote), desc="Generando embeddings"):
        grupo = chunks[i : i + lote]
        ids = [f"chunk_{i + j}" for j in range(len(grupo))]
        documentos = [c["texto"] for c in grupo]
        metadatos = [
            {
                "pagina": c["pagina"],
                "capitulo": c["capitulo"] or "N/A",
                "seccion": c["seccion"] or "N/A",
            }
            for c in grupo
        ]
        coleccion.add(ids=ids, documents=documentos, metadatas=metadatos)

    return coleccion


def ejecutar_ingesta():
    print(f"[1/4] Cargando documento: {config.PDF_PATH}")
    paginas = cargar_pdf(config.PDF_PATH)
    print(f"      Páginas con texto: {len(paginas)}")

    print(f"[2/4] Creando chunks (tamaño={config.CHUNK_SIZE}, overlap={config.CHUNK_OVERLAP})")
    chunks = chunkear_texto(paginas, config.CHUNK_SIZE, config.CHUNK_OVERLAP)
    print(f"      Total de chunks: {len(chunks)}")

    print(f"[3/4] Generando embeddings con modelo: {config.EMBEDDING_MODEL}")
    print(f"[4/4] Almacenando en ChromaDB: {config.CHROMA_DB_DIR}")
    construir_base_vectorial(chunks)

    print("\n✅ Ingesta completada. La base vectorial está lista para consultas.")


if __name__ == "__main__":
    ejecutar_ingesta()

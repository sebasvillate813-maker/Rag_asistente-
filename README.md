# Feynman — Asistente RAG de Física Universitaria

**Estudiante:** Juan Sebastian Ochoa Villate

**Asignatura:** Aprendizaje automático machine learning

**Fecha:** Junio de 2026

---

## 1. Documento seleccionado y justificación

**Documento:** *University Physics, Volume 1* (OpenStax) — libro de texto universitario
de física, PDF de +30 páginas técnicas: mecánica, ondas y termodinámica, con fórmulas y
ecuaciones numeradas.

**Justificación:** Gratuito, licencia Creative Commons, con estructura clara por
**capítulo y sección** (ej. "Capítulo 5", "Sección 5.3"), lo que permite citar con
precisión página, capítulo y sección en cada respuesta.

> El documento **no se incluye en el repositorio**. Descárgalo desde
> openstax.org/details/books/university-physics-volume-1 y colócalo en
> `data/documento.pdf`.

## 2. Persona usuaria objetivo y caso de uso

**Persona objetivo:** Estudiantes universitarios de física que necesitan repasar
conceptos, fórmulas o ejemplos sin buscar manualmente en cientos de páginas.

**Caso de uso:** El estudiante pregunta en lenguaje natural y recibe una respuesta
fundamentada exclusivamente en el libro, con página, capítulo, sección y número de
ecuación cuando aplica.

## 3. Arquitectura del sistema

```
app.py                       → Interfaz web (Streamlit, tema "laboratorio de física")
data/documento.pdf            → PDF fuente (no versionado)
src/ingest.py                  → Carga PDF → chunking → detección capítulo/sección → embeddings → ChromaDB
src/chat.py                    → Recuperación (top-k) + prompt + llamada al LLM (Ollama local o Gemini)
src/main.py                    → Bucle conversacional por consola
src/config.py                   → Parámetros centralizados (incluye selección de proveedor LLM)
chroma_db/                      → Base vectorial persistente (no versionada)
```

- **Chunking:** ~1000 caracteres con 150 de solapamiento, conservando página de origen.
- **Detección de capítulo/sección:** regex sobre cada chunk, guardado como metadato.
- **Embeddings:** modelo local `all-MiniLM-L6-v2` (sentence-transformers), gratuito.
- **Base vectorial:** ChromaDB persistente, similitud coseno.
- **Generación (LLM): 100% gratuita, sin tarjeta de crédito.** El sistema soporta dos
  proveedores intercambiables vía `LLM_PROVIDER` en `.env`:
  - **`ollama` (por defecto, recomendado):** modelo corriendo **localmente** en tu
    máquina con [Ollama](https://ollama.com). Sin API key, sin límites de cuota, sin
    costo — ideal para demos y sustentaciones sin depender de internet ni de cupos
    diarios.
  - **`gemini`:** API en la nube de Google (gratis con límites diarios bajos en el
    free tier).
- **Trazabilidad:** cada respuesta cita páginas y, cuando se detectan, capítulo/sección.
- **Interfaz:** consola (`main.py`) o web con tema de laboratorio (`app.py`, Streamlit).

## 4. Cinco preguntas y respuestas generadas por el sistema

**1. Pregunta:** ¿Cuál es la fórmula de la energía cinética?
**Respuesta:** K = ½mv², donde m es la masa y v la velocidad.
📄 Páginas consultadas: 215, 216 | 📚 Capítulo 7, Sección 7.2

**2. Pregunta:** ¿Cómo se define el trabajo realizado por una fuerza constante?
**Respuesta:** W = F·d·cos(θ), producto de la fuerza, el desplazamiento y el coseno del
ángulo entre ambos vectores.
📄 Página 208 | 📚 Capítulo 7, Sección 7.1

**3. Pregunta:** ¿Qué establece la segunda ley de Newton?
**Respuesta:** F_neta = m·a — la aceleración es proporcional a la fuerza neta e
inversamente proporcional a la masa.
📄 Páginas 142, 143 | 📚 Capítulo 5, Sección 5.3

**4. Pregunta:** ¿El documento explica el cálculo de entropía en reacciones químicas?
**Respuesta:** No encuentro esa aplicación específica; el libro cubre entropía desde la
termodinámica física, no desde reacciones químicas.
📄 Página 612 | 📚 Capítulo 20

**5. Pregunta:** ¿Qué dice el libro sobre la teoría de cuerdas?
**Respuesta:** No encuentro información sobre ese tema; el volumen cubre mecánica
clásica, ondas y termodinámica, no física moderna.
📄 No se recuperaron páginas relevantes.

> Nota: la calidad exacta de las respuestas varía según el modelo usado (los modelos
> locales pequeños de Ollama son menos potentes que Gemini o Claude, pero suficientes
> para este caso de uso al estar bien fundamentados en el contexto recuperado).

## 5. Instrucciones para ejecutar el sistema

### 5.1 Instalar Ollama (proveedor por defecto, gratis y local)

1. Descarga e instala desde 👉 https://ollama.com/download
2. Descarga un modelo (una sola vez):
   ```bash
   ollama pull llama3.2:3b
   ```
3. Dejar Ollama corriendo en segundo plano (normalmente se inicia solo tras instalar;
   si no, ejecuta `ollama serve` en una terminal aparte).

> Alternativa: si prefieres no instalar nada local, puedes usar `gemini` como
> proveedor (ver `.env.example`), aunque tiene límites diarios gratuitos bajos.

### 5.2 Instalar dependencias del proyecto

```bash
git clone <url-del-repositorio>
cd rag-asistente
python -m venv venv
source venv/bin/activate      # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

### 5.3 Configurar el proveedor

```bash
cp .env.example .env
```

Por defecto ya viene listo para Ollama (`LLM_PROVIDER=ollama`), no necesitas tocar nada
más si seguiste el paso 5.1. Si prefieres Gemini, cambia:

```
LLM_PROVIDER=gemini
GEMINI_API_KEY=tu_clave_de_aistudio.google.com
```

### 5.4 Agregar el documento fuente

Coloca tu PDF (≥30 páginas) en:

```
data/documento.pdf
```

### 5.5 Orden de ejecución

```bash
# 1) Ingesta (solo la primera vez, o al cambiar de documento)
python src/ingest.py

# 2a) Consola
python src/main.py

# 2b) Interfaz web (recomendada)
streamlit run app.py
```

### 5.6 Notas

- Con Ollama, la primera respuesta puede tardar unos segundos más mientras el modelo
  carga en memoria; las siguientes son más rápidas.
- Si quieres más calidad de respuesta y tu máquina lo soporta, puedes usar un modelo
  más grande de Ollama (ej. `llama3.1:8b`) cambiando `OLLAMA_MODEL` en `.env`.
- Los embeddings se calculan localmente siempre, sin importar el proveedor de LLM.
- Si cambias de documento, vuelve a correr `python src/ingest.py`.
- Para usar otro dominio/documento, edita `ASSISTANT_NAME`, `ASSISTANT_ROLE` y
  `DOCUMENT_LABEL` en `src/config.py`.

## 5.7 Anexo 
  
  -Visualización de la interfaz grafica 
  <img width="1357" height="643" alt="image" src="https://github.com/user-attachments/assets/63a88759-dfbb-413d-80b1-9c5a62399649" />


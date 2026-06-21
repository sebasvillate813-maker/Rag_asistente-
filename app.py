"""
Interfaz web del asistente RAG, construida con Streamlit.
Tema visual: "laboratorio de física" (oscuro, acentos cian/dorado).

Ejecutar:
    streamlit run app.py

Requisitos previos:
    1. Haber ejecutado 'python src/ingest.py' al menos una vez.
    2. Tener configurada ANTHROPIC_API_KEY o GEMINI_API_KEY (según LLM_PROVIDER en .env).
"""

import os
import sys

import streamlit as st

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))

import config
from chat import AsistenteRAG


st.set_page_config(
    page_title=config.ASSISTANT_NAME,
    page_icon="⚛️",
    layout="centered",
)

AVATAR_USUARIO = "🧑‍🔬"
AVATAR_ASISTENTE = "⚛️"

CSS_LABORATORIO = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500&display=swap');

html, body, [class*="css"] {
    font-family: 'Space Grotesk', sans-serif;
}

.stApp {
    background:
        radial-gradient(circle at 15% 20%, rgba(56, 189, 248, 0.08) 0%, transparent 35%),
        radial-gradient(circle at 85% 10%, rgba(250, 204, 21, 0.06) 0%, transparent 30%),
        radial-gradient(circle at 50% 90%, rgba(56, 189, 248, 0.05) 0%, transparent 40%),
        #0b1120;
    color: #e2e8f0;
}

.lab-header {
    text-align: center;
    padding: 1.6rem 1rem 1.2rem 1rem;
    border-radius: 16px;
    background: linear-gradient(135deg, rgba(56,189,248,0.10), rgba(15,23,42,0.4));
    border: 1px solid rgba(56, 189, 248, 0.25);
    margin-bottom: 1.4rem;
}
.lab-header h1 {
    font-size: 2.1rem;
    font-weight: 700;
    margin: 0;
    background: linear-gradient(90deg, #38bdf8, #facc15);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    letter-spacing: 0.5px;
}
.lab-header p {
    color: #94a3b8;
    font-size: 0.92rem;
    margin: 0.35rem 0 0 0;
}
.lab-header .doc-tag {
    display: inline-block;
    margin-top: 0.6rem;
    padding: 0.25rem 0.8rem;
    border-radius: 999px;
    background: rgba(250, 204, 21, 0.1);
    border: 1px solid rgba(250, 204, 21, 0.3);
    color: #facc15;
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.78rem;
}

[data-testid="stChatMessage"] {
    background: rgba(30, 41, 59, 0.55);
    border: 1px solid rgba(148, 163, 184, 0.15);
    border-radius: 14px;
    padding: 0.4rem 0.6rem;
    margin-bottom: 0.6rem;
}

[data-testid="stChatMessage"] em, [data-testid="stChatMessage"] p {
    line-height: 1.55;
}

[data-testid="stChatInput"] textarea {
    font-family: 'Space Grotesk', sans-serif;
}

section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #0f172a, #0b1120);
    border-right: 1px solid rgba(56, 189, 248, 0.15);
}
section[data-testid="stSidebar"] h2, section[data-testid="stSidebar"] h3 {
    color: #38bdf8;
}
section[data-testid="stSidebar"] .stMarkdown p {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.85rem;
    color: #cbd5e1;
}

.stButton button {
    background: linear-gradient(135deg, #38bdf8, #0ea5e9);
    color: #0b1120;
    font-weight: 600;
    border: none;
    border-radius: 10px;
}
.stButton button:hover {
    background: linear-gradient(135deg, #facc15, #eab308);
    color: #0b1120;
}

.lab-divider {
    text-align: center;
    color: #475569;
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.75rem;
    letter-spacing: 3px;
    margin: 0.6rem 0 1.2rem 0;
}
</style>
"""


@st.cache_resource(show_spinner="🔭 Calibrando instrumentos y cargando la base de conocimiento...")
def cargar_asistente():
    return AsistenteRAG()


def mensaje_bienvenida(texto_extra: str = "") -> dict:
    return {
        "role": "assistant",
        "content": (
            f"¡Bienvenido/a{texto_extra} al laboratorio! Soy **{config.ASSISTANT_NAME}**. "
            f"Pregúntame lo que quieras sobre *{config.DOCUMENT_LABEL}* y te "
            f"responderé con la evidencia exacta del documento, citando página, "
            f"capítulo y sección. 🔭⚛️"
        ),
    }


def main():
    st.markdown(CSS_LABORATORIO, unsafe_allow_html=True)

    st.markdown(
        f"""
        <div class="lab-header">
            <h1>⚛️ {config.ASSISTANT_NAME}</h1>
            <p>{config.ASSISTANT_ROLE.capitalize()}</p>
            <span class="doc-tag">📖 {config.DOCUMENT_LABEL}</span>
        </div>
        """,
        unsafe_allow_html=True,
    )

    try:
        asistente = cargar_asistente()
    except RuntimeError as e:
        st.error(str(e))
        st.info(
            "Pasos sugeridos:\n"
            "1. Verifica que `data/documento.pdf` exista.\n"
            "2. Ejecuta `python src/ingest.py` para construir la base vectorial.\n"
            "3. Si usas Ollama (opción por defecto, gratis): verifica que esté "
            "instalado y corriendo (`ollama serve`) y que el modelo esté descargado "
            "(`ollama pull llama3.2:3b`).\n"
            "4. Si usas Gemini: configura `GEMINI_API_KEY` en tu `.env` y define "
            "`LLM_PROVIDER=gemini`."
        )
        st.stop()

    # El mensaje de bienvenida vive DENTRO del historial desde el inicio,
    # para que la estructura del DOM no cambie entre ejecuciones (evita
    # errores de reconciliación de React/Streamlit como 'removeChild').
    if "mensajes_ui" not in st.session_state:
        st.session_state.mensajes_ui = [mensaje_bienvenida()]

    with st.sidebar:
        st.markdown("## 🔬 Panel de control")
        st.markdown(f"**Proveedor:** `{config.LLM_PROVIDER}`")
        st.markdown(f"**Modelo:** `{config.ACTIVE_MODEL}`")
        st.markdown(f"**Embeddings:** `{config.EMBEDDING_MODEL}`")
        st.markdown(f"**Fragmentos recuperados (Top-K):** `{config.TOP_K}`")
        st.markdown("---")
        st.markdown(
            "💡 *Las respuestas se generan únicamente con base en el documento "
            "indexado. Si la información no está allí, el asistente lo indicará "
            "explícitamente.*"
        )
        st.markdown("---")
        if st.button("🗑️ Reiniciar experimento"):
            st.session_state.mensajes_ui = [mensaje_bienvenida(" de nuevo")]
            asistente.historial = []
            st.rerun()

    st.markdown(
        '<div class="lab-divider">— INICIO DE LA SESIÓN EXPERIMENTAL —</div>',
        unsafe_allow_html=True,
    )

    for mensaje in st.session_state.mensajes_ui:
        avatar = AVATAR_USUARIO if mensaje["role"] == "user" else AVATAR_ASISTENTE
        with st.chat_message(mensaje["role"], avatar=avatar):
            st.markdown(mensaje["content"])

    pregunta = st.chat_input("Escribe tu pregunta sobre el documento...")
    if pregunta:
        st.session_state.mensajes_ui.append({"role": "user", "content": pregunta})
        with st.chat_message("user", avatar=AVATAR_USUARIO):
            st.markdown(pregunta)

        with st.chat_message("assistant", avatar=AVATAR_ASISTENTE):
            with st.spinner("🧪 Analizando el documento y formulando la respuesta..."):
                try:
                    respuesta = asistente.preguntar(pregunta)
                except Exception as e:
                    respuesta = f"⚠️ Ocurrió un error al generar la respuesta: {e}"
            st.markdown(respuesta)

        st.session_state.mensajes_ui.append({"role": "assistant", "content": respuesta})


if __name__ == "__main__":
    main()

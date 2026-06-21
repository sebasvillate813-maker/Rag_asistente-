"""
Punto de entrada del asistente conversacional.

Ejecutar:
    python src/main.py

Requisitos previos:
    1. Haber ejecutado 'python src/ingest.py' al menos una vez.
    2. Tener Ollama instalado y corriendo (LLM_PROVIDER=ollama, opción por defecto,
       gratis y sin API key), o GEMINI_API_KEY configurada si usas LLM_PROVIDER=gemini.
"""

import config
from chat import AsistenteRAG


def main():
    print("=" * 70)
    print(f" {config.ASSISTANT_NAME} — {config.ASSISTANT_ROLE}")
    print(f" Documento: {config.DOCUMENT_LABEL}")
    print(f" Proveedor LLM: {config.LLM_PROVIDER} ({config.ACTIVE_MODEL})")
    print("=" * 70)
    print("Escribe tu pregunta y presiona Enter. Escribe 'salir' para terminar.\n")

    try:
        asistente = AsistenteRAG()
    except RuntimeError as e:
        print(f"[ERROR] {e}")
        return

    while True:
        pregunta = input("Tú: ").strip()
        if not pregunta:
            continue
        if pregunta.lower() in {"salir", "exit", "quit"}:
            print(f"\n{config.ASSISTANT_NAME}: ¡Hasta luego!")
            break

        try:
            respuesta = asistente.preguntar(pregunta)
        except Exception as e:
            print(f"[ERROR al generar respuesta] {e}\n")
            continue

        print(f"\n{config.ASSISTANT_NAME}: {respuesta}\n")
        print("-" * 70)


if __name__ == "__main__":
    main()

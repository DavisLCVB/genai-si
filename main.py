"""
Ejemplo de IA Generativa usando Gemini API de Google
Este script demuestra diferentes casos de uso de IA generativa.
"""

import os
import google.generativeai as genai
from dotenv import load_dotenv


def ejemplo_generacion_texto():
    """Ejemplo 1: Generación de texto creativo"""
    print("\n" + "="*60)
    print("EJEMPLO 1: Generación de Texto Creativo")
    print("="*60)

    load_dotenv()
    genai.configure(api_key=os.getenv("GEMINI_API_KEY"))
    model = genai.GenerativeModel("gemini-2.5-flash")

    prompt = "Escribe un poema corto sobre la inteligencia artificial"

    response = model.generate_content(prompt)

    print(f"\nPrompt: {prompt}")
    print(f"\nRespuesta de Gemini:\n{response.text}")


def ejemplo_conversacion():
    """Ejemplo 2: Conversación con contexto"""
    print("\n" + "="*60)
    print("EJEMPLO 2: Conversación con Contexto")
    print("="*60)

    load_dotenv()
    genai.configure(api_key=os.getenv("GEMINI_API_KEY"))
    model = genai.GenerativeModel("gemini-2.5-flash")

    # Iniciar una conversación (chat)
    chat = model.start_chat(history=[])

    print("\nConversación:")

    # Primer mensaje
    mensaje1 = "¿Cuál es la capital de Francia?"
    print(f"Usuario: {mensaje1}")
    response1 = chat.send_message(mensaje1)
    print(f"Gemini: {response1.text}")

    # Segundo mensaje con contexto
    mensaje2 = "¿Qué monumentos famosos hay allí?"
    print(f"Usuario: {mensaje2}")
    response2 = chat.send_message(mensaje2)
    print(f"Gemini: {response2.text}")


def ejemplo_generacion_codigo():
    """Ejemplo 3: Generación de código"""
    print("\n" + "="*60)
    print("EJEMPLO 3: Generación de Código")
    print("="*60)

    load_dotenv()
    genai.configure(api_key=os.getenv("GEMINI_API_KEY"))
    model = genai.GenerativeModel("gemini-2.5-flash")

    prompt = "Escribe una función en Python que calcule los números de Fibonacci hasta n términos"

    response = model.generate_content(prompt)

    print(f"\nPrompt: {prompt}")
    print(f"\nCódigo generado:\n{response.text}")


def ejemplo_analisis_texto():
    """Ejemplo 4: Análisis de sentimiento"""
    print("\n" + "="*60)
    print("EJEMPLO 4: Análisis de Sentimiento")
    print("="*60)

    load_dotenv()
    genai.configure(api_key=os.getenv("GEMINI_API_KEY"))
    model = genai.GenerativeModel("gemini-1.5-flash")

    texto = "Me encanta usar IA generativa, es increíblemente útil y me ayuda a ser más productivo."
    prompt = f"Analiza el sentimiento del siguiente texto y clasifícalo como positivo, negativo o neutral. Texto: '{texto}'"

    response = model.generate_content(prompt)

    print(f"\nTexto a analizar: {texto}")
    print(f"\nAnálisis:\n{response.text}")


def ejemplo_streaming():
    """Ejemplo 5: Streaming de respuestas"""
    print("\n" + "="*60)
    print("EJEMPLO 5: Streaming de Respuestas")
    print("="*60)

    load_dotenv()
    genai.configure(api_key=os.getenv("GEMINI_API_KEY"))
    model = genai.GenerativeModel("gemini-2.5-flash")

    prompt = "Explica en 3 oraciones qué es el aprendizaje automático"

    print(f"\nPrompt: {prompt}")
    print("\nRespuesta (streaming):")

    response = model.generate_content(prompt, stream=True)
    for chunk in response:
        print(chunk.text, end="", flush=True)

    print("\n")


def ejemplo_multimodal():
    """Ejemplo 6: Generación con imagen (multimodal)"""
    print("\n" + "="*60)
    print("EJEMPLO 6: Análisis de Contenido Multimodal")
    print("="*60)

    load_dotenv()
    genai.configure(api_key=os.getenv("GEMINI_API_KEY"))
    model = genai.GenerativeModel("gemini-2.5-flash")

    prompt = """Describe una imagen hipotética de un atardecer en la playa.
    Incluye detalles sobre los colores, el ambiente y las emociones que evoca."""

    response = model.generate_content(prompt)

    print(f"\nPrompt: {prompt}")
    print(f"\nRespuesta:\n{response.text}")


def ejemplo_parametros_generacion():
    """Ejemplo 7: Control de parámetros de generación"""
    print("\n" + "="*60)
    print("EJEMPLO 7: Control de Parámetros de Generación")
    print("="*60)

    load_dotenv()
    genai.configure(api_key=os.getenv("GEMINI_API_KEY"))

    # Configurar parámetros de generación
    generation_config = genai.types.GenerationConfig(
        temperature=0.9,  # Mayor creatividad
        top_p=1,
        top_k=1,
        max_output_tokens=2048,
    )

    model = genai.GenerativeModel(
        "gemini-1.5-flash",
        generation_config=generation_config
    )

    prompt = "Inventa un nombre creativo para una startup de tecnología"

    print(f"\nPrompt: {prompt}")
    print(f"Parámetros: temperature=0.9 (alta creatividad)")

    # Generar 3 respuestas diferentes
    for i in range(3):
        response = model.generate_content(prompt)
        print(f"\nOpción {i+1}: {response.text}")


def main():
    """Función principal que ejecuta todos los ejemplos"""
    print("\n🤖 EJEMPLOS DE IA GENERATIVA CON GEMINI")
    print("=" * 60)

    # Verificar que la API key está configurada
    load_dotenv()
    if not os.getenv("GEMINI_API_KEY"):
        print("\n❌ Error: No se encontró GEMINI_API_KEY")
        print("Por favor, crea un archivo .env con tu API key:")
        print("GEMINI_API_KEY=tu-api-key-aqui")
        print("\nObtén tu API key en: https://makersuite.google.com/app/apikey")
        return

    try:
        # Ejecutar ejemplos
        ejemplo_generacion_texto()
        ejemplo_conversacion()
        ejemplo_generacion_codigo()
        ejemplo_analisis_texto()
        ejemplo_streaming()
        ejemplo_multimodal()
        ejemplo_parametros_generacion()

        print("\n" + "="*60)
        print("✅ Todos los ejemplos completados exitosamente")
        print("="*60 + "\n")

    except Exception as e:
        print(f"\n❌ Error: {e}")
        print("Verifica que tu API key sea válida y tengas conexión a internet")


if __name__ == "__main__":
    main()

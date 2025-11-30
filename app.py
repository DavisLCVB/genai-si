"""
Aplicación Web Interactiva de IA Generativa con Gemini
Desarrollada con Streamlit
"""

import os
import streamlit as st
import google.generativeai as genai
from dotenv import load_dotenv

# Configuración de la página
st.set_page_config(
    page_title="IA Generativa con Gemini",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Cargar variables de entorno
load_dotenv()

# Inicializar la API de Gemini
def init_gemini():
    """Inicializa y configura la API de Gemini"""
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        st.error("❌ No se encontró GEMINI_API_KEY en el archivo .env")
        st.info("Por favor, crea un archivo .env con tu API key: GEMINI_API_KEY=tu-api-key-aqui")
        st.info("Obtén tu API key gratuita en: https://makersuite.google.com/app/apikey")
        st.stop()
    genai.configure(api_key=api_key)

# Inicializar estado de sesión
if 'chat_history' not in st.session_state:
    st.session_state.chat_history = []
if 'chat' not in st.session_state:
    st.session_state.chat = None

# Función para generar texto simple
def generar_texto(prompt, temperature, max_tokens):
    """Genera texto basado en un prompt"""
    generation_config = genai.types.GenerationConfig(
        temperature=temperature,
        max_output_tokens=max_tokens,
    )
    model = genai.GenerativeModel(
        "gemini-2.5-flash",
        generation_config=generation_config
    )
    response = model.generate_content(prompt)
    return response.text

# Función para streaming
def generar_texto_streaming(prompt, temperature, max_tokens):
    """Genera texto con streaming"""
    generation_config = genai.types.GenerationConfig(
        temperature=temperature,
        max_output_tokens=max_tokens,
    )
    model = genai.GenerativeModel(
        "gemini-2.5-flash",
        generation_config=generation_config
    )
    response = model.generate_content(prompt, stream=True)
    return response

# Función para chat
def iniciar_chat():
    """Inicia una nueva sesión de chat"""
    model = genai.GenerativeModel("gemini-2.5-flash")
    st.session_state.chat = model.start_chat(history=[])
    st.session_state.chat_history = []

def enviar_mensaje_chat(mensaje):
    """Envía un mensaje al chat y obtiene respuesta"""
    if st.session_state.chat is None:
        iniciar_chat()

    response = st.session_state.chat.send_message(mensaje)
    return response.text

# Interfaz principal
def main():
    init_gemini()

    # Título principal
    st.title("🤖 IA Generativa con Gemini")
    st.markdown("### Explora las capacidades de IA generativa de forma interactiva")

    # Sidebar para configuración
    with st.sidebar:
        st.header("⚙️ Configuración")

        # Selector de modo
        modo = st.selectbox(
            "Modo de operación",
            [
                "💬 Chat Conversacional",
                "✨ Generación de Texto",
                "💻 Generación de Código",
                "📊 Análisis de Texto",
                "🎨 Texto Creativo",
            ]
        )

        st.divider()

        # Parámetros de generación
        st.subheader("Parámetros de Generación")

        temperature = st.slider(
            "Temperature (creatividad)",
            min_value=0.0,
            max_value=2.0,
            value=0.7,
            step=0.1,
            help="Mayor temperatura = más creatividad y variación"
        )

        max_tokens = st.slider(
            "Tokens máximos",
            min_value=256,
            max_value=8192,
            value=2048,
            step=256,
            help="Longitud máxima de la respuesta"
        )

        streaming = st.checkbox(
            "Activar Streaming",
            value=True,
            help="Ver la respuesta generándose en tiempo real"
        )

        st.divider()

        # Información del modelo
        st.subheader("ℹ️ Información")
        st.info("**Modelo:** gemini-2.5-flash\n\n**Ventajas:**\n- Respuestas rápidas\n- API gratuita\n- Multimodal")

    # Contenido principal según el modo
    if modo == "💬 Chat Conversacional":
        mostrar_chat()
    elif modo == "✨ Generación de Texto":
        mostrar_generacion_texto(temperature, max_tokens, streaming)
    elif modo == "💻 Generación de Código":
        mostrar_generacion_codigo(temperature, max_tokens, streaming)
    elif modo == "📊 Análisis de Texto":
        mostrar_analisis_texto(temperature, max_tokens)
    elif modo == "🎨 Texto Creativo":
        mostrar_texto_creativo(temperature, max_tokens, streaming)

def mostrar_chat():
    """Muestra la interfaz de chat conversacional"""
    st.header("💬 Chat Conversacional")
    st.markdown("Mantén una conversación natural con Gemini. El contexto se mantiene entre mensajes.")

    # Botón para reiniciar chat
    col1, col2 = st.columns([6, 1])
    with col2:
        if st.button("🔄 Nuevo Chat"):
            iniciar_chat()
            st.rerun()

    # Mostrar historial de chat
    for mensaje in st.session_state.chat_history:
        with st.chat_message(mensaje["role"]):
            st.markdown(mensaje["content"])

    # Input del usuario
    if prompt := st.chat_input("Escribe tu mensaje aquí..."):
        # Mostrar mensaje del usuario
        with st.chat_message("user"):
            st.markdown(prompt)
        st.session_state.chat_history.append({"role": "user", "content": prompt})

        # Obtener y mostrar respuesta
        with st.chat_message("assistant"):
            with st.spinner("Pensando..."):
                respuesta = enviar_mensaje_chat(prompt)
                st.markdown(respuesta)
        st.session_state.chat_history.append({"role": "assistant", "content": respuesta})

def mostrar_generacion_texto(temperature, max_tokens, streaming):
    """Muestra la interfaz de generación de texto"""
    st.header("✨ Generación de Texto")
    st.markdown("Genera texto sobre cualquier tema. Perfecto para artículos, resúmenes, explicaciones, etc.")

    # Ejemplos predefinidos
    ejemplos = {
        "Personalizado": "",
        "Explicación de Concepto": "Explica qué es la computación cuántica de manera simple",
        "Resumen": "Resume los principales beneficios de la inteligencia artificial en la medicina",
        "Historia": "Cuenta una breve historia sobre un robot que aprende a sentir emociones",
    }

    ejemplo_seleccionado = st.selectbox("Ejemplos rápidos:", list(ejemplos.keys()))

    prompt = st.text_area(
        "Tu prompt:",
        value=ejemplos[ejemplo_seleccionado],
        height=100,
        placeholder="Escribe aquí tu prompt..."
    )

    if st.button("🚀 Generar", type="primary"):
        if prompt:
            with st.spinner("Generando..."):
                if streaming:
                    st.markdown("**Respuesta:**")
                    response_placeholder = st.empty()
                    full_response = ""

                    for chunk in generar_texto_streaming(prompt, temperature, max_tokens):
                        full_response += chunk.text
                        response_placeholder.markdown(full_response + "▌")

                    response_placeholder.markdown(full_response)
                else:
                    respuesta = generar_texto(prompt, temperature, max_tokens)
                    st.markdown("**Respuesta:**")
                    st.markdown(respuesta)
        else:
            st.warning("Por favor, ingresa un prompt")

def mostrar_generacion_codigo(temperature, max_tokens, streaming):
    """Muestra la interfaz de generación de código"""
    st.header("💻 Generación de Código")
    st.markdown("Genera código en cualquier lenguaje de programación.")

    col1, col2 = st.columns([2, 1])

    with col2:
        lenguaje = st.selectbox(
            "Lenguaje:",
            ["Python", "JavaScript", "TypeScript", "Java", "C++", "Go", "Rust", "SQL"]
        )

    ejemplos = {
        "Personalizado": "",
        "Función Fibonacci": f"Escribe una función en {lenguaje} que calcule los números de Fibonacci hasta n términos",
        "API REST": f"Crea un endpoint básico de API REST en {lenguaje}",
        "Ordenamiento": f"Implementa el algoritmo de ordenamiento quicksort en {lenguaje}",
    }

    ejemplo_seleccionado = st.selectbox("Ejemplos rápidos:", list(ejemplos.keys()))

    prompt = st.text_area(
        "Descripción del código:",
        value=ejemplos[ejemplo_seleccionado],
        height=100,
        placeholder=f"Describe el código que necesitas en {lenguaje}..."
    )

    if st.button("🚀 Generar Código", type="primary"):
        if prompt:
            with st.spinner("Generando código..."):
                if streaming:
                    st.markdown("**Código Generado:**")
                    response_placeholder = st.empty()
                    full_response = ""

                    for chunk in generar_texto_streaming(prompt, temperature, max_tokens):
                        full_response += chunk.text
                        response_placeholder.markdown(full_response + "▌")

                    response_placeholder.markdown(full_response)
                else:
                    respuesta = generar_texto(prompt, temperature, max_tokens)
                    st.markdown("**Código Generado:**")
                    st.markdown(respuesta)
        else:
            st.warning("Por favor, describe el código que necesitas")

def mostrar_analisis_texto(temperature, max_tokens):
    """Muestra la interfaz de análisis de texto"""
    st.header("📊 Análisis de Texto")
    st.markdown("Analiza sentimiento, extrae información clave, clasifica texto y más.")

    tipo_analisis = st.selectbox(
        "Tipo de análisis:",
        [
            "Análisis de Sentimiento",
            "Extracción de Palabras Clave",
            "Resumen",
            "Clasificación de Categoría",
            "Detección de Intención"
        ]
    )

    texto = st.text_area(
        "Texto a analizar:",
        height=150,
        placeholder="Pega aquí el texto que quieres analizar..."
    )

    if st.button("🔍 Analizar", type="primary"):
        if texto:
            # Construir prompt según tipo de análisis
            prompts = {
                "Análisis de Sentimiento": f"Analiza el sentimiento del siguiente texto y clasifícalo como positivo, negativo o neutral. Explica por qué:\n\n{texto}",
                "Extracción de Palabras Clave": f"Extrae las palabras clave y conceptos principales del siguiente texto:\n\n{texto}",
                "Resumen": f"Resume el siguiente texto en 3-4 oraciones:\n\n{texto}",
                "Clasificación de Categoría": f"Clasifica el siguiente texto en una o más categorías relevantes:\n\n{texto}",
                "Detección de Intención": f"Identifica la intención principal del autor en el siguiente texto:\n\n{texto}"
            }

            prompt = prompts[tipo_analisis]

            with st.spinner("Analizando..."):
                respuesta = generar_texto(prompt, temperature, max_tokens)
                st.markdown("**Resultado del Análisis:**")
                st.info(respuesta)
        else:
            st.warning("Por favor, ingresa un texto para analizar")

def mostrar_texto_creativo(temperature, max_tokens, streaming):
    """Muestra la interfaz de generación de texto creativo"""
    st.header("🎨 Texto Creativo")
    st.markdown("Genera contenido creativo como poemas, historias, eslóganes y más.")

    tipo_creativo = st.selectbox(
        "Tipo de contenido:",
        ["Poema", "Historia Corta", "Eslogan", "Letra de Canción", "Diálogo"]
    )

    tema = st.text_input(
        "Tema o concepto:",
        placeholder="Ej: la inteligencia artificial, un viaje al espacio, amor..."
    )

    col1, col2 = st.columns(2)
    with col1:
        tono = st.selectbox("Tono:", ["Alegre", "Serio", "Humorístico", "Melancólico", "Inspirador"])
    with col2:
        longitud = st.selectbox("Longitud:", ["Corto", "Medio", "Largo"])

    if st.button("✨ Crear", type="primary"):
        if tema:
            # Construir prompt
            longitudes = {
                "Corto": "breve",
                "Medio": "de longitud media",
                "Largo": "extenso y detallado"
            }

            prompts = {
                "Poema": f"Escribe un poema {longitudes[longitud]} con tono {tono.lower()} sobre: {tema}",
                "Historia Corta": f"Escribe una historia {longitudes[longitud]} con tono {tono.lower()} sobre: {tema}",
                "Eslogan": f"Crea 5 eslóganes creativos con tono {tono.lower()} sobre: {tema}",
                "Letra de Canción": f"Escribe la letra de una canción {longitudes[longitud]} con tono {tono.lower()} sobre: {tema}",
                "Diálogo": f"Escribe un diálogo {longitudes[longitud]} con tono {tono.lower()} entre dos personajes hablando sobre: {tema}"
            }

            prompt = prompts[tipo_creativo]

            with st.spinner("Creando..."):
                if streaming:
                    st.markdown("**Creación:**")
                    response_placeholder = st.empty()
                    full_response = ""

                    for chunk in generar_texto_streaming(prompt, temperature, max_tokens):
                        full_response += chunk.text
                        response_placeholder.markdown(full_response + "▌")

                    response_placeholder.markdown(full_response)
                else:
                    respuesta = generar_texto(prompt, temperature, max_tokens)
                    st.markdown("**Creación:**")
                    st.markdown(respuesta)
        else:
            st.warning("Por favor, ingresa un tema")

if __name__ == "__main__":
    main()

"""
Aplicación Web Interactiva de IA Generativa
Soporta tanto Gemini API como Modelos Locales
Desarrollada con Streamlit
"""

import os
import streamlit as st
from dotenv import load_dotenv

# Cargar variables de entorno
load_dotenv()

# Configuración de la página
st.set_page_config(
    page_title="IA Generativa - Gemini & Modelos Locales",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Inicializar estado de sesión
if 'chat_history' not in st.session_state:
    st.session_state.chat_history = []
if 'backend' not in st.session_state:
    st.session_state.backend = "Gemini API"
if 'local_model' not in st.session_state:
    st.session_state.local_model = None
if 'local_tokenizer' not in st.session_state:
    st.session_state.local_tokenizer = None

# ============================================================================
# BACKEND: GEMINI API
# ============================================================================

def init_gemini():
    """Inicializa y configura la API de Gemini"""
    try:
        import google.generativeai as genai
        api_key = os.getenv("GEMINI_API_KEY")
        if not api_key:
            st.error("❌ No se encontró GEMINI_API_KEY en el archivo .env")
            st.info("Crea un archivo .env con: GEMINI_API_KEY=tu-api-key-aqui")
            st.info("O cambia a 'Modelo Local' en el selector de arriba")
            return False
        genai.configure(api_key=api_key)
        return True
    except ImportError:
        st.error("❌ google-generativeai no está instalado")
        st.info("Instala con: pip install google-generativeai")
        return False


def generar_texto_gemini(prompt, temperature, max_tokens):
    """Genera texto usando Gemini API"""
    import google.generativeai as genai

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


def generar_texto_streaming_gemini(prompt, temperature, max_tokens):
    """Genera texto con streaming usando Gemini"""
    import google.generativeai as genai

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


# ============================================================================
# BACKEND: MODELO LOCAL
# ============================================================================

def init_local_model(model_name="distilgpt2"):
    """Inicializa un modelo local de Hugging Face"""
    try:
        from transformers import AutoTokenizer, AutoModelForCausalLM
        import torch

        if (st.session_state.local_model is not None and
            st.session_state.local_tokenizer is not None):
            return True

        with st.spinner(f"Cargando modelo local: {model_name}..."):
            tokenizer = AutoTokenizer.from_pretrained(model_name)
            model = AutoModelForCausalLM.from_pretrained(model_name)

            device = "cuda" if torch.cuda.is_available() else "cpu"
            model = model.to(device)

            st.session_state.local_model = model
            st.session_state.local_tokenizer = tokenizer
            st.session_state.local_device = device

        return True
    except ImportError:
        st.error("❌ transformers o torch no están instalados")
        st.info("Instala con: pip install transformers torch")
        return False
    except Exception as e:
        st.error(f"❌ Error al cargar modelo: {e}")
        return False


def generar_texto_local(prompt, temperature, max_tokens):
    """Genera texto usando modelo local"""
    import torch

    tokenizer = st.session_state.local_tokenizer
    model = st.session_state.local_model
    device = st.session_state.local_device

    inputs = tokenizer(prompt, return_tensors="pt").to(device)

    with torch.no_grad():
        outputs = model.generate(
            inputs.input_ids,
            max_length=min(max_tokens, 512),  # Limitar para modelos pequeños
            temperature=max(temperature, 0.1),  # Evitar temperatura 0
            do_sample=True,
            top_p=0.9,
            top_k=50,
            pad_token_id=tokenizer.eos_token_id
        )

    texto_generado = tokenizer.decode(outputs[0], skip_special_tokens=True)
    return texto_generado


# ============================================================================
# INTERFAZ UNIFICADA
# ============================================================================

def generar_texto(prompt, temperature, max_tokens):
    """Genera texto usando el backend seleccionado"""
    backend = st.session_state.backend

    if backend == "Gemini API":
        return generar_texto_gemini(prompt, temperature, max_tokens)
    else:  # Modelo Local
        return generar_texto_local(prompt, temperature, max_tokens)


def generar_texto_streaming(prompt, temperature, max_tokens):
    """Genera texto con streaming (solo Gemini)"""
    if st.session_state.backend == "Gemini API":
        return generar_texto_streaming_gemini(prompt, temperature, max_tokens)
    else:
        # Los modelos locales no tienen streaming nativo en esta implementación
        return None


# ============================================================================
# INTERFAZ PRINCIPAL
# ============================================================================

def main():
    # Título principal
    st.title("🤖 IA Generativa - Gemini & Modelos Locales")
    st.markdown("### Explora IA generativa con API o modelos locales")

    # Sidebar para configuración
    with st.sidebar:
        st.header("⚙️ Configuración")

        # Selector de backend
        backend_anterior = st.session_state.backend
        backend = st.selectbox(
            "Backend de IA",
            ["Gemini API", "Modelo Local"],
            help="Gemini API: Requiere API key, mejor calidad\nModelo Local: Sin API key, privado, offline"
        )
        st.session_state.backend = backend

        # Inicializar backend seleccionado
        backend_ok = False
        if backend == "Gemini API":
            backend_ok = init_gemini()
        else:
            # Selector de modelo local
            modelo_local = st.selectbox(
                "Modelo Local",
                ["distilgpt2", "gpt2", "gpt2-medium"],
                help="distilgpt2: Más rápido\ngpt2: Mejor calidad\ngpt2-medium: Alta calidad (requiere más RAM)"
            )

            # Cargar modelo si cambió
            if (backend != backend_anterior or
                st.session_state.local_model is None):
                backend_ok = init_local_model(modelo_local)
            else:
                backend_ok = True

        if not backend_ok:
            st.stop()

        # Mostrar estado del backend
        if backend == "Gemini API":
            st.success("✅ Gemini API conectado")
        else:
            device = st.session_state.get('local_device', 'cpu')
            st.success(f"✅ Modelo local cargado ({device.upper()})")
            if device == "cpu":
                st.warning("⚠️ Usando CPU - puede ser lento")

        st.divider()

        # Selector de modo
        modo = st.selectbox(
            "Modo de operación",
            [
                "✨ Generación de Texto",
                "💻 Generación de Código",
                "📊 Análisis de Texto",
                "🎨 Texto Creativo",
            ]
        )

        st.divider()

        # Parámetros de generación
        st.subheader("Parámetros")

        temperature = st.slider(
            "Temperature",
            min_value=0.1,
            max_value=2.0,
            value=0.7,
            step=0.1,
            help="Mayor = más creatividad"
        )

        if backend == "Gemini API":
            max_tokens = st.slider(
                "Tokens máximos",
                min_value=256,
                max_value=8192,
                value=2048,
                step=256
            )

            streaming = st.checkbox(
                "Streaming",
                value=True,
                help="Ver respuesta en tiempo real"
            )
        else:
            max_tokens = st.slider(
                "Tokens máximos",
                min_value=50,
                max_value=512,
                value=150,
                step=50,
                help="Modelos locales pequeños funcionan mejor con menos tokens"
            )
            streaming = False
            st.info("ℹ️ Streaming no disponible con modelos locales")

        st.divider()

        # Información
        st.subheader("ℹ️ Información")
        if backend == "Gemini API":
            st.info("**Gemini API**\n\n✅ Alta calidad\n✅ Multimodal\n✅ Español nativo\n❌ Requiere internet")
        else:
            st.info("**Modelo Local**\n\n✅ Privado\n✅ Offline\n✅ Gratis\n❌ Inglés principalmente\n❌ Calidad limitada")

    # Contenido principal según el modo
    if modo == "✨ Generación de Texto":
        mostrar_generacion_texto(temperature, max_tokens, streaming)
    elif modo == "💻 Generación de Código":
        mostrar_generacion_codigo(temperature, max_tokens, streaming)
    elif modo == "📊 Análisis de Texto":
        mostrar_analisis_texto(temperature, max_tokens)
    elif modo == "🎨 Texto Creativo":
        mostrar_texto_creativo(temperature, max_tokens, streaming)


# ============================================================================
# MODOS DE OPERACIÓN
# ============================================================================

def mostrar_generacion_texto(temperature, max_tokens, streaming):
    """Interfaz de generación de texto"""
    st.header("✨ Generación de Texto")

    if st.session_state.backend == "Modelo Local":
        st.warning("⚠️ Los modelos locales pequeños funcionan mejor con inglés")

    ejemplos = {
        "Personalizado": "",
        "Explicación (EN)": "Explain what is quantum computing in simple terms",
        "Historia (EN)": "Write a short story about a robot learning emotions",
        "Resumen (EN)": "Summarize the main benefits of artificial intelligence",
    }

    ejemplo = st.selectbox("Ejemplos:", list(ejemplos.keys()))
    prompt = st.text_area("Prompt:", value=ejemplos[ejemplo], height=100)

    if st.button("🚀 Generar", type="primary"):
        if prompt:
            with st.spinner("Generando..."):
                if streaming and st.session_state.backend == "Gemini API":
                    st.markdown("**Respuesta:**")
                    placeholder = st.empty()
                    full_response = ""

                    for chunk in generar_texto_streaming(prompt, temperature, max_tokens):
                        full_response += chunk.text
                        placeholder.markdown(full_response + "▌")

                    placeholder.markdown(full_response)
                else:
                    respuesta = generar_texto(prompt, temperature, max_tokens)
                    st.markdown("**Respuesta:**")
                    st.markdown(respuesta)
        else:
            st.warning("Ingresa un prompt")


def mostrar_generacion_codigo(temperature, max_tokens, streaming):
    """Interfaz de generación de código"""
    st.header("💻 Generación de Código")

    lenguaje = st.selectbox("Lenguaje:", ["Python", "JavaScript", "Java", "C++"])

    ejemplos = {
        "Personalizado": "",
        "Fibonacci": f"Write a {lenguaje} function to calculate fibonacci numbers",
        "Sort": f"Implement quicksort algorithm in {lenguaje}",
        "Hello World": f"Write a hello world program in {lenguaje}",
    }

    ejemplo = st.selectbox("Ejemplos:", list(ejemplos.keys()))
    prompt = st.text_area("Descripción:", value=ejemplos[ejemplo], height=100)

    if st.button("🚀 Generar", type="primary"):
        if prompt:
            with st.spinner("Generando..."):
                respuesta = generar_texto(prompt, temperature, max_tokens)
                st.markdown("**Código:**")
                st.markdown(respuesta)
        else:
            st.warning("Describe el código")


def mostrar_analisis_texto(temperature, max_tokens):
    """Interfaz de análisis de texto"""
    st.header("📊 Análisis de Texto")

    tipo = st.selectbox("Tipo:", ["Sentiment Analysis", "Summarize", "Keywords"])
    texto = st.text_area("Texto:", height=150, placeholder="Enter text to analyze...")

    if st.button("🔍 Analizar", type="primary"):
        if texto:
            prompts = {
                "Sentiment Analysis": f"Analyze sentiment (positive/negative/neutral): {texto}",
                "Summarize": f"Summarize in 2-3 sentences: {texto}",
                "Keywords": f"Extract main keywords from: {texto}"
            }

            with st.spinner("Analizando..."):
                respuesta = generar_texto(prompts[tipo], temperature, max_tokens)
                st.markdown("**Resultado:**")
                st.info(respuesta)
        else:
            st.warning("Ingresa texto")


def mostrar_texto_creativo(temperature, max_tokens, streaming):
    """Interfaz de texto creativo"""
    st.header("🎨 Texto Creativo")

    tipo = st.selectbox("Tipo:", ["Poem", "Short Story", "Slogan"])
    tema = st.text_input("Tema:", placeholder="e.g., artificial intelligence, space...")

    if st.button("✨ Crear", type="primary"):
        if tema:
            prompts = {
                "Poem": f"Write a short poem about: {tema}",
                "Short Story": f"Write a brief story about: {tema}",
                "Slogan": f"Create 3 creative slogans about: {tema}"
            }

            with st.spinner("Creando..."):
                respuesta = generar_texto(prompts[tipo], temperature, max_tokens)
                st.markdown("**Creación:**")
                st.markdown(respuesta)
        else:
            st.warning("Ingresa un tema")


if __name__ == "__main__":
    main()

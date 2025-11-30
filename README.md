# Ejemplo de IA Generativa con Gemini y Modelos Locales

Este proyecto demuestra diferentes casos de uso de IA generativa utilizando tanto la API de Gemini de Google como modelos locales que se ejecutan en tu computadora.

## Características

### 🌐 Aplicación Web Interactiva

La aplicación web incluye 5 modos interactivos:

1. **💬 Chat Conversacional**: Mantén conversaciones naturales con contexto persistente
2. **✨ Generación de Texto**: Crea explicaciones, resúmenes, historias y más
3. **💻 Generación de Código**: Genera código en Python, JavaScript, Java, C++, Go, Rust, SQL y más
4. **📊 Análisis de Texto**: Análisis de sentimiento, extracción de palabras clave, resúmenes, clasificación
5. **🎨 Texto Creativo**: Genera poemas, historias, eslóganes, letras de canciones y diálogos

### 🖥️ Script de Línea de Comandos

El script CLI incluye 7 ejemplos:

1. **Generación de Texto Creativo**: Creación de contenido original
2. **Conversación con Contexto**: Diálogos multi-turno
3. **Generación de Código**: Creación automática de funciones
4. **Análisis de Texto**: Análisis de sentimiento
5. **Streaming de Respuestas**: Respuestas en tiempo real
6. **Contenido Multimodal**: Capacidades multimodales
7. **Control de Parámetros**: Ajuste de temperatura y otros parámetros

## Requisitos Previos

- Python 3.13 o superior
- **Para Gemini API**: Una API key gratuita de [makersuite.google.com](https://makersuite.google.com/app/apikey)
- **Para Modelos Locales**: Al menos 4GB de RAM (8GB+ recomendado para modelos grandes)

## Instalación

### Opción A: Solo Gemini API (Recomendado para empezar)

1. Clona o descarga este repositorio

2. Instala las dependencias:

   ```bash
   # Usando uv (recomendado)
   uv sync

   # O usando pip
   pip install -e .
   ```

3. Configura tu API key:

   ```bash
   cp .env.example .env
   # Edita .env y añade: GEMINI_API_KEY=tu-api-key-aqui
   ```

### Opción B: Con Soporte para Modelos Locales

1. Instala las dependencias adicionales:

   ```bash
   # Usando uv
   uv sync --extra local

   # O usando pip
   pip install -e ".[local]"
   ```

   Esto instalará:
   - `transformers`: Biblioteca de Hugging Face para modelos
   - `torch`: PyTorch para ejecución de modelos
   - `accelerate`: Optimización de carga de modelos

2. La primera vez que ejecutes un modelo local, se descargará automáticamente:
   - `distilgpt2`: ~82MB (rápido, ideal para pruebas)
   - `gpt2`: ~548MB (mejor calidad)
   - `gpt2-medium`: ~1.5GB (alta calidad)

## Uso

### Opción 1: Aplicación Web con Gemini API

```bash
streamlit run app.py
```

Características:
- Chat conversacional con contexto
- Generación de texto y código
- Análisis de texto en español
- Streaming en tiempo real

### Opción 2: Aplicación Web con Modelos Locales (Gemini + Local)

```bash
streamlit run app_local.py
```

Características adicionales:
- **Selector de Backend**: Cambia entre Gemini API y modelos locales
- **Sin API Key**: Usa modelos locales completamente gratis
- **Privacidad**: Los datos no salen de tu computadora
- **Offline**: Funciona sin conexión (después de descargar modelos)
- **Selector de Modelo**: Elige entre distilgpt2, gpt2, gpt2-medium

### Opción 3: Scripts CLI

```bash
# Gemini API - Todos los ejemplos
python main.py

# Modelos Locales - Ejemplos básicos
python local_model.py
```

## Ejemplos Individuales

Cada función de ejemplo puede ser ejecutada independientemente. Aquí hay un ejemplo de cómo usar la API de Gemini:

### Ejemplo básico:

```python
import google.generativeai as genai
import os

genai.configure(api_key=os.getenv("GEMINI_API_KEY"))
model = genai.GenerativeModel("gemini-1.5-flash")

response = model.generate_content("Hola, ¿cómo estás?")
print(response.text)
```

### Ejemplo de conversación con contexto:

```python
# Iniciar un chat
chat = model.start_chat(history=[])

# Enviar mensajes
response1 = chat.send_message("¿Cuál es la capital de Francia?")
print(response1.text)

response2 = chat.send_message("¿Qué monumentos hay allí?")
print(response2.text)
```

### Ejemplo de streaming:

```python
response = model.generate_content("Explica la IA", stream=True)
for chunk in response:
    print(chunk.text, end="", flush=True)
```

### Ejemplo con parámetros personalizados:

```python
generation_config = genai.types.GenerationConfig(
    temperature=0.9,  # Mayor creatividad
    top_p=1,
    max_output_tokens=2048,
)

model = genai.GenerativeModel(
    "gemini-1.5-flash",
    generation_config=generation_config
)

response = model.generate_content("Inventa un nombre para mi startup")
print(response.text)
```

## Estructura del Proyecto

```
genai-example/
├── app.py               # App web Streamlit (solo Gemini)
├── app_local.py         # App web Streamlit (Gemini + Modelos Locales)
├── main.py              # Script CLI con Gemini API
├── local_model.py       # Script CLI con modelos locales
├── pyproject.toml       # Configuración y dependencias
├── .env.example         # Plantilla para API key
├── .streamlit/          # Configuración de Streamlit
│   └── config.toml      # Tema personalizado
└── README.md            # Este archivo
```

## Comparación: Gemini API vs Modelos Locales

| Característica | Gemini API | Modelos Locales |
|----------------|------------|-----------------|
| **Costo** | Gratis (con límites) | Gratis (sin límites) |
| **Calidad** | ⭐⭐⭐⭐⭐ Excelente | ⭐⭐⭐ Buena (depende del modelo) |
| **Velocidad** | ⚡⚡⚡⚡⚡ Muy rápida | ⚡⚡⚡ Media (CPU) / ⚡⚡⚡⚡ Rápida (GPU) |
| **Idiomas** | Español nativo | Principalmente inglés |
| **Internet** | ✅ Requerido | ❌ Offline (tras descarga) |
| **Privacidad** | Datos enviados a Google | Datos locales |
| **Configuración** | Solo API key | Descarga de modelos |
| **Tamaño** | N/A | 82MB - 3GB (según modelo) |
| **Uso Recomendado** | Producción, calidad | Desarrollo, privacidad, experimentación |

## Casos de Uso de IA Generativa

La IA generativa tiene múltiples aplicaciones:

- **Asistentes virtuales**: Chatbots y agentes conversacionales
- **Generación de contenido**: Artículos, resúmenes, traducciones
- **Programación**: Generación y revisión de código
- **Análisis**: Procesamiento y clasificación de texto
- **Educación**: Tutoriales personalizados y explicaciones
- **Multimodal**: Análisis de imágenes, audio y texto combinados

## Ventajas de Gemini

- **API Gratuita**: Nivel gratuito generoso para desarrollo y experimentación
- **Modelos Rápidos**: Gemini 1.5 Flash ofrece respuestas de baja latencia
- **Multimodal Nativo**: Soporta texto, imágenes, audio y video
- **Contexto Extenso**: Ventanas de contexto muy grandes (hasta 1M tokens en algunos modelos)
- **Fácil de Usar**: API simple e intuitiva

## Modelos Disponibles

### Modelos Gemini (API)

- **gemini-2.5-flash**: Último modelo, rápido y eficiente
- **gemini-1.5-pro**: Mayor capacidad y razonamiento avanzado
- **gemini-pro-vision**: Especializado en tareas multimodales

### Modelos Locales (Hugging Face)

| Modelo | Tamaño | Velocidad | Calidad | Uso Recomendado |
|--------|--------|-----------|---------|-----------------|
| **distilgpt2** | ~82MB | ⚡⚡⚡⚡⚡ | ⭐⭐⭐ | Pruebas rápidas, desarrollo |
| **gpt2** | ~548MB | ⚡⚡⚡⚡ | ⭐⭐⭐⭐ | Uso general, demos |
| **gpt2-medium** | ~1.5GB | ⚡⚡⚡ | ⭐⭐⭐⭐⭐ | Alta calidad (requiere más RAM) |
| **facebook/opt-350m** | ~350MB | ⚡⚡⚡⚡ | ⭐⭐⭐⭐ | Alternativa a GPT-2 |

**Para español**, considera:
- `DeepESP/gpt2-spanish` - Entrenado específicamente en español
- `PlanTL-GOB-ES/gpt2-base-bne` - Modelo gubernamental español

## Recursos Adicionales

- [Documentación de Gemini](https://ai.google.dev/docs)
- [Guía de API de Gemini](https://ai.google.dev/tutorials/python_quickstart)
- [Mejores Prácticas de Prompting](https://ai.google.dev/docs/prompt_best_practices)
- [Google AI Studio](https://makersuite.google.com/) - Interfaz web para experimentar
- [Límites y Cuotas](https://ai.google.dev/pricing) - Información sobre el nivel gratuito

## Licencia

Este proyecto es de código abierto y está disponible para uso educativo y de demostración.

## FAQ - Modelos Locales

### ¿Por qué usar modelos locales?

- **Privacidad**: Tus datos nunca salen de tu computadora
- **Sin costos**: No hay límites de API ni cargos
- **Offline**: Funciona sin conexión a internet
- **Experimentación**: Perfecto para aprender y desarrollar
- **Control total**: Puedes ajustar y personalizar los modelos

### ¿Qué limitaciones tienen?

- **Idioma**: Funcionan mejor en inglés (salvo modelos específicos de español)
- **Calidad**: Inferior a modelos grandes como Gemini o GPT-4
- **Velocidad**: Más lentos en CPU (rápidos con GPU)
- **Memoria**: Requieren RAM (mínimo 4GB, recomendado 8GB+)

### ¿Necesito GPU?

No es obligatorio, pero recomendado:
- **Con CPU**: Funciona pero más lento (5-30 segundos por respuesta)
- **Con GPU**: Mucho más rápido (1-3 segundos por respuesta)

### ¿Qué modelo local debo elegir?

- **Para empezar**: `distilgpt2` (rápido, pequeño)
- **Para calidad**: `gpt2` o `gpt2-medium`
- **Para español**: `DeepESP/gpt2-spanish`
- **Para producción local**: Considera usar Ollama con Llama 3 o Mistral

### ¿Puedo usar otros modelos de Hugging Face?

Sí, puedes modificar `local_model.py` o `app_local.py` para usar cualquier modelo de Hugging Face compatible con `AutoModelForCausalLM`.

## Notas de Seguridad

- Nunca subas tu archivo `.env` con tu API key al repositorio
- La API key se mantiene en `.env` que está incluido en `.gitignore`
- Usa `.env.example` como plantilla para otros usuarios
- Los modelos locales mantienen tus datos privados en tu computadora

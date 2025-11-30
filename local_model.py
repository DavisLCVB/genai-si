"""
Ejemplo de IA Generativa usando Modelos Locales
Este script usa modelos de Hugging Face que se ejecutan localmente.
"""

import os
from transformers import pipeline, AutoTokenizer, AutoModelForCausalLM
import torch


def verificar_gpu():
    """Verifica si hay GPU disponible"""
    if torch.cuda.is_available():
        print(f"✅ GPU disponible: {torch.cuda.get_device_name(0)}")
        return "cuda"
    else:
        print("ℹ️  Usando CPU (más lento pero funcional)")
        return "cpu"


def cargar_modelo(modelo_nombre="distilgpt2"):
    """
    Carga un modelo local de Hugging Face

    Modelos recomendados (de menor a mayor tamaño):
    - distilgpt2: ~82MB, muy rápido, inglés principalmente
    - gpt2: ~548MB, mejor calidad, inglés
    - gpt2-medium: ~1.5GB, mejor calidad
    - gpt2-large: ~3GB, alta calidad
    """
    print(f"\n📦 Cargando modelo: {modelo_nombre}")
    print("(La primera vez descargará el modelo, puede tardar unos minutos)")

    device = verificar_gpu()

    try:
        tokenizer = AutoTokenizer.from_pretrained(modelo_nombre)
        model = AutoModelForCausalLM.from_pretrained(modelo_nombre)

        # Mover modelo a GPU si está disponible
        model = model.to(device)

        print(f"✅ Modelo cargado exitosamente en {device.upper()}")
        return tokenizer, model, device
    except Exception as e:
        print(f"❌ Error al cargar modelo: {e}")
        return None, None, None


def generar_texto(prompt, tokenizer, model, device, max_length=200, temperature=0.7):
    """Genera texto usando el modelo local"""
    # Tokenizar el prompt
    inputs = tokenizer(prompt, return_tensors="pt").to(device)

    # Generar texto
    with torch.no_grad():
        outputs = model.generate(
            inputs.input_ids,
            max_length=max_length,
            temperature=temperature,
            do_sample=True,
            top_p=0.9,
            top_k=50,
            pad_token_id=tokenizer.eos_token_id
        )

    # Decodificar y retornar
    texto_generado = tokenizer.decode(outputs[0], skip_special_tokens=True)
    return texto_generado


def ejemplo_generacion_simple():
    """Ejemplo 1: Generación de texto simple"""
    print("\n" + "="*60)
    print("EJEMPLO 1: Generación de Texto Simple")
    print("="*60)

    tokenizer, model, device = cargar_modelo("distilgpt2")
    if model is None:
        return

    prompt = "Artificial intelligence is"
    print(f"\nPrompt: {prompt}")

    respuesta = generar_texto(prompt, tokenizer, model, device, max_length=100)
    print(f"\nRespuesta:\n{respuesta}")


def ejemplo_generacion_codigo():
    """Ejemplo 2: Generación de código simple"""
    print("\n" + "="*60)
    print("EJEMPLO 2: Generación de Código")
    print("="*60)

    tokenizer, model, device = cargar_modelo("distilgpt2")
    if model is None:
        return

    prompt = "def fibonacci(n):\n    # Calculate fibonacci numbers\n    "
    print(f"\nPrompt:\n{prompt}")

    respuesta = generar_texto(prompt, tokenizer, model, device, max_length=150, temperature=0.5)
    print(f"\nCódigo generado:\n{respuesta}")


def ejemplo_pipeline():
    """Ejemplo 3: Uso del pipeline de Hugging Face (más fácil)"""
    print("\n" + "="*60)
    print("EJEMPLO 3: Usando Pipeline (Método Simplificado)")
    print("="*60)

    device = 0 if torch.cuda.is_available() else -1

    print("\n📦 Cargando pipeline de generación de texto...")
    generator = pipeline(
        "text-generation",
        model="distilgpt2",
        device=device
    )

    prompts = [
        "The future of technology is",
        "Once upon a time",
        "def hello_world():",
    ]

    for prompt in prompts:
        print(f"\n📝 Prompt: {prompt}")
        resultado = generator(
            prompt,
            max_length=80,
            num_return_sequences=1,
            temperature=0.7
        )
        print(f"Respuesta: {resultado[0]['generated_text']}")


def ejemplo_conversacion_simple():
    """Ejemplo 4: Simulación de conversación (limitada)"""
    print("\n" + "="*60)
    print("EJEMPLO 4: Conversación Simple")
    print("="*60)
    print("Nota: Los modelos GPT pequeños tienen capacidades limitadas de conversación")

    tokenizer, model, device = cargar_modelo("gpt2")
    if model is None:
        return

    # Simular un contexto de conversación
    contexto = "Human: What is AI?\nAssistant: AI stands for Artificial Intelligence. It is"

    print(f"\nContexto:\n{contexto}")

    respuesta = generar_texto(contexto, tokenizer, model, device, max_length=150)
    print(f"\nRespuesta completa:\n{respuesta}")


def ejemplo_diferentes_temperaturas():
    """Ejemplo 5: Efecto de la temperatura en la generación"""
    print("\n" + "="*60)
    print("EJEMPLO 5: Efecto de la Temperatura")
    print("="*60)

    tokenizer, model, device = cargar_modelo("distilgpt2")
    if model is None:
        return

    prompt = "The most important thing about machine learning is"
    temperatures = [0.3, 0.7, 1.2]

    for temp in temperatures:
        print(f"\n🌡️  Temperature: {temp}")
        print(f"Prompt: {prompt}")
        respuesta = generar_texto(prompt, tokenizer, model, device, max_length=80, temperature=temp)
        print(f"Respuesta: {respuesta}")


def mostrar_info_modelos():
    """Muestra información sobre modelos disponibles"""
    print("\n" + "="*60)
    print("MODELOS LOCALES DISPONIBLES")
    print("="*60)

    modelos = {
        "distilgpt2": {
            "tamaño": "~82MB",
            "velocidad": "Muy rápido",
            "calidad": "Básica",
            "idioma": "Inglés",
            "recomendado": "Pruebas y desarrollo"
        },
        "gpt2": {
            "tamaño": "~548MB",
            "velocidad": "Rápido",
            "calidad": "Buena",
            "idioma": "Inglés",
            "recomendado": "Uso general"
        },
        "gpt2-medium": {
            "tamaño": "~1.5GB",
            "velocidad": "Medio",
            "calidad": "Muy buena",
            "idioma": "Inglés",
            "recomendado": "Calidad moderada"
        },
        "facebook/opt-350m": {
            "tamaño": "~350MB",
            "velocidad": "Rápido",
            "calidad": "Buena",
            "idioma": "Principalmente inglés",
            "recomendado": "Alternativa a GPT-2"
        }
    }

    print("\n📚 Modelos recomendados para uso local:\n")
    for nombre, info in modelos.items():
        print(f"🔹 {nombre}")
        print(f"   Tamaño: {info['tamaño']}")
        print(f"   Velocidad: {info['velocidad']}")
        print(f"   Calidad: {info['calidad']}")
        print(f"   Idioma: {info['idioma']}")
        print(f"   Recomendado para: {info['recomendado']}\n")

    print("💡 Nota: Para español, considera usar modelos específicos como:")
    print("   - DeepESP/gpt2-spanish")
    print("   - PlanTL-GOB-ES/gpt2-base-bne")


def main():
    """Función principal que ejecuta todos los ejemplos"""
    print("\n🤖 EJEMPLOS DE IA GENERATIVA CON MODELOS LOCALES")
    print("=" * 60)

    print("\n⚠️  IMPORTANTE:")
    print("- Los modelos locales pequeños tienen capacidades limitadas")
    print("- Funcionan mejor con inglés")
    print("- No requieren API key ni conexión a internet (después de descargar)")
    print("- Ideal para desarrollo, pruebas y privacidad")

    mostrar_info_modelos()

    try:
        # Ejecutar ejemplos
        ejemplo_generacion_simple()
        ejemplo_pipeline()
        ejemplo_generacion_codigo()
        ejemplo_diferentes_temperaturas()
        # ejemplo_conversacion_simple()  # Descomenta si quieres probar con gpt2

        print("\n" + "="*60)
        print("✅ Ejemplos completados exitosamente")
        print("="*60)

        print("\n💡 Consejos:")
        print("- Para mejor calidad, usa 'gpt2' o 'gpt2-medium'")
        print("- Para español, instala modelos específicos de español")
        print("- Para producción, considera usar Ollama con Llama 3 o Mistral")

    except Exception as e:
        print(f"\n❌ Error: {e}")
        print("Verifica que tengas instalado transformers y torch")


if __name__ == "__main__":
    main()

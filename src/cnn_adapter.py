"""
Conector para la Red Neuronal Convolucional (CNN) de radiografías de tórax.

El modelo actual se detecta en `models/modelscnn_pneumonia.keras`. También admite otros
archivos compatibles guardados en `models/` con estos nombres:
- `models/modelscnn_pneumonia.keras` (modelo actual)
- `models/cnn_pneumonia.keras` o `models/cnn_pneumonia.h5` (TensorFlow / Keras)
- `models/cnn_pneumonia.pt` o `models/cnn_pneumonia.pth` (PyTorch)

Si no existe un modelo compatible, el adaptador usa el modo de simulación para probar la fusión
multimodal (CNN + Random Forest + NLP).
"""

from __future__ import annotations

import hashlib
import importlib
import importlib.util
import io
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

BASE_DIR = Path(__file__).resolve().parent.parent
MODELS_DIR = BASE_DIR / "models"

KERAS_CANDIDATES = [
    MODELS_DIR / "modelscnn_pneumonia.keras",
    MODELS_DIR / "cnn_pneumonia.keras",
    MODELS_DIR / "cnn_pneumonia.h5",
]
PYTORCH_CANDIDATES = [MODELS_DIR / "cnn_pneumonia.pt", MODELS_DIR / "cnn_pneumonia.pth"]


@lru_cache(maxsize=1)
def _tensorflow_runtime_error() -> str | None:
    try:
        importlib.import_module("tensorflow")
    except (ImportError, OSError, RuntimeError) as exc:
        return (
            f"TensorFlow no pudo cargar una DLL nativa ({exc}). Comprueba que "
            "Microsoft Visual C++ Redistributable 2015–2022 (x64) esté instalado "
            "y actualizado. Si ya lo está, reinicia Windows; si el error persiste, "
            "revisa la compatibilidad e instalación de TensorFlow."
            if "dll" in str(exc).lower()
            else f"TensorFlow no pudo iniciar ({type(exc).__name__}: {exc})."
        )
    return None


def detect_cnn_backend() -> dict[str, Any]:
    """Detecta automáticamente si existe un modelo CNN entrenado en `models/`."""
    for path in KERAS_CANDIDATES:
        if path.exists():
            runtime_error = _tensorflow_runtime_error()
            return {
                "available": runtime_error is None,
                "backend": "keras",
                "dependency": "tensorflow",
                "path": path,
                "runtime_error": runtime_error,
            }
    for path in PYTORCH_CANDIDATES:
        if path.exists():
            runtime_available = importlib.util.find_spec("torch") is not None
            return {
                "available": runtime_available,
                "backend": "pytorch",
                "dependency": "torch",
                "path": path,
                "runtime_error": None,
            }
    return {"available": False, "backend": "demo", "dependency": None, "path": None, "runtime_error": None}


def _preprocess_image_array(image_bytes: bytes, target_size: tuple[int, int] = (224, 224)) -> np.ndarray:
    img = Image.open(io.BytesIO(image_bytes)).convert("RGB").resize(target_size)
    arr = np.asarray(img, dtype=np.float32) / 255.0
    return arr


@lru_cache(maxsize=1)
def _load_keras_model(model_path: str) -> Any:
    import tensorflow as tf

    return tf.keras.models.load_model(model_path, compile=False)


def _demo_estimate_from_image(image_bytes: bytes) -> float:
    """
    Genera una estimación determinística de demostración cuando aún no está conectado
    el archivo de pesos de la CNN. Claramente etiquetada como modo demo.
    """
    digest = hashlib.sha256(image_bytes).digest()
    val = int.from_bytes(digest[:2], "big") / 65535.0
    # Mapea a un rango demostrativo realista [0.22, 0.91]
    return round(0.22 + val * 0.69, 4)


def predict_cnn(
    image_source: bytes | str | Path | None = None,
    manual_cnn_prob: float | None = None,
) -> dict[str, Any]:
    """
    Obtiene la probabilidad de neumonía a partir de la radiografía de tórax.

    Parámetros:
    - image_source: bytes o ruta de imagen (JPG/PNG).
    - manual_cnn_prob: permite ingresar manualmente la probabilidad que arrojó la CNN
      de Sebastián en Colab mientras se integra el archivo de pesos.
    """
    # 1. Si el usuario ingresó manualmente la salida real de la CNN de Sebastián
    if manual_cnn_prob is not None:
        prob = round(float(np.clip(manual_cnn_prob, 0.0, 1.0)), 4)
        return {
            "prob_cnn": prob,
            "prediccion_cnn": "Sospecha de neumonía (CNN)" if prob >= 0.50 else "Sin sospecha de neumonía (CNN)",
            "modo": "CNN_INGRESO_MANUAL_COLAB",
            "detalle": "Probabilidad ingresada desde el modelo CNN externo (ej. Colab de Sebastián).",
        }

    if image_source is None:
        return {
            "prob_cnn": None,
            "prediccion_cnn": "Sin radiografía analizada",
            "modo": "SIN_IMAGEN",
            "detalle": "No se adjuntó radiografía de tórax.",
        }

    if isinstance(image_source, (str, Path)):
        path_obj = Path(image_source)
        if not path_obj.exists():
            return {
                "prob_cnn": None,
                "prediccion_cnn": "Archivo de imagen no disponible",
                "modo": "ERROR_ARCHIVO",
                "detalle": f"No se encontró el archivo {path_obj.name}.",
            }
        image_bytes = path_obj.read_bytes()
    else:
        image_bytes = image_source

    backend_info = detect_cnn_backend()

    # 2. Inferencia real Keras / TensorFlow
    if backend_info["backend"] == "keras":
        if backend_info["runtime_error"]:
            return {
                "prob_cnn": None,
                "prediccion_cnn": "Modelo CNN no disponible",
                "modo": "ERROR_KERAS",
                "detalle": backend_info["runtime_error"],
            }

        try:
            import tensorflow as tf
        except (ImportError, OSError) as exc:
            return {
                "prob_cnn": None,
                "prediccion_cnn": "Modelo CNN no disponible",
                "modo": "ERROR_KERAS",
                "detalle": f"No se pudo inicializar TensorFlow para {backend_info['path'].name}: {exc}",
            }

        try:
            model = _load_keras_model(str(backend_info["path"]))
            input_shape = model.input_shape
            h = int(input_shape[1]) if input_shape and len(input_shape) >= 3 and input_shape[1] else 224
            w = int(input_shape[2]) if input_shape and len(input_shape) >= 3 and input_shape[2] else 224
            arr = _preprocess_image_array(image_bytes, (w, h))
            batch = np.expand_dims(arr, axis=0)
            pred = np.asarray(model.predict(batch, verbose=0))
            if pred.ndim != 2 or pred.shape[0] != 1 or pred.shape[1] not in (1, 2):
                raise ValueError(f"Salida CNN inesperada: forma {pred.shape}. Se esperaba (1, 1) o (1, 2).")
            prob = float(pred[0, 0]) if pred.shape[1] == 1 else float(pred[0, 1])
            prob = round(float(np.clip(prob, 0.0, 1.0)), 4)
            return {
                "prob_cnn": prob,
                "prediccion_cnn": "Sospecha de neumonía (CNN)" if prob >= 0.50 else "Sin sospecha de neumonía (CNN)",
                "modo": "CNN_REAL_KERAS",
                "detalle": f"Inferencia real con {backend_info['path'].name}.",
            }
        except (OSError, TypeError, ValueError, RuntimeError, tf.errors.OpError) as exc:
            return {
                "prob_cnn": None,
                "prediccion_cnn": "No se pudo analizar con el modelo CNN",
                "modo": "ERROR_KERAS",
                "detalle": f"No se pudo analizar la imagen con {backend_info['path'].name}: {exc}",
            }

    # 3. Inferencia real PyTorch si el archivo existe y torch está instalado
    if backend_info["backend"] == "pytorch":
        try:
            import torch  # type: ignore

            model = torch.load(str(backend_info["path"]), map_location="cpu", weights_only=False)
            model.eval()
            arr = _preprocess_image_array(image_bytes, (224, 224))
            tensor = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0)
            with torch.no_grad():
                out = model(tensor)
                if out.shape[-1] == 1:
                    prob = float(torch.sigmoid(out)[0, 0].item())
                else:
                    prob = float(torch.softmax(out, dim=-1)[0, 1].item())
            prob = round(float(np.clip(prob, 0.0, 1.0)), 4)
            return {
                "prob_cnn": prob,
                "prediccion_cnn": "Sospecha de neumonía (CNN)" if prob >= 0.50 else "Sin sospecha de neumonía (CNN)",
                "modo": "CNN_REAL_PYTORCH",
                "detalle": f"Inferencia real con {backend_info['path'].name}.",
            }
        except Exception as exc:
            prob_demo = _demo_estimate_from_image(image_bytes)
            return {
                "prob_cnn": prob_demo,
                "prediccion_cnn": "Sospecha de neumonía (Modo Demo)" if prob_demo >= 0.50 else "Sin sospecha (Modo Demo)",
                "modo": "MODO_DEMO_FALLBACK",
                "detalle": f"Se encontró modelo PyTorch pero no pudo cargarse ({exc}). Usando simulación demo.",
            }

    # 4. Modo demo limpio mientras Sebastián entrega el archivo final
    prob_demo = _demo_estimate_from_image(image_bytes)
    return {
        "prob_cnn": prob_demo,
        "prediccion_cnn": "Sospecha de neumonía (Simulación CNN)" if prob_demo >= 0.50 else "Sin sospecha (Simulación CNN)",
        "modo": "MODO_DEMO_SIMULADO",
        "detalle": "Simulación temporal de CNN. Para usar el modelo real, instala TensorFlow y guarda el modelo Keras en `models/` o ingresa la probabilidad manual.",
    }

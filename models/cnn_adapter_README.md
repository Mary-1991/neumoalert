# 🔌 Cómo conectar la Red Neuronal (CNN) de Sebastián en NEUMOALERT

El archivo `src/cnn_adapter.py` ya está preparado para detectar y usar automáticamente el modelo CNN entrenado en radiografías de tórax.

## Paso 1: Exportar el modelo desde Google Colab

### Si el modelo fue entrenado con TensorFlow / Keras:
```python
model.save("cnn_pneumonia.keras")  # también sirve .h5
```

### Si el modelo fue entrenado con PyTorch:
```python
import torch
torch.save(model, "cnn_pneumonia.pt")  # también sirve .pth
```

## Paso 2: Copiar el archivo en esta carpeta (`models/`)
El modelo actualmente integrado se detecta con este nombre:
- `models/modelscnn_pneumonia.keras`

También se aceptan estos nombres alternativos:
- `models/cnn_pneumonia.keras` (o `models/cnn_pneumonia.h5`)
- o `models/cnn_pneumonia.pt` (o `models/cnn_pneumonia.pth`)

## Paso 3: Instalar la librería correspondiente (solo si se corre localmente)
- Para Keras: `pip install -r requirements.txt` (incluye TensorFlow)
- Para PyTorch: `pip install torch torchvision`

En Windows con Python 3.12, los requisitos limitan TensorFlow a la serie 2.16, NumPy a versiones menores que 2 y Streamlit a una versión compatible con el protobuf requerido por TensorFlow.

El modelo Keras integrado recibe imágenes RGB de 150 × 150 píxeles y entrega una probabilidad binaria. Al reiniciar `streamlit run app.py`, la barra lateral indicará si la CNN está conectada. Solo el estado verde confirma que TensorFlow pudo iniciar; detectar el archivo `.keras` por sí solo no confirma que la inferencia funcione.

Al subir una imagen JPG o PNG con la CNN disponible, la predicción real se fusionará con el Random Forest y el NLP clínico. Si TensorFlow no puede iniciar, la aplicación mostrará el error y no presentará una probabilidad inventada como inferencia real. La entrada manual de probabilidad es únicamente para pruebas o para registrar el resultado de una inferencia externa.

En Windows, instala el runtime Microsoft Visual C++ Redistributable 2015–2022 (x64). Si acabas de actualizarlo, reinicia Windows y comprueba TensorFlow en el entorno de la aplicación:

```powershell
.\.venv\Scripts\python.exe -c "import tensorflow as tf; print(tf.__version__)"
```

Si cambiaste de versión de TensorFlow, reinstala los requisitos en el entorno de la aplicación y reinicia Streamlit:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

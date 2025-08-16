import io
from fastapi import FastAPI, UploadFile, File
from PIL import Image
import numpy as np
import tensorflow as tf
from tensorflow.keras.preprocessing import image
import os

# Cargar el modelo
model = tf.keras.models.load_model("models/pet_classifier.h5")

# Crear la aplicación FastAPI
app = FastAPI()

@app.post("/predict/")
async def predict(file: UploadFile = File(...)):
    # Leer la imagen de la solicitud
    image_bytes = await file.read()
    pil_image = Image.open(io.BytesIO(image_bytes))

    # Preprocesar la imagen para el modelo
    pil_image = pil_image.resize((150, 150))  # Ajustar a las dimensiones del modelo
    img_array = image.img_to_array(pil_image)
    img_array = np.expand_dims(img_array, axis=0) / 255.0

    # Realizar la predicción
    prediction = model.predict(img_array)
    class_names = ['akira', 'coco', 'pecas']
    predicted_class = class_names[np.argmax(prediction)]
    confidence = np.max(prediction) * 100

    return {"predicted_class": predicted_class, "confidence": confidence}

# Ejecutar la API con Uvicorn
if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)

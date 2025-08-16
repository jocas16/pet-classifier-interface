import os
import streamlit as st
import numpy as np
import cv2
import tensorflow as tf
from tensorflow.keras.preprocessing import image
from PIL import Image
import io

# Desactivar optimizaciones de oneDNN de TensorFlow
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"

# Verificar si el modelo existe
if not os.path.exists("models/pet_classifier.h5"):
    st.error("El modelo no se encuentra en la ruta especificada.")

# Cargar el modelo entrenado
@st.cache_data
def load_model():
    model = tf.keras.models.load_model("models/pet_classifier.h5")
    return model

model = load_model()

st.title("Clasificador de Mascotas 🐶🐱🐰")
st.write("Toma una foto con tu cámara para saber a cuál de tus mascotas corresponde.")

# Usar el widget de cámara de Streamlit
captured_image = st.camera_input("Captura una imagen")

if captured_image is not None:
    # Convertir la imagen de bytes a un objeto PIL
    image_bytes = captured_image.getvalue()
    pil_image = Image.open(io.BytesIO(image_bytes))

    # Mostrar la imagen capturada
    st.image(pil_image, caption="Imagen Capturada", use_container_width=True)

    # Preprocesar la imagen para el modelo
    pil_image = pil_image.resize((150, 150))  # Asegúrate de que las dimensiones sean las correctas
    img_array = image.img_to_array(pil_image)
    img_array = np.expand_dims(img_array, axis=0) / 255.0

    try:
        # Realizar la predicción
        prediction = model.predict(img_array)
        class_names = ['akira', 'coco', 'pecas']  # Asegúrate de que estén en orden alfabético o como corresponda
        predicted_class = class_names[np.argmax(prediction)]
        confidence = np.max(prediction) * 100

        # Mostrar la predicción
        st.write(f"**Predicción:** {predicted_class}")
        st.write(f"**Confianza:** {confidence:.2f}%")

        # Descripción adicional de las clases
        class_descriptions = {
            'akira': 'Perro Akira',
            'coco': 'Gato Coco',
            'pecas': 'Conejo Pecas'
        }
        st.write(f"**Descripción:** {class_descriptions.get(predicted_class, 'Descripción no disponible')}")

    except Exception as e:
        st.error(f"Ocurrió un error durante la predicción: {e}")

# Botón para hacer una nueva captura
if st.button("Capturar otra imagen"):
    captured_image = None

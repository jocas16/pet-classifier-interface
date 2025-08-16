import streamlit as st
import requests
from PIL import Image
import io

# Título de la app
st.title("Clasificador de Mascotas 🐶🐱🐰")

st.write("Toma una foto con tu cámara o sube una imagen para saber a cuál de tus mascotas corresponde.")

# Cargar imagen desde la cámara
captured_image = st.camera_input("Captura una imagen")

# Subir imagen desde el dispositivo
uploaded_image = st.file_uploader("O sube una imagen", type=["jpg", "jpeg", "png"])

# Función para hacer la predicción
def get_prediction(image):
    url = "http://127.0.0.1:8000/predict/"  # Dirección de la API FastAPI
    
    # Convertir la imagen a bytes en memoria para enviarla como un archivo
    img_byte_arr = io.BytesIO()
    image.save(img_byte_arr, format='JPEG')  # Asegúrate de que el formato sea correcto (JPEG, PNG, etc.)
    img_byte_arr = img_byte_arr.getvalue()
    
    # Enviar la imagen al servidor como un archivo
    response = requests.post(url, files={"file": ("image.jpg", img_byte_arr, "image/jpeg")})
    
    # Verificar si la respuesta fue exitosa
    if response.status_code == 200:
        return response.json()
    else:
        return {"predicted_class": "Error", "confidence": 0}

# Si se captura o sube una imagen
if captured_image is not None or uploaded_image is not None:
    if captured_image is not None:
        pil_image = Image.open(io.BytesIO(captured_image.getvalue()))
    else:
        pil_image = Image.open(uploaded_image)

    st.image(pil_image, caption="Imagen Capturada", use_container_width=True)

    # Obtener predicción
    prediction = get_prediction(pil_image)
    st.write(f"**Predicción:** {prediction['predicted_class']}")
    st.write(f"**Confianza:** {prediction['confidence']:.2f}%")

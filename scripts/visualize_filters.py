import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt
import cv2  # Para manejar imágenes

# 1️⃣ **Cargar el modelo preentrenado**
model = tf.keras.models.load_model("models/pet_classifier.h5")

# 2️⃣ **Obtener la primera capa convolucional**
conv_layers = [layer for layer in model.layers[0].layers if isinstance(layer, tf.keras.layers.Conv2D)]
if not conv_layers:
    print("❌ No se encontraron capas convolucionales en el modelo base.")
    exit()

layer = conv_layers[0]  # Seleccionamos la primera capa convolucional

# 3️⃣ **Obtener los filtros de la capa**
weights = layer.get_weights()
filters = weights[0]  # La primera posición contiene los filtros convolucionales

# 4️⃣ **Cargar la imagen de prueba**
image_path = "data/test/akira/1.jpeg"  # Cambia por la imagen que quieres usar
image = cv2.imread(image_path)
image = cv2.resize(image, (150, 150))  # Redimensionar al tamaño de entrada del modelo
image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)  # Convertir a RGB
image = image.astype(np.float32) / 255.0  # Normalizar entre 0 y 1

# 5️⃣ **Aplicar los primeros 6 filtros a la imagen**
fig, axes = plt.subplots(3, 2, figsize=(10, 15))  # 3 filas, 2 columnas
axes = axes.flatten()  # Convertir a lista 1D

for i in range(6):  # Aplicamos los primeros 6 filtros
    kernel = filters[:, :, :, i]  # Obtener el filtro i
    
    # **Convertimos el kernel a 2D promediando los 3 canales RGB**
    kernel = np.mean(kernel, axis=-1)  
    
    # **Aplicamos el filtro a cada canal RGB de la imagen**
    filtered_image = np.zeros_like(image, dtype=np.float32)
    for j in range(3):  # Aplicamos a cada canal (R, G, B)
        filtered_image[:, :, j] = cv2.filter2D(image[:, :, j], -1, kernel)

    # **Escalamos la imagen filtrada a valores entre 0 y 1 para mejorar la visualización**
    min_val, max_val = filtered_image.min(), filtered_image.max()
    if max_val - min_val > 0:
        filtered_image = (filtered_image - min_val) / (max_val - min_val)  # Normalización Min-Max

    # **Forzar tipo de dato a float32 antes de mostrar**
    filtered_image = np.clip(filtered_image, 0, 1)  # Asegurar que los valores están en el rango [0,1]

    # **Mostrar la imagen filtrada en una cuadrícula de 3x2**
    ax = axes[i]
    ax.imshow(filtered_image)  # Asegurar que es float32
    ax.axis("off")
    ax.set_title(f"Filtro {i+1}")

plt.tight_layout()  # Ajustar espaciado entre imágenes
plt.show()

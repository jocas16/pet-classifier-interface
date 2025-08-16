import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras import layers, models
import json

# **Definir directorios para los datos de entrenamiento y prueba**
train_dir = "data/train"  # Carpeta con imágenes de entrenamiento
test_dir = "data/test"    # Carpeta con imágenes de prueba

# **Preprocesamiento de imágenes con Data Augmentation para entrenamiento**
train_datagen = ImageDataGenerator(
    rescale=1./255,            # Normaliza los valores de píxeles entre 0 y 1
    rotation_range=40,         # Rotación aleatoria hasta 40 grados
    width_shift_range=0.2,     # Desplazamiento horizontal del 20%
    height_shift_range=0.2,    # Desplazamiento vertical del 20%
    shear_range=0.2,           # Transformación en corte (shear)
    zoom_range=0.2,            # Zoom aleatorio hasta un 20%
    horizontal_flip=True,      # Voltea horizontalmente las imágenes
    fill_mode='nearest'        # Rellena los píxeles vacíos con el valor más cercano
)

# **Preprocesamiento de imágenes para prueba (sin aumentos, solo normalización)**
test_datagen = ImageDataGenerator(rescale=1./255)

# **Cargar imágenes desde las carpetas y generar lotes de datos**
train_generator = train_datagen.flow_from_directory(
    train_dir, target_size=(150, 150), batch_size=32, class_mode='categorical'
)

test_generator = test_datagen.flow_from_directory(
    test_dir, target_size=(150, 150), batch_size=32, class_mode='categorical'
)

# **Usar Transfer Learning con MobileNetV2**
# Cargamos el modelo MobileNetV2 preentrenado en ImageNet, eliminando la parte superior
base_model = MobileNetV2(weights='imagenet', include_top=False, input_shape=(150, 150, 3))
base_model.trainable = False  # Congelamos las capas del modelo base para no modificar sus pesos

# **Definir la arquitectura del modelo con capas convolucionales adicionales**
model = models.Sequential([
    base_model,                            # Modelo base preentrenado
    layers.Conv2D(64, (3, 3), activation='relu', padding='same'),  # Nueva capa con 64 filtros
    layers.Conv2D(128, (3, 3), activation='relu', padding='same'), # Otra capa con 128 filtros
    layers.MaxPooling2D(pool_size=(2, 2)), # Reducción de tamaño con MaxPooling
    layers.GlobalAveragePooling2D(),       # Reduce dimensiones conservando características importantes
    layers.Dense(256, activation='relu'),  # Capa oculta densa con 256 neuronas y ReLU
    layers.Dropout(0.5),                   # Dropout para reducir sobreajuste
    layers.Dense(3, activation='softmax')  # Capa de salida con 3 neuronas y softmax
])

# **Compilar el modelo**
model.compile(
    optimizer='adam',                      # Optimizador Adam para aprendizaje eficiente
    loss='categorical_crossentropy',       # Función de pérdida para clasificación multiclase
    metrics=['accuracy']                   # Métrica de evaluación: precisión (accuracy)
)

# **Entrenar el modelo**
history= model.fit(
    train_generator,             # Datos de entrenamiento con aumento de datos
    validation_data=test_generator,  # Datos de validación
    epochs=30                     # Entrenamos el modelo por 30 épocas
)

# **Convertir el historial a un diccionario**
history_dict = history.history

# **Guardar el historial en un archivo JSON**
history_path = "models/training_history.json"
with open(history_path, "w") as f:
    json.dump(history_dict, f)  # Guardar en JSON para graficar después


# **Guardar el modelo entrenado en un archivo**
model.save("models/pet_classifier.h5")  # Guarda el modelo en formato .h5

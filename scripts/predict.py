import tensorflow as tf
import numpy as np
from tensorflow.keras.preprocessing import image

# Cargar modelo
model = tf.keras.models.load_model("models/pet_classifier.h5")

# Clases
class_names = ['akira', 'coco', 'pecas']

# Función de predicción
def predict_image(img_path):
    img = image.load_img(img_path, target_size=(150, 150))
    img_array = image.img_to_array(img) / 255.0
    img_array = np.expand_dims(img_array, axis=0)
    prediction = model.predict(img_array)
    predicted_class = class_names[np.argmax(prediction)]
    
    print(f"La imagen es de: {predicted_class}")

# Probar con una imagen
predict_image(r"C:\PP\pet_classifier\data\test\akira\6.jpeg")

import matplotlib.pyplot as plt
import json

# 1️⃣ **Cargar el historial de entrenamiento**
history_path = "models/training_history.json"  # Ruta donde guardamos el historial
with open(history_path, "r") as f:
    history = json.load(f)  # Cargar los datos guardados en formato JSON

# 2️⃣ **Extraer datos**
epochs = range(1, len(history["loss"]) + 1)  # Números de las épocas
train_loss = history["loss"]  # Pérdida en entrenamiento
val_loss = history["val_loss"]  # Pérdida en validación
train_acc = history["accuracy"]  # Precisión en entrenamiento
val_acc = history["val_accuracy"]  # Precisión en validación

# 3️⃣ **Gráfica de la pérdida**
plt.figure(figsize=(12, 5))

plt.subplot(1, 2, 1)  # 1 fila, 2 columnas, primera gráfica
plt.plot(epochs, train_loss, "b-", label="Pérdida Entrenamiento")
plt.plot(epochs, val_loss, "r--", label="Pérdida Validación")
plt.xlabel("Épocas")
plt.ylabel("Pérdida")
plt.title("Evolución de la Pérdida")
plt.legend()
plt.grid()

# 4️⃣ **Gráfica de la precisión**
plt.subplot(1, 2, 2)  # 1 fila, 2 columnas, segunda gráfica
plt.plot(epochs, train_acc, "b-", label="Precisión Entrenamiento")
plt.plot(epochs, val_acc, "r--", label="Precisión Validación")
plt.xlabel("Épocas")
plt.ylabel("Precisión")
plt.title("Evolución de la Precisión")
plt.legend()
plt.grid()

# 5️⃣ **Mostrar las gráficas**
plt.tight_layout()  # Ajustar el diseño para evitar solapamiento
plt.show()

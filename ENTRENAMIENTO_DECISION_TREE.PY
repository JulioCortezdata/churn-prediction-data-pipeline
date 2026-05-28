import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, plot_tree

# =====================================================================
# PASO 5: ENTRENAMIENTO DEL MODELO DE MACHINE LEARNING
# =====================================================================
print("--- Paso 5.1: Cargando el Dataset Preprocesado ---")

# 1. Cargamos el archivo limpio que generamos en el paso anterior
df_modelo = pd.read_csv("data_limpia_churn.csv")

# 2. Separamos las características (X) de la variable objetivo (y)
X = df_modelo.drop(columns=["Churn"])
y = df_modelo["Churn"]

# 3. Dividimos la data: 80% para entrenar la IA y 20% para evaluarla
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print(f"[INFO] Registros para Entrenamiento: {X_train.shape[0]}")
print(f"[INFO] Registros para Evaluación (Test): {X_test.shape[0]}\n")


print("--- Paso 5.2: Entrenando el Árbol de Decisión ---")

# 4. Inicializamos el modelo limitando la profundidad a 4 niveles para que sea entendible
modelo_arbol = DecisionTreeClassifier(max_depth=4, random_state=42)

# Entrenamos la IA con los datos de entrenamiento
modelo_arbol.fit(X_train, y_train)
print("[INFO] ¡Modelo entrenado con éxito!\n")


print("--- Paso 5.3: Evaluando la Precisión de la IA ---")

# 5. Hacemos las predicciones con los datos de prueba que el modelo nunca vio
y_pred = modelo_arbol.predict(X_test)

# Imprimimos las métricas de rendimiento en la terminal
print("\n==================================================================")
print("REPORTE DE CLASIFICACIÓN (MÉTRICAS DEL MODELO):")
print("==================================================================")
print(classification_report(y_test, y_pred))


# 6. Guardar la estructura visual del árbol en una imagen para analizar la lógica empresarial
print("\n--- Paso 5.4: Exportando el Gráfico del Árbol de Decisión ---")
plt.figure(figsize=(20, 10))
plot_tree(
    modelo_arbol,
    feature_names=X.columns,
    class_names=["Se Queda", "Se Va"],
    filled=True,
    rounded=True,
    fontsize=10,
)
plt.savefig("estructura_arbol_decision.png", dpi=300, bbox_inches="tight")
print(
    "[EXITO] La lógica del árbol se ha guardado como 'estructura_arbol_decision.png'"
)
plt.show()
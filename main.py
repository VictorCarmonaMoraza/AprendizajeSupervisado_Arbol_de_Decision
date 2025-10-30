# 1-Importar librerias
from sklearn.tree import DecisionTreeClassifier, plot_tree
import pandas as pd
import matplotlib.pyplot as plt

# 2-Crear dataset de ejemplo
data = {
    'Edad': [22, 25, 47, 52, 46, 56, 23, 50],
    'Ingresos': [25000, 40000, 45000, 30000, 50000, 52000, 22000, 48000],
    'Compra': ['No', 'No', 'Si', 'Si', 'Si', 'Si', 'No', 'Si']
}
df = pd.DataFrame(data)
print(df)

# 3-Preparar datos para el modelo
X = df[['Edad', 'Ingresos']]
y = df['Compra']

# 4-Crear y entrenar el modelo
model_tree = DecisionTreeClassifier()
model_tree.fit(X, y)

# 5-Visualizar el árbol de decisión
plt.figure(figsize=(20,6))
plot_tree(model_tree, feature_names=['Edad', 'Ingresos'], class_names=['No', 'Si'], filled=True)
plt.title("Árbol de Decisión para Predicción de Compras")
plt.show()

# 6-Hacer predicciones con el modelo entrenado
prediccion = model_tree.predict([[30, 70000]])
print("¿Compra?:",prediccion[0])


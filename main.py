# 1️⃣ Importar librerías
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report

# 2️⃣ Cargar dataset CSV
df = pd.read_csv(
    r'C:\Users\Victo\Desktop\UDEMY\MACHINE_LEARNING_MODELOS\APRENDIZAJE_SUPERVISADO\Decision_Tree\dataset\diabetes_prediction_dataset.csv',
    sep=","
)

# 3️⃣ Preprocesar datos
df['gender'] = df['gender'].map({'Male': 1, 'Female': 0})
df['smoking_history'] = df['smoking_history'].astype('category').cat.codes
df = df.dropna()  # elimina valores nulos

# 4️⃣ Preparar variables de entrada (X) y salida (y)
X = df[['gender', 'age', 'hypertension', 'heart_disease',
        'smoking_history', 'bmi', 'HbA1c_level', 'blood_glucose_level']]
y = df['diabetes']

# 5️⃣ Dividir los datos en entrenamiento y prueba (80% / 20%)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 6️⃣ Crear y entrenar el modelo
model_tree = DecisionTreeClassifier(
    criterion='entropy',
    max_depth=6,
    min_samples_split=10,
    random_state=42
)
model_tree.fit(X_train, y_train)

# 7️⃣ Evaluar el modelo
y_pred = model_tree.predict(X_test)

print("\n📈 RESULTADOS DEL MODELO:")
print("Precisión (accuracy):", round(accuracy_score(y_test, y_pred), 3))
print("\nReporte de clasificación:\n", classification_report(y_test, y_pred))

# 8️⃣ Visualizar el árbol de decisión
plt.figure(figsize=(20, 8))
plot_tree(
    model_tree,
    feature_names=X.columns,
    class_names=['No diabético', 'Diabético'],
    filled=True,
    rounded=True
)
plt.title("Árbol de Decisión – Predicción de Diabetes")
plt.show()

# 9️⃣ Hacer una predicción de ejemplo
# Ejemplo: Male (1), age=60, hypertension=1, heart_disease=0, smoking_history=2, bmi=28.5, HbA1c=6.4, glucose=155
prediccion = model_tree.predict([[1, 60, 1, 0, 2, 28.5, 6.4, 155]])[0]
print(prediccion)
proba = model_tree.predict_proba([[1, 60, 1, 0, 2, 28.5, 6.4, 155]])[0]
print(f'Probabilidad de la predicción: {prediccion} ---->{proba}')

if prediccion == 1:
    print(f"🩸 Predicción: 1 → Diabético (confianza: {proba[1]*100:.2f}%)")
else:
    print(f"🩸 Predicción: 0 → No diabético (confianza: {proba[0]*100:.2f}%)")

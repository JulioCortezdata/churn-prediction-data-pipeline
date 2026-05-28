import numpy as np
import pandas as pd
from sqlalchemy import create_engine
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import confusion_matrix, roc_curve, auc, RocCurveDisplay
def main():
    # 1. Connection
    SERVER_NAME = "localhost"
    DATABASE_NAME = "TelcoAnalytics"
    conexion_string = f"mssql+pyodbc://@{SERVER_NAME}/{DATABASE_NAME}?driver=ODBC+Driver+17+for+SQL+Server&trusted_connection=yes"
    engine = create_engine(conexion_string)
    
    print("Leyendo datos de la base de datos...")
    query = "SELECT * FROM ClientesChurn;"
    df = pd.read_sql(query, con=engine)
    
    # 2. Preprocesamiento básico
    # Manejar 'TotalCharges' que puede venir como string vación ' '
    df['TotalCharges'] = pd.to_numeric(df['TotalCharges'].replace(' ', np.nan))
    df.dropna(subset=['TotalCharges'], inplace=True)
    
    # Eliminar 'customerID' ya que no aporta poder predictivo
    df.drop(columns=['customerID'], inplace=True, errors='ignore')
    
    # Separar características (X) y variable objetivo (y)
    X = df.drop(columns=['Churn'])
    y = df['Churn'].map({'Yes': 1, 'No': 0})
    
    # Identificar variables categóricas
    cat_cols = X.select_dtypes(include=['object']).columns
    
    # Aplicar codificación 'dummies' para las categóricas
    X = pd.get_dummies(X, columns=cat_cols, drop_first=True)
    
    # 3. Train-Test Split ("train especifico")
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    print(f"Dimensiones de entrenamiento: {X_train.shape}")
    print(f"Dimensiones de prueba: {X_test.shape}")
    
    # Escalar numéricas
    num_cols = ['tenure', 'MonthlyCharges', 'TotalCharges']
    scaler = StandardScaler()
    X_train[num_cols] = scaler.fit_transform(X_train[num_cols])
    X_test[num_cols] = scaler.transform(X_test[num_cols])
    
    # 4. Entrenamiento del Modelo
    print("Entrenando RandomForestClassifier...")
    model = RandomForestClassifier(n_estimators=100, random_state=42, max_depth=10)
    model.fit(X_train, y_train)
    
    # Predicciones y probabilidades
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]
    
    # 5. Evaluación y Gráficos
    # Matriz de Confusión
    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(6,5))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', cbar=False,
                xticklabels=['No Churn', 'Churn'], 
                yticklabels=['No Churn', 'Churn'])
    plt.title('Matriz de Confusión')
    plt.xlabel('Predicción')
    plt.ylabel('Real')
    plt.tight_layout()
    plt.savefig('matriz_confusion.png')
    plt.close()
    print("Matriz de Confusión guardada como 'matriz_confusion.png'")
    
    # Curva ROC y AUC
    fpr, tpr, thresholds = roc_curve(y_test, y_prob)
    roc_auc = auc(fpr, tpr)
    
    plt.figure(figsize=(7,6))
    plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'Curva ROC (AUC = {roc_auc:.3f})')
    plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('Tasa de Falsos Positivos (FPR)')
    plt.ylabel('Tasa de Verdaderos Positivos (TPR)')
    plt.title('Curva ROC - Modelo de Churn')
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig('curva_roc.png')
    plt.close()
    print(f"Curva ROC guardada como 'curva_roc.png' con AUC = {roc_auc:.3f}")
if __name__ == '__main__':
    main()

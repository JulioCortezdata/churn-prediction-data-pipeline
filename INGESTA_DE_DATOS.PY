import os
import numpy as np
import pandas as pd
from sqlalchemy import create_engine

# =====================================================================
# PASO 1: INGESTA AUTOMATIZADA (Lectura del CSV y carga en SQL Server)
# =====================================================================

# 1.  ruta exacta en el Escritorio (Desktop)
ruta_csv = (
    r"C:\Users\LENOVO\Desktop\proyecto churn\WA_Fn-UseC_-Telco-Customer-Churn.csv"
)

# Leemos el archivo con Pandas
df_crudo = pd.read_csv(ruta_csv)

print("--- Paso 1.1: Archivo CSV leído correctamente ---")
print(f"Registros listos para enviar: {df_crudo.shape[0]}")
print(f"Columnas detectadas: {df_crudo.shape[1]}\n")


# 2. Configuración de la conexión usando LOCALHOST
SERVER_NAME = "localhost"
DATABASE_NAME = "TelcoAnalytics"

print(f"Conectando al servidor: {SERVER_NAME}...")
print(f"Base de datos objetivo: {DATABASE_NAME}...")

# Construimos la cadena de conexión con el Driver nativo de Windows
conexion_string = f"mssql+pyodbc://@{SERVER_NAME}/{DATABASE_NAME}?driver=ODBC+Driver+17+for+SQL+Server&trusted_connection=yes"
engine = create_engine(conexion_string)


# 3. Exportación automatizada hacia la Base de Datos
print("\n--- Paso 1.2: Iniciando inyección a SQL Server ---")

try:
    # .to_sql creará la tabla 'ClientesChurn' automáticamente
    df_crudo.to_sql(
        name="ClientesChurn", con=engine, if_exists="replace", index=False
    )

    print("\n==================================================================")
    print("¡EXITO TOTAL! La data ha sido inyectada de Python a SQL Server.")
    print("La tabla 'ClientesChurn' ya existe dentro de 'TelcoAnalytics'.")
    print("==================================================================")

except Exception as e:
    print("\n[ERROR DE CONEXIÓN]")
    print(
        "Asegúrate de que la base de datos esté creada en SSMS con: CREATE DATABASE TelcoAnalytics;"
    )
    print(f"Detalle del error: {e}")
    
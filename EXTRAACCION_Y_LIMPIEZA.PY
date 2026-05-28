import numpy as np
import pandas as pd
from sqlalchemy import create_engine

# =====================================================================
# PASO 2: EXTRACCIÓN ESTRUCTURADA DESDE LA BASE DE DATOS
# =====================================================================

# 1. Configurar los parámetros de conexión con localhost
SERVER_NAME = "localhost"
DATABASE_NAME = "TelcoAnalytics"

conexion_string = f"mssql+pyodbc://@{SERVER_NAME}/{DATABASE_NAME}?driver=ODBC+Driver+17+for+SQL+Server&trusted_connection=yes"
engine = create_engine(conexion_string)

print("--- Paso 2.1: Estableciendo conexión con SQL Server ---")

# 2. Escribir la consulta SQL estructurada para extraer la data
# En un entorno profesional, aquí filtramos o seleccionamos columnas específicas
query = "SELECT * FROM ClientesChurn;"

print("Ejecutando consulta: SELECT * FROM ClientesChurn...")
df = pd.read_sql(query, con=engine)

print("\n==================================================================")
print("¡EXTRACCIÓN COMPLETA CON ÉXITO!")
print(f"Data extraída desde SQL: {df.shape[0]} filas y {df.shape[1]} columnas.")
print("==================================================================")

# 3. Mostrar las primeras filas extraídas para asegurar consistencia
print("\nMuestra de las primeras 3 filas recuperadas:")
print(df.head(3))
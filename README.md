# Reducción de Dimensionalidad - Comprar vs Alquilar Vivienda
**Dataset:** comprar_alquilar.csv  
**202 personas | 9 variables financieras y personales**

Análisis no supervisado usando **PCA (Análisis de Componentes Principales)** para reducir dimensionalidad y visualizar patrones.

## Resultados finales
- Algoritmo: **PCA con StandardScaler**
- Componentes necesarios para > 80% de varianza: **5**
- Varianza explicada con 5 componentes: **82.3%**
- Varianza explicada solo con 2 componentes: **47.1%**

**Conclusión clave:**  
Escalar los datos es **imprescindible** en este dataset (variables como vivienda están en cientos de miles y gastos en cientos).  
Sin escalamiento → PCA dominado por “vivienda” y “ahorros”.  
Con escalamiento → componentes más equilibrados e interpretables.

## Archivos
- `comprar_alquilar.csv` → dataset original
- `comprar_alquilar_pca.ipynb` → notebook completo con análisis, gráficas y explicación
- `best_pca_model.pkl` → modelo PCA entrenado (5 componentes)
- `scaler.pkl` → StandardScaler entrenado (obligatorio para nuevas predicciones)

## Uso rápido del modelo
```python
import joblib
import pandas as pd

# Cargar modelo y escalador
pca = joblib.load('best_pca_model.pkl')
scaler = joblib.load('scaler.pkl')

# Ejemplo: nueva persona
nueva_persona = [[6000, 1000, 0, 600, 50000, 400000, 0, 2, 2]]  # mismo orden que dataset
nueva_persona_scaled = scaler.transform(nueva_persona)
datos_reducidos = pca.transform(nueva_persona_scaled)

print("Datos reducidos a 5 dimensiones:")
print(datos_reducidos)

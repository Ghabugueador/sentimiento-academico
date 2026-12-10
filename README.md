# Clasificación del sentimiento en evaluaciones de artículos científicos en español

Clasifica comentarios de revisión de artículos científicos en español en tres clases de sentimiento con TF-IDF y modelos clásicos de scikit-learn (Regresión Logística, Naive Bayes multinomial y SVM lineal). La partición se hace **por artículo**, para que comentarios del mismo artículo no aparezcan a la vez en entrenamiento y prueba.

## Ejecutar

```powershell
pip install -r requirements.txt
.\abrir_notebook.bat
```

En Linux/macOS: `./abrir_notebook.sh`. El notebook está en `notebooks/sentiment_analysis.ipynb`.

## Resultados en prueba

| Modelo | Accuracy | F1 macro |
|---|---|---|
| Regresión Logística | 0.587 | 0.512 |
| Naive Bayes multinomial | 0.507 | 0.377 |
| SVM lineal (elegido por CV) | 0.467 | 0.388 |
| Base: clase mayoritaria | 0.440 | 0.204 |

Métricas completas, matriz de confusión y gráficos en [`resultados/`](resultados/).

## 4. Metodología y desarrollo

### 4.1 Dataset y etiquetado

| Tema | Celda |
| --- | --- |
| Configurar el entorno | 1 |
| Cargar el dataset español | 2 |
| Revisar el esquema | 3 |
| Elegir texto, etiqueta y grupo | 4 |
| Excluir comentarios vacíos | 5 |
| Revisar duplicados | 6 |
| Construir las tres etiquetas | 7 |
| Mostrar la distribución | 8 |

### 4.2 Limpieza y vectorización

| Tema | Celda |
| --- | --- |
| Limpiar el texto español | 9 |
| Configurar TF-IDF | 12 |
| Transformar los textos con TF-IDF | 13 |
| Inspeccionar las matrices | 14 |

### 4.3 Partición

| Tema | Celda |
| --- | --- |
| Definir entradas, etiquetas y grupos | 10 |
| Separar por artículo | 11 |

### 4.4 Modelos e hiperparámetros

| Tema | Celda |
| --- | --- |
| Crear los modelos | 15 |
| Configurar hiperparámetros y validación | 16 |
| Entrenar y seleccionar el modelo | 17 |
| Calcular las métricas de prueba | 18 |
| Comparar las métricas | 19 |
| Guardar los resultados | 20 |
| Mostrar métricas por clase | 21 |
| Mostrar la matriz de confusión | 22 |

### 4.5 Explicación del código

| Tema | Celda |
| --- | --- |
| Demostración de la práctica | 23 |

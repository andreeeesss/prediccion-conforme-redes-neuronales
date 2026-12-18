# Predicción conforme en redes neuronales

**Clasificación selectiva con control estadístico del riesgo** · Trabajo Fin de Grado, Grado en Estadística, Universidad de Extremadura (noviembre de 2026).

Autor: **Andrés Murillo Salguero**
Dirección: Daniel Francisco Merino Delgado y María Isabel Parra Arévalo (Departamento de Matemáticas, UEx)

---

## Resumen

Que un clasificador acierte mucho de media no significa que todas sus respuestas sean fiables. Este trabajo estudia la **clasificación selectiva**: el modelo solo da una respuesta cuando su confianza supera un umbral y se abstiene en los casos dudosos.

El umbral no se elige a ojo. Se calibra con un conjunto independiente mediante una **cota superior binomial del riesgo**, dentro del marco *Learn then Test* (Angelopoulos et al., 2022). Así se obtiene una garantía estadística: con probabilidad al menos 1 − δ, el error entre las predicciones aceptadas no supera α.

El enfoque es útil cuando un error tiene un coste alto, por ejemplo en el apoyo al diagnóstico clínico. Ahí es preferible que el sistema diga «no lo sé» y derive el caso a un profesional.

## Metodología

1. **Datos:** MNIST (dígitos manuscritos, 28 × 28 píxeles). El conjunto de entrenamiento se divide en 40.000 imágenes de entrenamiento y 20.000 de validación. Después se reduce de forma estratificada por clase para simular escenarios con pocos datos.
2. **Modelos** (PyTorch):

   | Modelo | Arquitectura | Parámetros |
   |---|---|---|
   | MLP 0 | 784 → 1024 → 10 (tanh) | 814.090 |
   | MLP 1 | 784 → 1024 → 512 → 10 (tanh) | 1.333.770 |
   | MLP profundo | 784 → 1024 → 1024 → 512 → 10 (tanh) | 2.383.370 |
   | CNN | Inspirada en LeNet-5 (3 convoluciones, 2 max-pooling, 2 capas densas, ReLU) | 44.426 |

3. **Entrenamiento:** descenso de gradiente estocástico (tasa de aprendizaje 0,1, momento 0,6, lotes de 16) con entropía cruzada.
4. **Clasificación selectiva:** la confianza de cada predicción es la probabilidad softmax máxima. Con α = 0,1 y δ = 0,1 se calibra el umbral λ̂ sobre 100 imágenes del conjunto de test. La regla se evalúa sobre las 9.900 restantes.

## Resultados del experimento principal

Entrenamiento con 10 imágenes por clase (100 en total), validación con 5 por clase y evaluación selectiva sobre 9.900 imágenes.

| Modelo | Épocas | Exactitud (test reducido) | Umbral λ̂ | Exactitud selectiva | Riesgo selectivo | Cobertura |
|---|---|---|---|---|---|---|
| MLP 0 | 27 | 79 % | 0,2221 | 97,87 % | 2,13 % | 33,67 % |
| MLP 1 | 12 | 65 % | 0,1791 | 96,17 % | 3,83 % | 31,88 % |
| MLP profundo | 27 | 78 % | 0,2261 | 98,00 % | 2,00 % | 27,73 % |
| CNN (LeNet-5) | 27 | 82 % | 0,9995 | 98,37 % | 1,63 % | 36,62 % |

- En los cuatro modelos el riesgo selectivo queda **por debajo del objetivo del 10 %**.
- Entre las imágenes rechazadas, la tasa de error habría sido de entre el 27,6 % y el 57,0 %. La regla separa bien los casos difíciles.
- La CNN obtiene la mayor exactitud, la mayor cobertura y el menor riesgo con muchos menos parámetros. Aun así, las diferencias no pueden atribuirse solo a la arquitectura, porque el número de épocas no es igual en todos los modelos.

**Experimentos complementarios** (carpetas `02`, `03` y `04`): con más datos de entrenamiento la exactitud base sube, hasta el 97,6 % en la CNN con el conjunto completo. A la vez, el umbral calibrado baja hasta aceptar casi todas las predicciones. La abstención aporta más cuanto más débil es el modelo. Los tamaños de entrenamiento, calibración y evaluación varían entre estos cuadernos y están indicados en cada uno.

## Estructura del repositorio

```
├── notebooks/
│   ├── 01_experimento_principal_10_por_clase/   # Resultados recogidos en la memoria
│   ├── 02_un_cuarto_entrenamiento/              # 1.000 imágenes por clase
│   ├── 03_un_octavo_entrenamiento/              # 500 imágenes por clase
│   └── 04_conjunto_completo/                    # 40.000 imágenes de entrenamiento
├── src/
│   └── clasificacion_selectiva.py               # Calibración del umbral reutilizable (NumPy/SciPy)
├── borradores/
│   └── modelos_borrador.py                      # Primera versión del código
├── docs/
│   ├── memoria_TFG_prediccion_conforme.pdf
│   └── presentacion_TFG.pptx
├── requirements.txt
└── README.md
```

Cada carpeta de `notebooks/` contiene `mlp_0`, `mlp_1`, `mlp_profundo` y `cnn_lenet5` (o los disponibles). Los cuadernos conservan sus salidas: curvas de pérdida, matrices de confusión y ejemplos de aceptación y abstención.

## Cómo reproducirlo

```bash
git clone https://github.com/andreeeesss/prediccion-conforme-redes-neuronales.git
cd prediccion-conforme-redes-neuronales
pip install -r requirements.txt
jupyter notebook
```

Los cuadernos se ejecutaron en Google Colab y descargan MNIST en `/content`. Para ejecutarlos en local, cambia esa ruta por una carpeta propia, por ejemplo `./data`.

El módulo `src/clasificacion_selectiva.py` implementa la calibración del umbral de forma independiente del modelo. Solo necesita la confianza de cada predicción y si fue correcta:

```python
from src.clasificacion_selectiva import calibrar_umbral, evaluar

lam = calibrar_umbral(confianza_cal, acierto_cal, alpha=0.1, delta=0.1)
metricas = evaluar(confianza_eval, acierto_eval, lam)
```

Ejecutar `python src/clasificacion_selectiva.py` lanza un ejemplo con datos simulados.

## Limitaciones

- Los modelos se entrenaron con conjuntos muy reducidos y con distinto número de épocas.
- La semilla controla las particiones de datos, pero no el reparto entre calibración y evaluación ni la inicialización de los pesos en todos los cuadernos. Las métricas pueden variar entre ejecuciones.
- En los MLP la salida ya incluye softmax y se vuelve a aplicar softmax para obtener la confianza. Eso comprime las puntuaciones y explica umbrales cercanos a 0,2 (memoria, apartado 4.5.2).

## Referencias principales

- Angelopoulos, A. N. y Bates, S. (2023). *Conformal Prediction: A Gentle Introduction*. Foundations and Trends in Machine Learning.
- Angelopoulos, A. N., Bates, S., Candès, E. J., Jordan, M. I. y Lei, L. (2022). *Learn then Test: Calibrating Predictive Algorithms to Achieve Risk Control*. arXiv:2110.01052.
- Vovk, V., Gammerman, A. y Shafer, G. (2005). *Algorithmic Learning in a Random World*. Springer.
- James, G., Witten, D., Hastie, T. y Tibshirani, R. (2021). *An Introduction to Statistical Learning*. Springer.

## Contacto

Andrés Murillo Salguero · andresmurillosalguero@gmail.com

# Análisis global de StyleBot

## Alcance de la comparación

StyleBot combina componentes que resuelven tareas diferentes. Por ello, no se deben comparar directamente la varianza explicada, NMI, Precision@5, F1 macro y recompensa de aprendizaje por refuerzo. Cada métrica se interpreta dentro de su propio componente.

## Resultados principales

- PCA: con 50 componentes conserva 86.3% de la varianza.
- Mejor modelo clásico: la regresión logística con HOG y momentos de Hu obtuvo F1 macro de 0.8839 en prueba. Superó a los otros modelos clásicos evaluados.
- K-Means: con k=10 obtuvo NMI de 0.5121 en validación.
- Recomendador: PCA 50 con distancia coseno logró Precision@5 de 0.8321.
- CNN: Arquitectura C obtuvo F1 macro de 0.9259 en prueba.
- Aprendizaje por refuerzo: Dyna-Q obtuvo 93.6% de éxito de prendas, por encima de Q-Learning (92.4%) y del agente aleatorio (1.6%).

## Conclusión

No existe un modelo único que resuelva todo el sistema. La regresión logística con HOG y Hu fue el mejor modelo clásico para clasificar. PCA reduce dimensiones, K-Means explora similitudes, el recomendador propone prendas similares, la CNN identifica la prenda y Dyna-Q decide cómo acomodarla.

## Limitaciones

- K-Means no usa etiquetas y sus grupos no representan necesariamente categorías exactas.
- El recomendador puede confundir prendas con siluetas similares.
- La CNN puede cometer errores de clasificación.
- Dyna-Q depende de una representación del entorno para generar experiencias simuladas.

## Fuentes internas

- documentacion/APORTE_AGRUPAMIENTO_RECOMENDADOR.md
- notebooks/03_modelos.ipynb
- resultados/tablas/kmeans_metricas.csv
- resultados/tablas/recomendador_comparacion_validacion.csv
- resultados/entrega2/tabla_evaluacion_final_prueba.csv
- resultados/entrega3/qlearning_dynaq_resumen.csv

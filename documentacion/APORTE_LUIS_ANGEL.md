# Aportación de Luis Ángel Mendoza Gaytán en las cuatro entregas

**Integrante:** Luis Ángel Mendoza Gaytán (GitHub: MGluisb)
**Roles:** aprendizaje no supervisado y recomendador (Entrega 1); inferencia e integración (Entrega 2); simulación y aprendizaje por refuerzo (Entregas 3 y 4).

## Resumen

| Entrega | Qué hice | Resultado principal |
|---|---|---|
| 1 | Agrupamiento con K-Means y recomendador de prendas parecidas | Precision@5 de 0.821 en prueba; el azar da 0.100 |
| 2 | Guardado, carga e inferencia de la CNN final y comparación con MobileNetV2 | La CNN C tiene 93.2 % de exactitud en validación y es unas 7 veces más rápida que MobileNetV2 |
| 3 | Entorno del almacén, Q-Learning, Dyna-Q, tablas Q y resultados reproducibles | Dyna-Q coloca el 93.6 % de las prendas; Q-Learning, el 92.4 %; el agente aleatorio, el 1.6 % |
| 4 | Función final de simulación, sus pruebas, verificación en el notebook final y en la app, y diapositivas | 28 de 28 pruebas correctas; 49 de 50 prendas en la demostración |

## Entrega 1: aprendizaje no supervisado y recomendador

- **Agrupamiento:** K-Means con 10 grupos sobre 50 componentes de PCA (86.3 % de la varianza), sin usar etiquetas. Pureza 0.558, ARI 0.347 y NMI 0.512 en validación.
- **Recomendador:** devuelve las 5 prendas más parecidas usando distancia coseno. Precision@5 de 0.832 en validación y de 0.821 en prueba, frente a 0.100 del azar.
- **Uso de las etiquetas:** las categorías reales solo se usaron para evaluar, nunca para formar los grupos ni para recomendar.
- **Archivos:** `notebooks/04_no_supervisado.ipynb`, `notebooks/05_aprendizaje_no_supervisado.ipynb`, `notebooks/06_sistema_recomendacion.ipynb`, `src/recomendador_stylebot.py` y `documentacion/APORTE_AGRUPAMIENTO_RECOMENDADOR.md`.
- **Commits:**
  - [6f28b51](https://github.com/krysto9872/StyleBot/commit/6f28b5181a330d98908f9bfb8dd24cfd8b03f9d5): agrega el agrupamiento (10 nov).
  - [c78411b](https://github.com/krysto9872/StyleBot/commit/c78411b479b6b2424b75c0ce6a9077306df40d0e): separa las secciones 5 y 6 (10 nov).

## Entrega 2: inferencia e integración

- **Modelos:** se guardaron y se volvieron a cargar las arquitecturas A, B y C y MobileNetV2, y se midió el tiempo de inferencia por imagen, el tamaño y la exactitud.
- **CNN C final:** 93.2 % de exactitud y F1 macro de 0.932 en validación, 757 imágenes por segundo en lote y 20.1 MB.
- **MobileNetV2:** 91.3 % de exactitud y 105 imágenes por segundo, con lo que es unas 7 veces más lenta.
- **Archivos:** `notebooks/entrega2/03_inferencia_integracion.ipynb`, `src/inferencia_stylebot.py` y `resultados/entrega2/inferencia_*.csv`/`.png`.
- **Commits:**
  - [2dc4ad0](https://github.com/krysto9872/StyleBot/commit/2dc4ad035889519955c1d75ed532e8e13bac0404): agrega el notebook (14 nov).
  - [c44dc9c](https://github.com/krysto9872/StyleBot/commit/c44dc9cc00d49bceb16c6b0fc0fdcc972e891c55): sube el notebook ejecutado (14 nov).
  - [4861c88](https://github.com/krysto9872/StyleBot/commit/4861c8847a827de8e7f4d034a21f6942a53b7136): sube los resultados (14 nov).
  - [2d91111](https://github.com/krysto9872/StyleBot/commit/2d91111ffbf7ee57b9711d0502f73f440c181683): agrega la comparación con MobileNetV2 (16 nov).
  - [c7c8cb0](https://github.com/krysto9872/StyleBot/commit/c7c8cb07e19b80c6c2b58363f52785deb7784f4d), [92c9306](https://github.com/krysto9872/StyleBot/commit/92c93065c6c887230fc9dac62c26fe3162a6ea82) y [ebe4f0b](https://github.com/krysto9872/StyleBot/commit/ebe4f0b09c3e578719c8a65146cca97dc1c9a923): reorganización solicitada por el líder (18 nov).

## Entrega 3: simulación y aprendizaje por refuerzo

- **Entorno:** almacén de 8×8 en Gymnasium con recepción, obstáculos y 10 estantes. Tiene 1,408 estados y 6 acciones, y usa las recompensas del protocolo.
- **Agentes:** Q-Learning y Dyna-Q con dos configuraciones; en Dyna-Q se probaron 10 y 30 pasos de planeación. La selección se hizo solo con episodios de validación.
- **Evaluación en las semillas 1000–1049:**

  | Agente | Prendas bien colocadas | Recompensa promedio | Pasos por prenda |
  |---|---|---|---|
  | Dyna-Q | 93.6 % | −27.8 | 15.7 |
  | Q-Learning | 92.4 % | −40.5 | 18.1 |
  | Aleatorio | 1.6 % | −454.2 | — |

- **Velocidad de aprendizaje:** Dyna-Q necesitó 3,000 episodios y Q-Learning, 15,000.
- **Demostración con la CNN (50 prendas):** los dos agentes colocaron 49 de 50. Hubo 1 fallo de la CNN y ningún fallo del agente.
- **Archivos:** `src/entrega3/entorno_almacen.py`, `src/entrega3/agentes_rl.py`, `notebooks/entrega3/01_qlearning_dynaq.ipynb`, `modelos/entrega3/q_table_qlearning.npz`, `modelos/entrega3/q_table_dynaq.npz` y `resultados/entrega3/qlearning_dynaq_*`.
- **Commits:**
  - [be71caf](https://github.com/krysto9872/StyleBot/commit/be71caf111f0f5ae03040f7052768756bb8345d6): agrega el entorno (19 nov).
  - [a8669cb](https://github.com/krysto9872/StyleBot/commit/a8669cb99a2a2ababa14a79a4ebfa38a3988e917): agrega los agentes, las tablas Q y los resultados (24 nov).

## Entrega 4: simulación final

- **Función final:** `simular_acomodo(categoria, agente, semilla)` carga las tablas Q en modo de solo lectura, sin reentrenar, y devuelve el recorrido, las acciones, los pasos, la recompensa, si hubo éxito y el tipo de fallo.
- **Pruebas:** 28 de 28 correctas. Cubren las 10 categorías con ambos agentes, un error de la CNN, un estante lleno, la demostración de 50 prendas y la comprobación de que las tablas Q no cambian.
- **Verificación:** la función funciona en `E4_StyleBot.ipynb` con Q-Learning y Dyna-Q, y en `app/app.py` corrió 300 veces sin errores.
- **Presentación:** tres diapositivas sobre el MDP, la comparación entre Q-Learning y Dyna-Q y los resultados, con su explicación en las notas del orador.
- **Archivos:** `src/entrega4/simulacion_final.py`, `resultados/entrega4/pruebas_simulacion.csv` y `documentacion/entrega4/VERIFICACION_SIMULACION_E4.md`.
- **Commits:**
  - [0293a8c](https://github.com/krysto9872/StyleBot/commit/0293a8c3f0cffc6d820cac1c84dff21cd5a9321a): agrega la función de simulación (27 nov).
  - [b0da35b](https://github.com/krysto9872/StyleBot/commit/b0da35baafa5d22a144c5d74095fb04556c3b305): agrega las pruebas (27 nov).
  - [848a4aa](https://github.com/krysto9872/StyleBot/commit/848a4aab18e74c525d53b02d80358a1f090ae124): agrega la verificación en E4 y en la app (28 nov).

## Aprendizajes

- Separar entrenamiento, validación y prueba evita escoger modelos con los datos con que se evalúan.
- Un modelo del entorno, como el de Dyna-Q, reduce mucho la experiencia real que se necesita para aprender.
- Registrar los fallos por separado permite distinguir los errores de la CNN de los errores del agente.

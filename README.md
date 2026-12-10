# CEIA_TP_IAE

Trabajo práctico de Inteligencia Artificial Embebida

## Integrantes

* Tomás Abraham
* Francisco Valentín Meaca
* Mariano Marchetta

## Tema

Compresión de modelo ResNet-56 entrenado para clasificar imágenes CIFAR-100.
Debe poder correr en un ESP32-S3.

## Modelo de entrega

El modelo elegido para la entrega es **`student_compacto_reforzado`**, un clasificador de 100 clases para CIFAR-100. Parte de la arquitectura del estudiante factorizado anterior, que obtuvo **55,45 % de accuracy int8**. La versión reforzada agrega un bloque residual de 40 canales a resolución 8×8 y amplía de 80 a 96 canales la última capa antes del clasificador.

En la corrida de Colab se exportó el checkpoint de la **época 235**, con **58,80 % de accuracy float** y **56,62 % de accuracy int8** en validación.

| Evaluación oficial en CPU | Accuracy float | Accuracy int8 | Tamaño `.espdl` | Pico de activaciones | MACs | Score | Nivel |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `student_compacto_reforzado` | 58,20 % | 55,86 % | 61,5 KiB | 16 KiB | 1.813.760 | 0,0396 | Oro |

El evaluador midió la accuracy sobre las 10.000 imágenes de test. El resultado queda por debajo del 63 % de accuracy int8 que exige la competencia. [Métricas oficiales](src/resultados/compacto/v2/student_compacto_reforzado.json)

## Datos y entrenamiento

El notebook entrena el estudiante desde una inicialización nueva. Usa como profesor la ResNet-56 entregada por la cátedra, guardada en `src/baseline_resnet56.pth`. La destilación desacoplada (DKD) transfiere información del profesor sobre la clase correcta y sobre el resto de las clases durante el entrenamiento. [Checkpoint base](src/baseline_resnet56.pth) · [Paper de DKD](https://arxiv.org/abs/2203.08679)

`datos.py` carga CIFAR-100 y fija la normalización y la partición de 45.000 imágenes de entrenamiento y 5.000 de validación. Se entrena durante 240 épocas en Colab y se exporta el checkpoint con mayor accuracy float de validación. La validación int8 usa 512 imágenes para calibrar y las otras 4.488 para medir. La evaluación oficial se corre en CPU con las 10.000 imágenes de test. [Datos](src/datos.py) · [Evaluador](src/evaluar.py) · [Enunciado](ENUNCIADO.md)

## Reproducción y resultados

El notebook contiene la configuración, el entrenamiento, la exportación ONNX y los comandos de evaluación. Descarga el código base desde la revisión `bdd4d4e` y guarda los checkpoints en Drive para reanudar la ejecución. [Notebook del modelo reforzado](src/notebooks/6-compacto-reforzado.ipynb)

Los archivos de este modelo se guardan en `src/resultados/compacto/v2/` con el nombre base `student_compacto_reforzado`.

| Extensión | Procedencia y contenido |
| --- | --- |
| `.onnx` | El notebook exporta el modelo float elegido. Es el archivo de entrega. |
| `.pth` | El notebook guarda la configuración y los pesos de PyTorch de ese mismo checkpoint. |
| `.log.json` | El notebook registra la receta, la revisión del código y las métricas de validación. |
| `.json` | `evaluar.py` genera el informe oficial en CPU con accuracy, tamaño, activaciones y MACs. |

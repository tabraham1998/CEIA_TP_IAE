# CEIA_TP_IAE

Trabajo práctico de Inteligencia Artificial Embebida

## Integrantes

* Tomás Abraham
* Francisco Valentín Meaca
* Mariano Marchetta

## Tema

Compresión de modelo ResNet-56 entrenado para clasificar imágenes CIFAR-100.
Debe poder correr en un ESP32-S3.

## Modelos de entrega

La entrega del equipo incluye **Bronce, Student Plata Pruned 10ch y Oro**. Los tres resultados corresponden a la evaluación oficial en CPU sobre las 10.000 imágenes de test de CIFAR-100.

| Modelo ONNX | Accuracy int8 | Tamaño `.espdl` | Pico de activaciones | MACs | Score | Niveles que cumple | Métricas |
| --- | ---: | ---: | ---: | ---: | ---: | --- | --- |
| [Bronce](src/resultados/student_bronce.onnx) | 66,66 % | 147,5 KiB | 24 KiB | 17.690.112 | 0,1480 | Bronce | [JSON](src/resultados/student_bronce.json) |
| [Student plata pruned 10 ch](src/notebooks/salidas_pruning/student_plata_pruned_10pct.onnx) | 63,04 % | 100,6 KiB | 15 KiB | 7.28 M | 0,0933 | Bronce y Plata | [JSON](src/resultados/plata/v2/student_plata.json) |
| [Oro](src/resultados/oro/v2/student_oro.onnx) | 55,86 % | 61,5 KiB | 16 KiB | 1.813.760 | 0,0396 | Oro | [JSON](src/resultados/oro/v2/student_oro.json) |

**Student plata pruned 10 ch** tiene el menor score entre los modelos habilitados para la competencia. Para participar hay que cumplir la fila de Bronce, que exige al menos 63 % de accuracy int8. [Enunciado](ENUNCIADO.md)

### Experimento 1: ResNet-56 de ancho reducido

En el [notebook `2-resnet56_w6`](src/notebooks/2-resnet56_w6.ipynb) se redujeron los anchos de la ResNet-56 de `(16, 32, 64)` a `(6, 12, 24)` y se entrenó durante 200 épocas. La accuracy final de validación fue **62,56 %**. En la evaluación del ONNX sobre test obtuvo **61,59 % float** y **60,43 % int8**.

| Pesos `.espdl` | Pico de activaciones | MACs | Accuracy float | Accuracy int8 | Score | Niveles |
| ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 225,2 KB | 18 KB | 17,79 M | 61,59 % | 60,43 % | 0,1894 | Ninguno |

La reducción de canales mantuvo los MACs y las activaciones dentro del límite de Bronce, pero el archivo de pesos superó el máximo de 160 KiB y la accuracy int8 quedó por debajo del 63 % requerido. Por eso el experimento no alcanza Bronce y se descartó como candidato de entrega.

## Datos y entrenamiento

`datos.py` carga CIFAR-100 y fija la normalización y la partición de 45.000 imágenes de entrenamiento y 5.000 de validación. Los tres estudiantes se entrenaron por destilación desde el checkpoint ResNet-56 provisto por la cátedra. [Datos](src/datos.py) · [Checkpoint base](src/baseline_resnet56.pth)

- **Bronce.** La arquitectura y la receta de entrenamiento están documentadas en su notebook. El checkpoint y el log quedan en `src/resultados/`. [Notebook de Bronce](src/notebooks/3-student.ipynb) · [Log de Bronce](src/resultados/student_bronce.log.json)
- **Plata v2.** Agrega un bloque residual a resolución 16×16 respecto de Plata v1. La primera versión obtuvo 61,01 % de accuracy int8 y queda como referencia del experimento. La configuración `student_plata` está registrada en `modelos.py`. [Notebook de Plata](src/notebooks/4-candidato-plata.ipynb) · [Log de Plata v2](src/resultados/plata/v2/student_plata.log.json) · [Métricas de Plata v1](src/resultados/plata/v1/student_plata_eval_final.json)
### Oro

El estudiante toma como referencia la arquitectura factorizada anterior, que obtuvo 55,45 % de accuracy int8. Agrega un bloque residual de 40 canales a resolución 8×8 y amplía de 80 a 96 canales la última capa antes del clasificador. Se entrena desde una inicialización nueva con destilación desacoplada, que transfiere información de la clase correcta y de las alternativas. [Paper de DKD](https://arxiv.org/abs/2203.08679)

La corrida de Colab de 240 épocas exportó el checkpoint de la **época 235**, con **58,80 % de accuracy float** y **56,62 % de accuracy int8** en validación. La cuantización de validación usa 512 imágenes para calibrar y las otras 4.488 para medir. El notebook conserva la corrida registrada con el nombre `student_compacto_reforzado` y genera los archivos de entrega con el nombre `student_oro`. [Notebook de Oro](src/notebooks/6-candidato-oro.ipynb) · [Log de Oro](src/resultados/oro/v2/student_oro.log.json)

### Experimentos de poda de Plata

El notebook parte de **Plata v2** (63,12 % de accuracy int8, 7,34 M MACs y score 0,0954) y explora poda estructurada para reducir parámetros y operaciones sin perder el umbral de Bronce. Primero inspecciona la importancia L1 de los filtros convolucionales y las dependencias entre capas; luego carga el checkpoint de Plata y prueba dos variantes:

1. **Poda del canal 25:** elimina ese canal de la transición de 40 a 80 y ajusta las capas depthwise, pointwise y la normalización asociadas.
2. **Poda del 10 %:** usa Torch-Pruning y magnitud L1 para retirar 8 de los 80 canales de la capa `features.6.f.0`; comprueba la estructura, hace fine-tuning por hasta 50 épocas y exporta ONNX.
3. **Poda del 20%**: luego de obtener un buen resultado con la poda del 10% se intentó seguir podando el modelo pero al tener ya una accuracy de 63,04% las pruebas subsiguientes hicieron que siempre se pierda precisión, dejando al modelo por fuera de lo que se considera como un modelo de bronce. Las pruebas se dejan en el repositorio.


El notebook evalúa los modelos exportados con el evaluador del proyecto y compara tamaño, memoria pico, MACs, accuracy int8 y score. Los resultados informados por el notebook son:

| Variante | Pesos | Pico de activaciones | MACs | Accuracy int8 | Score |
| --- | ---: | ---: | ---: | ---: | ---: |
| Plata v2 (base) | 104,2 KB | 15 KB | 7,34 M | 63,12 % | 0,0954 |
| Poda manual, canal 25 | 103,8 KB | 15 KB | 7,33 M | 63,50 % | 0,0955 |
| Poda estructurada, 8 canales (10 %) | 100,6 KB | 15,0 KB | 7,28 M | 63,04 % | 0,0933 |
| Poda estructurada, 16 canales (20 %) | 97,5 KB | 15,0 KB | 7,15 M | 62,38 % | 0,0911 |

La poda del 10 % reduce ligeramente el tamaño y los MACs, mejora el score informado y conserva el umbral de Bronce (63 % de accuracy int8). La poda del 20 % reduce aún más los parámetros y los MACs, pero obtiene **62,38 % de accuracy int8**, por debajo del mínimo de Bronce; por eso no compite en esa categoría. Su score de 0,0911 no compensa el incumplimiento del requisito de accuracy. La variante del canal 25 supera el umbral de accuracy, aunque su score informado es levemente mayor que el del baseline. Los archivos generados por el experimento —checkpoints, ONNX, reportes JSON y binarios ESP-DL— están en [`src/notebooks/salidas_pruning/`](src/notebooks/salidas_pruning/). [Notebook de poda](src/notebooks/5-experimentos-poda.ipynb)

### Resultados de los notebooks 8, 9 y 10

Los notebooks 8, 9 y 10 evaúan sus modelos ONNX sobre el conjunto de test de CIFAR-100 (10.000 imágenes). En estas pruebas se crearon arquitecturas menos densas, logrando bajar notablemente el score, pero sin poder alcanzar la accuracy mínima que requiere el nivel de bronce. Se deja constancia de los resultados en el repositorio.

| Notebook | Accuracy float | Accuracy int8 | Pesos `.espdl` | Pico de activaciones | MACs | Score | Resultado |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| [8-nuevo-candidato](src/notebooks/8-nuevo-candidato.ipynb) | 61,63 % | 60,50 % | 96,7 KB | 18 KB | 7,40 M | 0,0804 | No alcanza Bronce |
| [9-nuevo-candidato](src/notebooks/9-nuevo-candidato.ipynb) | 61,48 % | 60,55 % | 70,12 KB | 15 KB | 5,59 M | 0,0689 | No alcanza Bronce |
| [10-nuevo-candidato](src/notebooks/10-nuevo-candidato.ipynb) | 62.34% | 61.68% | 70,12 KB | 20 KB | 9.08 M | 0.0830 | No alcanza Bronce |

Los modelos 8, 9 y 10 quedan por debajo del umbral de Bronce (63 % de accuracy int8), aunque el 9 reduce el tamaño, las activaciones y los MACs frente al 8 y al 10. 

## Organización

| Directorio | Contenido |
| --- | --- |
| `src/` | Código base de la cátedra, arquitectura de los estudiantes y evaluador oficial. |
| `src/notebooks/` | Arquitecturas, entrenamiento, exportación y evaluación de los modelos. |
| `src/experimentos/` | Exportaciones de pruebas intermedias. |
| `src/resultados/` | Artefactos de Bronce en la raíz, de Plata en `plata/v2/` y de Oro en `oro/v2/`. |
| `src/notebooks/salidas_pruning/` | Checkpoints, modelos ONNX, reportes del evaluador y binarios ESP-DL de las variantes podadas de Plata. |

Cada entrega incluye el ONNX float, el checkpoint `.pth`, el log `.log.json` y el JSON de evaluación. El evaluador recibe el ONNX y genera el `.espdl` int8 para ESP32-S3. [Evaluador](src/evaluar.py)

Con el entorno Python del proyecto activo, la evaluación de Oro se ejecuta desde `src/` en PowerShell.

```powershell
$env:PYTHONHASHSEED = '0'
python -u evaluar.py resultados/oro/v2/student_oro.onnx --device cpu --verbose --json resultados/oro/v2/student_oro.json
```

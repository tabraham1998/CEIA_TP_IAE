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

La entrega del equipo incluye **Bronce, Plata v2 y Oro**. Los tres resultados corresponden a la evaluación oficial en CPU sobre las 10.000 imágenes de test de CIFAR-100.

| Modelo ONNX | Accuracy int8 | Tamaño `.espdl` | Pico de activaciones | MACs | Score | Niveles que cumple | Métricas |
| --- | ---: | ---: | ---: | ---: | ---: | --- | --- |
| [Bronce](src/resultados/student_bronce.onnx) | 66,66 % | 147,5 KiB | 24 KiB | 17.690.112 | 0,1480 | Bronce | [JSON](src/resultados/student_bronce.json) |
| [Plata v2](src/resultados/plata/v2/student_plata.onnx) | 63,12 % | 125,6 KiB | 15 KiB | 7.338.880 | 0,0954 | Bronce y Plata | [JSON](src/resultados/plata/v2/student_plata.json) |
| [Oro](src/resultados/oro/v2/student_oro.onnx) | 55,86 % | 61,5 KiB | 16 KiB | 1.813.760 | 0,0396 | Oro | [JSON](src/resultados/oro/v2/student_oro.json) |

**Plata v2** tiene el menor score entre los modelos habilitados para la competencia. Para participar hay que cumplir la fila de Bronce, que exige al menos 63 % de accuracy int8. [Enunciado](ENUNCIADO.md)

## Datos y entrenamiento

`datos.py` carga CIFAR-100 y fija la normalización y la partición de 45.000 imágenes de entrenamiento y 5.000 de validación. Los tres estudiantes se entrenaron por destilación desde el checkpoint ResNet-56 provisto por la cátedra. [Datos](src/datos.py) · [Checkpoint base](src/baseline_resnet56.pth)

- **Bronce.** La arquitectura y la receta de entrenamiento están documentadas en su notebook. El checkpoint y el log quedan en `src/resultados/`. [Notebook de Bronce](src/notebooks/3-student.ipynb) · [Log de Bronce](src/resultados/student_bronce.log.json)
- **Plata v2.** Agrega un bloque residual a resolución 16×16 respecto de Plata v1. La primera versión obtuvo 61,01 % de accuracy int8 y queda como referencia del experimento. La configuración `student_plata` está registrada en `modelos.py`. [Notebook de Plata](src/notebooks/4-candidato-plata.ipynb) · [Log de Plata v2](src/resultados/plata/v2/student_plata.log.json) · [Métricas de Plata v1](src/resultados/plata/v1/student_plata_eval_final.json)

### Oro

El estudiante toma como referencia la arquitectura factorizada anterior, que obtuvo 55,45 % de accuracy int8. Agrega un bloque residual de 40 canales a resolución 8×8 y amplía de 80 a 96 canales la última capa antes del clasificador. Se entrena desde una inicialización nueva con destilación desacoplada, que transfiere información de la clase correcta y de las alternativas. [Paper de DKD](https://arxiv.org/abs/2203.08679)

La corrida de Colab de 240 épocas exportó el checkpoint de la **época 235**, con **58,80 % de accuracy float** y **56,62 % de accuracy int8** en validación. La cuantización de validación usa 512 imágenes para calibrar y las otras 4.488 para medir. El notebook conserva la corrida registrada con el nombre `student_compacto_reforzado` y genera los archivos de entrega con el nombre `student_oro`. [Notebook de Oro](src/notebooks/6-candidato-oro.ipynb) · [Log de Oro](src/resultados/oro/v2/student_oro.log.json)

## Organización

| Directorio | Contenido |
| --- | --- |
| `src/` | Código base de la cátedra, arquitectura de los estudiantes y evaluador oficial. |
| `src/notebooks/` | Arquitecturas, entrenamiento, exportación y evaluación de los modelos. |
| `src/experimentos/` | Exportaciones de pruebas intermedias. |
| `src/resultados/` | Artefactos de Bronce en la raíz, de Plata en `plata/v2/` y de Oro en `oro/v2/`. |

Cada entrega incluye el ONNX float, el checkpoint `.pth`, el log `.log.json` y el JSON de evaluación. El evaluador recibe el ONNX y genera el `.espdl` int8 para ESP32-S3. [Evaluador](src/evaluar.py)

Con el entorno Python del proyecto activo, la evaluación de Oro se ejecuta desde `src/` en PowerShell.

```powershell
$env:PYTHONHASHSEED = '0'
python -u evaluar.py resultados/oro/v2/student_oro.onnx --device cpu --verbose --json resultados/oro/v2/student_oro.json
```

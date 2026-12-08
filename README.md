# CEIA_TP_IAE

Trabajo práctico de Inteligencia Artificial Embebida

## Integrantes

* Tomás Abraham
* Francisco Valentín Meaca
* Mariano Marchetta

## Tema

Compresión de modelo ResNet-56 entrenado para clasificar imágenes CIFAR-100.
Debe poder correr en un ESP32-S3.

## Modelos Bronce y Plata

Se probaron arquitecturas compactas para CIFAR-100 y se entrenaron con
knowledge distillation (KD) usando `baseline_resnet56` como teacher. El modelo
Plata agrega un bloque residual en la etapa de 16×16 para ganar capacidad sin
superar los límites de cómputo y memoria.

| Modelo | Accuracy int8 | Score (menor es mejor) | Pesos `.espdl` | Pico de activaciones | MACs | Resultado |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| Bronce (`student_bronce`) | 66,66 % | 0,1480 | 147,5 KB | 24 KB | 17,69 M | Cumple Bronce |
| Plata v2 (`student_plata`) | 63,12 % | 0,0954 | 125,6 KB | 15 KB | 7,34 M | Cumple Plata y Bronce |

### Dónde están los archivos

- **Bronce:** modelo ONNX en `src/resultados/student_bronce.onnx`; checkpoint de
  PyTorch en `src/resultados/student_bronce.pth`; registro del entrenamiento en
  `src/resultados/student_bronce.log.json`.
- **Plata v2 (modelo recomendado):** ONNX, checkpoint, registro y artefactos de
  evaluación en `src/resultados/plata/v2/`. El ONNX para entregar es
  `src/resultados/plata/v2/student_plata.onnx`; el `.espdl` cuantizado está en
  `src/resultados/plata/v2/student_plata.espdl`.
- **Plata v1:** `src/resultados/plata/v1/`. Esta primera versión quedó en 61,01 %
  int8 y no alcanzó el mínimo; se conserva como referencia del experimento.

La configuración reproducible de la arquitectura Plata está registrada como
`student_plata` en `src/modelos.py`. Las pruebas y el proceso de entrenamiento
están documentados en `src/notebooks/4-candidato-plata.ipynb`.

## Organización

Los scripts proporcionados por la cátedra de encuentran en el directorio /src

Además genero dentro de src los subdirectorios: notebooks, experimentos y resultados.

| Directorio | Contenido | 
| --- | --- |
| `src/`	| Código y archivos originales de la cátedra.|
|`notebooks/` | Notebooks para experimentar, analizar y visualizar.|
|`experimentos/`| Código propio para nuevas arquitecturas y técnicas de compresión.|
|`resultados/` | Métricas, registros y resultados de cada prueba.|

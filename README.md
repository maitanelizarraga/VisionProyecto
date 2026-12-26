# Clasificación de hojas de árboles mediante visión por computador

Proyecto Fundamentos de la Visión por Computador (curso 2026-2027).
Maitane Lizarraga Lopez.

Clasifica hojas con técnicas clásicas: segmentación con Otsu y morfología, un vector de
65 características (geometría, brillo y contraste, bordes, ORB, momentos de Hu e
histogramas de color) y clasificadores KNN, PCA + KNN y SVM.

| Experimento | Qué distingue |
|---|---|
| E1 | Aesculus, Amelanchier y Chamaecyparis |
| E2 | Amelanchier, Betula y Salix |
| E3 | Chamaecyparis pisifera y Chamaecyparis thyoides |

## Requisitos

Python 3 y estas librerías:

```bash
pip install opencv-python numpy scikit-learn matplotlib
```

## Datos

Se usa un subconjunto (714 imágenes, 5 géneros y 18 especies) del
[Leafsnap Dataset de Kaggle](https://www.kaggle.com/datasets/xhlulu/leafsnap-dataset).

Las imágenes deben estar en una carpeta `dataset`, junto al código, organizadas por
género y especie:

```
dataset/
├── aesculus/
│   └── <especie>/*.jpg
├── amelanchier/
├── betula/
├── chamaecyparis/
│   ├── chamaecyparis_pisifera/*.jpg
│   └── chamaecyparis_thyoides/*.jpg
└── salix/
```

Solo se leen archivos con extensión `.jpg`.

## Ejecución

Los comandos se lanzan desde la carpeta del proyecto.

### Experimentos principales

```bash
python main.py
```

Ejecuta E1, E2 y E3, sin y con aumento de datos. Muestra las tablas por consola y las
figuras en ventanas: hay que cerrar cada ventana para que el programa continúe.

### Validación adicional

```bash
python validacion.py
```

Imprime por consola, para cada experimento:

- Validación cruzada de 5 particiones por bloques de 10 archivos consecutivos, sin
  aumento, con aumento y con la rotación corregida.
- Prueba de control del fondo (3-NN con el color de las esquinas).
- Recuento de máscaras de segmentación sospechosas.

## Archivos

| Archivo | Contenido |
|---|---|
| `main.py` | Punto de entrada de los experimentos |
| `clasificadores.py` | Selección de modelo, evaluación y gráficas |
| `caracteristicas.py` | Extracción del vector de 65 características |
| `segmentacion.py` | Separación de la hoja y el fondo |
| `dataset_loader.py` | Carga de imágenes y aumento de datos |
| `validacion.py` | Validación adicional y control del fondo |

## Limitaciones

- El fondo y la iluminación están correlacionados con la clase, así que los aciertos
  altos no demuestran que se esté clasificando solo por la hoja.
- La segmentación falla con sombras marcadas, sobre todo en *C. pisifera*.
- La rotación del aumento original descentra la hoja; la versión corregida solo se usa
  en `validacion.py`.
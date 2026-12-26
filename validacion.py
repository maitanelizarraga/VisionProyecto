import os
import cv2 as cv
import numpy as np
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score

from dataset_loader import cargar_dataset, cargar_imagen, aumentar_datos_train
from caracteristicas import extraer_caracteristicas
from segmentacion import segmentar_hoja
from clasificadores import normalizar_zscore, crear_modelo


TAM_BLOQUE = 10      #archivos consecutivos de una especie que van siempre juntos
TAM_ESQUINA = 24     #lado de los cuadrados de las esquinas
N_PARTICIONES = 5

#nombre, clases, usar_subtipos y modelos a comprobar en cada experimento
EXPERIMENTOS = [
    ("E1", ["aesculus", "amelanchier", "chamaecyparis"], False, ["KNN k=1", "SVM LINEAR"]),
    ("E2", ["amelanchier", "betula", "salix"], False, ["KNN k=1", "SVM RBF"]),
    ("E3", ["chamaecyparis"], True, ["KNN k=1", "SVM LINEAR"]),
]

VARIANTES = ["Sin aumento", "Aumento", "Rotación corregida"]


#==============================================
#ROTACIÓN CORREGIDA
#==============================================

'''
Igual que affineTransformation, pero la traslación se SUMA a la compensación
del giro (la hoja queda centrada) y los huecos se rellenan con el borde.
'''
def rotacion_centrada(img, rot_angle, tras_x=0, tras_y=0):
    rows, cols = img.shape[:2]
    M = cv.getRotationMatrix2D(((cols - 1) / 2.0, (rows - 1) / 2.0), rot_angle, 1)
    M[0, 2] += tras_x
    M[1, 2] += tras_y
    return cv.warpAffine(img, M, (cols, rows), borderMode=cv.BORDER_REPLICATE)


#mismas 14 imágenes que el aumento original, cambiando solo las 4 rotaciones
def aumentar_corregido(img, originales):
    corregidas = list(originales)
    corregidas[1] = rotacion_centrada(img, 45.0)
    corregidas[2] = rotacion_centrada(img, -45.0)
    corregidas[3] = rotacion_centrada(img, 15.0, 20, 0)
    corregidas[4] = rotacion_centrada(img, -15.0, -20, 10)
    return corregidas


#==============================================
#DATOS DE CADA IMAGEN
#==============================================

_CACHE = {}


#vectores de las 3 variantes, color de las esquinas y revisión de la máscara
def procesar_imagen(ruta):
    if ruta not in _CACHE:
        img = cargar_imagen(ruta)
        if img is None:
            raise SystemExit(f"[ERROR] Revisa la imagen: {ruta}")

        aumento = aumentar_datos_train(img)
        corregido = aumentar_corregido(img, aumento)
        vec_aumento = [extraer_caracteristicas(im)[0] for im in aumento]
        vec_corregido = [extraer_caracteristicas(im)[0] for im in corregido]

        img_res, _, mascara, _ = segmentar_hoja(img)

        #color medio (B, G, R) de cada esquina = 12 valores
        t = TAM_ESQUINA
        cuadrados = [img_res[:t, :t], img_res[:t, -t:], img_res[-t:, :t], img_res[-t:, -t:]]
        color = np.concatenate([c.reshape(-1, 3).mean(axis=0) for c in cuadrados])

        #sospechosa: alguna esquina es "hoja" o la máscara ocupa más del 60 %
        esquinas = [mascara[0, 0], mascara[0, -1], mascara[-1, 0], mascara[-1, -1]]
        sospechosa = max(esquinas) > 0 or np.mean(mascara > 0) > 0.60

        _CACHE[ruta] = {
            "Sin aumento": [vec_aumento[0]],
            "Aumento": vec_aumento,
            "Rotación corregida": vec_corregido,
            "esquinas": color,
            "sospechosa": sospechosa,
        }
    return _CACHE[ruta]


#junta los vectores de varias imágenes con sus etiquetas
def construir_matriz(rutas, etiquetas, variante):
    X, y = [], []
    for ruta, etq in zip(rutas, etiquetas):
        v = procesar_imagen(ruta)[variante]
        X.extend(v)
        y.extend([etq] * len(v))
    return np.float32(X), np.array(y)


#un grupo por cada bloque de 10 archivos consecutivos de una especie
def crear_grupos(rutas):
    contador, grupos = {}, []
    for ruta in rutas:
        especie = os.path.dirname(ruta)
        i = contador.get(especie, 0)
        grupos.append(f"{especie}_{i // TAM_BLOQUE}")
        contador[especie] = i + 1
    return np.array(grupos)


#==============================================
#VALIDACIÓN DE CADA EXPERIMENTO
#==============================================

def validar_experimento(nombre, clases_filtro, usar_subtipos, modelos):
    registros = cargar_dataset("dataset", clases_filtro, usar_subtipos)
    if len(registros) == 0:
        print(f"[AVISO] {nombre}: no se encontraron imágenes.")
        return

    rutas = np.array([r for r, _ in registros])
    etiquetas = np.array([e for _, e in registros])
    clases, conteo = np.unique(etiquetas, return_counts=True)

    print("\n" + "=" * 75)
    print(f" {nombre}: {len(rutas)} imágenes, {len(clases)} clases")
    print("=" * 75)

    cv_k = StratifiedGroupKFold(n_splits=N_PARTICIONES, shuffle=True, random_state=42)
    particiones = list(cv_k.split(rutas, etiquetas, crear_grupos(rutas)))

    accs = {(m, v): [] for m in modelos for v in VARIANTES}
    accs_esquinas = []

    for idx_tr, idx_val in particiones:
        #la validación siempre va con las imágenes originales
        for variante in VARIANTES:
            X_tr, y_tr = construir_matriz(rutas[idx_tr], etiquetas[idx_tr], variante)
            X_val, y_val = construir_matriz(rutas[idx_val], etiquetas[idx_val], "Sin aumento")
            X_tr, X_val = normalizar_zscore(X_tr, X_val)
            for m in modelos:
                preds = crear_modelo(m).fit(X_tr, y_tr).predict(X_val)
                accs[(m, variante)].append(accuracy_score(y_val, preds) * 100)

        #prueba de control: 3-NN que solo ve el color de las esquinas
        E_tr = np.array([procesar_imagen(r)["esquinas"] for r in rutas[idx_tr]])
        E_val = np.array([procesar_imagen(r)["esquinas"] for r in rutas[idx_val]])
        E_tr, E_val = normalizar_zscore(E_tr, E_val)
        knn = KNeighborsClassifier(n_neighbors=3).fit(E_tr, etiquetas[idx_tr])
        accs_esquinas.append(accuracy_score(etiquetas[idx_val], knn.predict(E_val)) * 100)

    print(f"{'Modelo':<12}" + "".join(f"{v:>21}" for v in VARIANTES))
    for m in modelos:
        fila = "".join(
            f"{np.mean(accs[(m, v)]):>13.1f} ± {np.std(accs[(m, v)]):>4.1f}" + " " for v in VARIANTES
        )
        print(f"{m:<12}{fila}")

    print(f"\nSolo esquinas (3-NN): {np.mean(accs_esquinas):.1f} ± {np.std(accs_esquinas):.1f} %")
    print(f"Clase mayoritaria:    {conteo.max() / len(rutas) * 100:.1f} %")

    #máscaras sospechosas contadas por clase
    print("Máscaras sospechosas:")
    for clase, total in zip(clases, conteo):
        n = sum(procesar_imagen(r)["sospechosa"] for r in rutas[etiquetas == clase])
        print(f"  - {clase}: {n}/{total}")


def main():
    np.random.seed(0)  #para que el ruido gaussiano sea siempre el mismo
    for experimento in EXPERIMENTOS:
        validar_experimento(*experimento)


if __name__ == "__main__":
    main()
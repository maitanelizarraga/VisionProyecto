import cv2 as cv
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.decomposition import PCA
from sklearn.pipeline import make_pipeline
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, confusion_matrix

from dataset_loader import (
    cargar_dataset, cargar_imagen, aumentar_datos_train, mostrar_ejemplos_aumento
)
from caracteristicas import extraer_caracteristicas
from segmentacion import segmentar_hoja


#guarda los resultados de los 3 experimentos para sacar el resumen al final
RESUMEN_GLOBAL = []


#números en misma escala con train
def normalizar_zscore(X_train, X_test):
    media = np.mean(X_train, axis=0)
    std = np.std(X_train, axis=0) + 1e-8
    return (X_train - media) / std, (X_test - media) / std


# KNN (clasifica mirando las 1, 3 o 5 fotos más parecidas) y se queda el mejor
def evaluar_knn(X_train, y_train, X_test, y_test):
    mejor_acc, mejor_k, mejores_preds, accs = -1.0, 1, None, {}
    for k in [1, 3, 5]:
        if k > len(X_train):
            continue
        knn = KNeighborsClassifier(n_neighbors=k).fit(X_train, y_train)
        preds = knn.predict(X_test)
        acc = accuracy_score(y_test, preds) * 100
        accs[f"KNN k={k}"] = acc
        if acc > mejor_acc:
            mejor_acc, mejor_k, mejores_preds = acc, k, preds
    return f"KNN (k={mejor_k})", mejor_acc, mejores_preds, accs


#como KNN, pero comprime los datos con PCA para quedarse con lo importante
def evaluar_pca_knn(X_train, y_train, X_test, y_test):
    mejor_acc, mejor_comp, mejores_preds, accs = -1.0, None, None, {}
    for comp in [5, 10, 20]:
        if comp > min(X_train.shape[0] - 1, X_train.shape[1]):
            continue
        pca = PCA(n_components=comp, whiten=True)
        knn = KNeighborsClassifier(n_neighbors=1).fit(pca.fit_transform(X_train), y_train)
        preds = knn.predict(pca.transform(X_test))
        acc = accuracy_score(y_test, preds) * 100
        accs[f"PCA({comp})+KNN"] = acc
        if acc > mejor_acc:
            mejor_acc, mejor_comp, mejores_preds = acc, comp, preds
    return f"PCA ({mejor_comp}) + KNN", mejor_acc, mejores_preds, accs


#SVM (frontera para separar tipos) con 3 formas
def evaluar_svm(X_train, y_train, X_test, y_test):
    mejor_acc, mejor_kernel, mejores_preds, accs = -1.0, "", None, {}
    for nombre, kernel in {"LINEAR": "linear", "RBF": "rbf", "POLY": "poly"}.items():
        svm = SVC(kernel=kernel, C=1.0, gamma=0.05, degree=3).fit(X_train, y_train)
        preds = svm.predict(X_test)
        acc = accuracy_score(y_test, preds) * 100
        accs[f"SVM {nombre}"] = acc
        if acc > mejor_acc:
            mejor_acc, mejor_kernel, mejores_preds = acc, nombre, preds
    return f"SVM ({mejor_kernel})", mejor_acc, mejores_preds, accs


_CACHE = {}


#1 foto en números y guarda en memoria
def vectores(ruta, usar_augmentation):
    clave = (ruta, usar_augmentation)
    if clave not in _CACHE:
        img = cargar_imagen(ruta)
        variaciones = aumentar_datos_train(img) if usar_augmentation else [img]
        _CACHE[clave] = [extraer_caracteristicas(im)[0] for im in variaciones]
    return _CACHE[clave]


#números y etiquetas de muchas fotos
def construir_matriz(rutas, etiquetas, usar_augmentation):
    X, y = [], []
    for ruta, etq in zip(rutas, etiquetas):
        v = vectores(ruta, usar_augmentation)
        X.extend(v)
        y.extend([etq] * len(v))
    return np.float32(X), np.array(y, dtype=np.int32)


#modelo vacío a partir de su nombre
def crear_modelo(nombre):
    if nombre.startswith("KNN"):
        return KNeighborsClassifier(n_neighbors=int(nombre.split("=")[1]))
    if nombre.startswith("PCA"):
        comp = int(nombre[4:nombre.index(")")])
        return make_pipeline(PCA(n_components=comp, whiten=True), KNeighborsClassifier(n_neighbors=1))
    return SVC(kernel=nombre.split()[1].lower(), C=1.0, gamma=0.05, degree=3)


#el mejor con 5 simulacros de examen solo con train
def seleccionar_modelo(rutas_train, y_train_raw, usar_augmentation, n_particiones=5):
    cv_k = StratifiedKFold(n_splits=n_particiones, shuffle=True, random_state=42)
    rutas_train = np.array(rutas_train)
    historial = {}
    for idx_tr, idx_val in cv_k.split(rutas_train, y_train_raw):
        X_tr, y_tr = construir_matriz(rutas_train[idx_tr], y_train_raw[idx_tr], usar_augmentation)
        X_val, y_val = construir_matriz(rutas_train[idx_val], y_train_raw[idx_val], False)
        X_tr, X_val = normalizar_zscore(X_tr, X_val)
        for evaluar in (evaluar_knn, evaluar_pca_knn, evaluar_svm):
            for nombre, acc in evaluar(X_tr, y_tr, X_val, y_val)[3].items():
                historial.setdefault(nombre, []).append(acc)
    medias = {n: float(np.mean(a)) for n, a in historial.items()}
    elegido = max(medias, key=medias.get)
    return elegido, medias[elegido]


#entrena con todo el train y mide su nota real en test
def _entrenar_y_evaluar(rutas_train, y_train_raw, X_test, y_test, usar_augmentation):
    elegido, acc_val = seleccionar_modelo(rutas_train, y_train_raw, usar_augmentation)
    print(f"  Elegido por validación: {elegido} ({acc_val:.2f}% en validación)")

    X_train, y_train = construir_matriz(rutas_train, y_train_raw, usar_augmentation)

    X_train, X_test_n = normalizar_zscore(X_train, X_test.copy())
    X_train = np.float32(X_train)
    X_test_n = np.float32(X_test_n)

    r_knn = evaluar_knn(X_train, y_train, X_test_n, y_test)
    r_pca = evaluar_pca_knn(X_train, y_train, X_test_n, y_test)
    r_svm = evaluar_svm(X_train, y_train, X_test_n, y_test)

    accs_flat = {}
    for resultado in (r_knn, r_pca, r_svm):
        accs_flat.update(resultado[3])

    mejores_preds = crear_modelo(elegido).fit(X_train, y_train).predict(X_test_n)
    mejor_modelo, mejor_acc = elegido, accs_flat[elegido]

    return mejor_modelo, mejor_acc, mejores_preds, accs_flat, len(X_train)


#tabla comparando modelos sin aumento vs con aumento de fotos
def mostrar_tabla_comparativa(nombre_exp, sin_aug, con_aug):
    modelos = list(con_aug.keys())
    print("\n" + "=" * 75)
    print(f" TABLA COMPARATIVA: SIN vs CON AUMENTO — {nombre_exp}")
    print("=" * 75)
    print(f"{'Modelo':<18} {'Sin aumento':>14} {'Con aumento':>14} {'Mejora':>10}")
    print("-" * 75)
    for m in modelos:
        s = sin_aug.get(m, 0.0)
        c = con_aug.get(m, 0.0)
        mejora = c - s
        signo = "+" if mejora >= 0 else ""
        print(f"{m:<18} {s:>13.2f}% {c:>13.2f}% {signo}{mejora:>8.2f}%")
    print("-" * 75)
    media_s = np.mean(list(sin_aug.values()))
    media_c = np.mean(list(con_aug.values()))
    print(f"{'MEDIA':<18} {media_s:>13.2f}% {media_c:>13.2f}% {media_c - media_s:>+9.2f}%")
    print("=" * 75)

    fig, ax = plt.subplots(figsize=(10, 1 + 0.4 * len(modelos)))
    ax.axis("off")
    filas = [[m, f"{sin_aug.get(m, 0):.2f}%", f"{con_aug.get(m, 0):.2f}%",
              f"{con_aug.get(m, 0) - sin_aug.get(m, 0):+.2f}%"] for m in modelos]
    filas.append(["MEDIA", f"{media_s:.2f}%", f"{media_c:.2f}%", f"{media_c - media_s:+.2f}%"])
    tabla = ax.table(
        cellText=filas,
        colLabels=["Modelo", "Sin aumento", "Con aumento", "Mejora"],
        loc="center", cellLoc="center",
    )
    tabla.auto_set_font_size(False)
    tabla.set_fontsize(10)
    tabla.scale(1, 1.6)
    plt.title(f"Tabla comparativa: sin vs con aumento\n{nombre_exp}", pad=20)
    plt.tight_layout()
    plt.show()


#ejecuta un experimento completo de principio a fin
def ejecutar_experimento(nombre, clases_filtro=None, usar_subtipos=False):
    print("\n" + "=" * 75)
    print(f" {nombre}")
    print("=" * 75)

    # cargar fotos y asignar un número a cada tipo de hoja
    registros = cargar_dataset("dataset", clases_filtro, usar_subtipos)
    if len(registros) == 0:
        print("[AVISO] No se encontraron imágenes.")
        return

    clases = sorted(list(set(etq for _, etq in registros)))
    mapa = {n: i for i, n in enumerate(clases)}
    conteo = {c: sum(1 for _, e in registros if e == c) for c in clases}
    for c in clases:
        print(f"  - {c}: {conteo[c]} imágenes")

    if len(clases) < 2:
        print("[ERROR] Se necesitan al menos 2 clases/subtipos.")
        return

    rutas = [r for r, _ in registros]
    etiquetas = np.array([mapa[e] for _, e in registros], dtype=np.int32)

    # enseñar visualmente un ejemplo de aumento de datos y segmentación por clase
    ejemplos_vistos = set()
    for ruta, etq in registros:
        if etq in ejemplos_vistos:
            continue
        ejemplos_vistos.add(etq)

        mostrar_ejemplos_aumento(ruta, titulo=f"1. Aumento — clase '{etq}' — {nombre}")

        img_ejemplo = cargar_imagen(ruta)
        if img_ejemplo is not None:
            segmentar_hoja(img_ejemplo, mostrar=True, titulo=f"2. Segmentación — clase '{etq}' — {nombre}")

    # separar 70% de fotos para train 30% test
    rutas_train, rutas_test, y_train_raw, y_test_raw = train_test_split(
        rutas, etiquetas, test_size=0.30, random_state=42, stratify=etiquetas
    )

    X_test, y_test, imgs_vis = [], [], []
    for ruta, etq in zip(rutas_test, y_test_raw):
        img = cargar_imagen(ruta)
        if img is None:
            continue
        vec, img_geom = extraer_caracteristicas(img)
        X_test.append(vec)
        y_test.append(etq)
        imgs_vis.append(img_geom)
    X_test = np.float32(np.array(X_test))
    y_test = np.array(y_test, dtype=np.int32)

    # todo sin aumento y con aumento, mostrar tabla y guardar el resultado
    print("\n--- Evaluación SIN aumento de datos ---")
    mejor_m_s, mejor_acc_s, preds_s, accs_s, n_train_s = _entrenar_y_evaluar(
        rutas_train, y_train_raw, X_test, y_test, usar_augmentation=False
    )
    print(f"  Prueba: {mejor_m_s} -> {mejor_acc_s:.2f}% (train={n_train_s})")

    print("\n--- Evaluación CON aumento de datos (14×) ---")
    mejor_m_c, mejor_acc_c, preds_c, accs_c, n_train_c = _entrenar_y_evaluar(
        rutas_train, y_train_raw, X_test, y_test, usar_augmentation=True
    )
    print(f"  Prueba: {mejor_m_c} -> {mejor_acc_c:.2f}% (train={n_train_c})")

    mostrar_tabla_comparativa(nombre, accs_s, accs_c)

    RESUMEN_GLOBAL.append({
        "nombre": nombre,
        "sin_aug": accs_s,
        "con_aug": accs_c,
        "mejor_s": (mejor_m_s, mejor_acc_s),
        "mejor_c": (mejor_m_c, mejor_acc_c),
        "n_train_s": n_train_s,
        "n_train_c": n_train_c,
        "n_test": len(y_test),
    })

    # gráficas de aciertos, confusiones y fotos donde falló el modelo con aumento
    mejor_modelo, mejor_acc, mejores_preds = mejor_m_c, mejor_acc_c, preds_c
    errores = np.where(mejores_preds != y_test)[0]
    print(f"\n>>> MODELO ELEGIDO (con aumento): {mejor_modelo} con {mejor_acc:.2f}% <<<")
    print(f"Aciertos: {len(y_test) - len(errores)}/{len(y_test)} | Errores: {len(errores)}")

    plt.figure(figsize=(10, 4))
    plt.bar(list(conteo.keys()), list(conteo.values()), color="steelblue")
    plt.title(f"Distribución del dataset — {nombre}")
    plt.ylabel("Nº imágenes")
    plt.xticks(rotation=25)
    for i, (k, v) in enumerate(conteo.items()):
        plt.text(i, v, str(v), ha="center", va="bottom")
    plt.tight_layout()
    plt.show()

    nombres_m = list(accs_c.keys())
    valores = list(accs_c.values())
    colores = ["green" if n == mejor_modelo else "steelblue" for n in nombres_m]
    plt.figure(figsize=(11, 4))
    plt.barh(nombres_m, valores, color=colores)
    plt.axvline(mejor_acc, color="red", linestyle="--", label=f"Elegido = {mejor_acc:.1f}%")
    plt.xlabel("Precisión (%)")
    plt.title(f"Comparativa de modelos (con aumento) — {nombre}")
    plt.legend()
    for i, v in enumerate(valores):
        plt.text(v + 0.5, i, f"{v:.1f}%", va="center")
    plt.tight_layout()
    plt.show()

    cm = confusion_matrix(y_test, mejores_preds)
    plt.figure(figsize=(6, 5))
    plt.imshow(cm, cmap="Blues")
    plt.title(f"Matriz de Confusión (con aumento)\n{nombre}\n({mejor_modelo}: {mejor_acc:.2f}%)")
    plt.colorbar()
    ticks = np.arange(len(clases))
    plt.xticks(ticks, clases, rotation=25)
    plt.yticks(ticks, clases)
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            plt.text(j, i, str(cm[i, j]), ha="center", va="center",
                     color="white" if cm[i, j] > cm.max() / 2 else "black")
    plt.ylabel("Clase Real")
    plt.xlabel("Predicción")
    plt.tight_layout()
    plt.show()

    total_por_clase = cm.sum(axis=1)
    recall = (np.diag(cm) / np.maximum(total_por_clase, 1)) * 100
    plt.figure(figsize=(9, 4))
    plt.bar(clases, recall, color="seagreen")
    plt.axhline(mejor_acc, color="red", linestyle="--", label=f"Media = {mejor_acc:.1f}%")
    plt.ylabel("Recall por clase (%)")
    plt.title(f"Aciertos por clase — {nombre}")
    plt.xticks(rotation=25)
    plt.ylim([0, 105])
    for i, v in enumerate(recall):
        plt.text(i, v + 1, f"{v:.1f}%", ha="center")
    plt.legend()
    plt.tight_layout()
    plt.show()

    cantidad = min(10, len(imgs_vis))
    plt.figure(figsize=(14, 5))
    for i in range(cantidad):
        plt.subplot(2, 5, i + 1)
        plt.imshow(cv.cvtColor(imgs_vis[i], cv.COLOR_BGR2RGB))
        real = clases[y_test[i]]
        pred = clases[mejores_preds[i]]
        color = "green" if real == pred else "red"
        plt.title(f"Real: {real}\nPred: {pred}", color=color, fontsize=9)
        plt.axis("off")
    plt.suptitle(f"{nombre}: verde = acierto, rojo = error")
    plt.tight_layout()
    plt.show()

    if len(errores) > 0:
        n_err = min(10, len(errores))
        plt.figure(figsize=(14, 5))
        for i, idx in enumerate(errores[:n_err]):
            plt.subplot(2, 5, i + 1)
            plt.imshow(cv.cvtColor(imgs_vis[idx], cv.COLOR_BGR2RGB))
            real = clases[y_test[idx]]
            pred = clases[mejores_preds[idx]]
            plt.title(f"Real: {real}\nPred: {pred}", color="red", fontsize=9)
            plt.axis("off")
        plt.suptitle(f"{nombre}: {len(errores)} errores (mostrando {n_err})")
        plt.tight_layout()
        plt.show()


def clasificador_1():
    ejecutar_experimento("CLASIFICADOR 1: Hojas muy diferentes",
                         ["aesculus", "amelanchier", "chamaecyparis"], False)


def clasificador_2():
    ejecutar_experimento("CLASIFICADOR 2: Hojas parecidas",
                         ["amelanchier", "betula", "salix"], False)


def clasificador_3():
    ejecutar_experimento("CLASIFICADOR 3: Subtipos de chamaecyparis",
                         ["chamaecyparis"], True)


def resumen_final():
    if not RESUMEN_GLOBAL:
        print("[AVISO] No hay experimentos ejecutados.")
        return

    print("\n" + "=" * 90)
    print(" RESUMEN GLOBAL: MODELO ELEGIDO CON vs SIN AUMENTO")
    print("=" * 90)
    print(f"{'Experimento':<45} {'Sin aug.':>10} {'Con aug.':>10} {'Mejora':>10}")
    print("-" * 90)
    for r in RESUMEN_GLOBAL:
        m_s, a_s = r["mejor_s"]
        m_c, a_c = r["mejor_c"]
        print(f"{r['nombre'][:44]:<45} {a_s:>9.2f}% {a_c:>9.2f}% {a_c - a_s:>+9.2f}%")
        print(f"   -> Sin: {m_s} | Con: {m_c} | train sin={r['n_train_s']} con={r['n_train_c']} | test={r['n_test']}")
    print("=" * 90)

    nombres = [r["nombre"].split(":")[0].strip() for r in RESUMEN_GLOBAL]
    sin_vals = [r["mejor_s"][1] for r in RESUMEN_GLOBAL]
    con_vals = [r["mejor_c"][1] for r in RESUMEN_GLOBAL]
    x = np.arange(len(nombres))
    ancho = 0.35
    plt.figure(figsize=(10, 5))
    plt.bar(x - ancho / 2, sin_vals, ancho, label="Sin aumento", color="salmon")
    plt.bar(x + ancho / 2, con_vals, ancho, label="Con aumento", color="seagreen")
    for i, (s, c) in enumerate(zip(sin_vals, con_vals)):
        plt.text(i - ancho / 2, s + 0.5, f"{s:.1f}%", ha="center", fontsize=9)
        plt.text(i + ancho / 2, c + 0.5, f"{c:.1f}%", ha="center", fontsize=9)
    plt.xticks(x, nombres)
    plt.ylabel("Precisión (%)")
    plt.title("Resumen: modelo elegido por validación, acierto en prueba")
    plt.ylim([0, 110])
    plt.legend()
    plt.tight_layout()
    plt.show()


def clasificador():
    clasificador_1()
    clasificador_2()
    clasificador_3()
    resumen_final()
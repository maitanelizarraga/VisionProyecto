import cv2 as cv
import numpy as np
import matplotlib.pyplot as plt

#==============================================
#AISLAMIENTO DE LA HOJA
#==============================================

'''
Con esta función se busca separar la imagen de la hoja del fondo para poder obtener
la forma y el color sin interferencias.
'''
def segmentar_hoja(img: np.ndarray, tamano_base: tuple = (256, 256), mostrar: bool = False, titulo: str = "Pipeline de segmentación de hoja"): 
    #se redimensiona la imagen 256x256 para estandarizar
    #filtro gaussiano para eliminar ruido fino
    #escalad e grises
    img_res = cv.resize(img, tamano_base, interpolation=cv.INTER_AREA)
    gauss = cv.GaussianBlur(img_res, (5, 5), 0) 
    gris = cv.cvtColor(gauss, cv.COLOR_BGR2GRAY) 

    #otsu para imagen binaria
    _, umbral = cv.threshold(gris, 0, 255, cv.THRESH_BINARY + cv.THRESH_OTSU)
    #comprueba brillo de esquinas y si es blanco invierte los colores para que la hoja sea lo blanco y el fondo negro
    esquinas = [umbral[0, 0], umbral[0, -1], umbral[-1, 0], umbral[-1, -1]]
    if np.mean(esquinas) > 127:
        umbral = 255 - umbral

    #rellena los pequeños huecos de la hoja
    kernel = cv.getStructuringElement(cv.MORPH_RECT, (3, 3))
    umbral_morf = cv.dilate(umbral, kernel, iterations=2)
    umbral_morf = cv.erode(umbral_morf, kernel, iterations=2)

    #busca los contornos externos de la hoja seleccionando el de mayor area y lo dibuja en una masca negra (si no encuentra ninguno crea una mascara blanca de toda la imagen)
    contornos, _ = cv.findContours(umbral_morf, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)
    if len(contornos) == 0:
        mascara = np.ones(gris.shape, dtype=np.uint8) * 255
        cnt = np.array([[[0, 0]], [[gris.shape[1]-1, 0]],
                        [[gris.shape[1]-1, gris.shape[0]-1]], [[0, gris.shape[0]-1]]])
    else:
        cnt = max(contornos, key=cv.contourArea)
        mascara = np.zeros(gris.shape, dtype=np.uint8)
        cv.drawContours(mascara, [cnt], -1, 255, -1)

    if mostrar:
        # VISUALIZACIÓN DEL PIPELINE DE SEGMENTACIÓN
        etapas = [
            (cv.cvtColor(img_res, cv.COLOR_BGR2RGB), "1. Original (resized)"),
            (cv.cvtColor(gauss, cv.COLOR_BGR2RGB), "2. GaussianBlur 5x5"),
            (gris, "3. Escala de grises"),
            (umbral, "4. Otsu (posible inversión)"),
            (umbral_morf, "5. Dilate + Erode (3x3)"),
            (mascara, "6. Máscara final"),
        ]
        fig, axes = plt.subplots(2, 3, figsize=(14, 8))
        for ax, (im, tit) in zip(axes.ravel(), etapas):
            ax.imshow(im, cmap="gray" if len(im.shape) == 2 else None)
            ax.set_title(tit)
            ax.axis("off")
        plt.suptitle(titulo)
        plt.tight_layout()
        plt.show()

    return img_res, gris, mascara, cnt
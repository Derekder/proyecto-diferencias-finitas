"""
GRÁFICAS DEL PROYECTO DE DIFERENCIAS FINITAS
Genera las gráficas pedidas en la consigna a partir de los archivos CSV que
crea 'diferencias_finitas_derivada.py'.

USO
    1. Primero genere los datos:   python diferencias_finitas_derivada.py --auto
    2. Luego las gráficas:         python graficar_resultados.py

REQUISITO: matplotlib  ->  pip install matplotlib
Las imágenes se guardan en  resultados/graficas/

GRÁFICAS GENERADAS
    1_error_vs_particiones.png     (pedida por la consigna)
    2_tiempo_vs_particiones.png    (pedida por la consigna)
    3_error_vs_h_estabilidad.png   (apoya la discusión de estabilidad)
    4_tiempo_acumulado_iteraciones.png
    5_comparacion_formulas.png
"""

import argparse
import csv
import os

import matplotlib
matplotlib.use("Agg")           # permite guardar imágenes sin abrir ventanas
import matplotlib.pyplot as plt


def leer_csv(ruta):
    """Lee un CSV y convierte a número lo que se pueda."""
    if not os.path.exists(ruta):
        raise SystemExit(
            f"No se encontró {ruta}.\n"
            "Primero ejecute:  python diferencias_finitas_derivada.py --auto")
    filas = []
    with open(ruta, newline="", encoding="utf-8-sig") as archivo:
        for fila in csv.DictReader(archivo):
            convertida = {}
            for clave, valor in fila.items():
                try:
                    convertida[clave] = float(valor)
                except ValueError:
                    convertida[clave] = valor
            filas.append(convertida)
    return filas


def agrupar(filas, clave):
    """Agrupa las filas por el valor de una columna (ej. por función)."""
    grupos = {}
    for fila in filas:
        grupos.setdefault(fila[clave], []).append(fila)
    return grupos


def guardar(figura, carpeta, nombre):
    ruta = os.path.join(carpeta, nombre)
    figura.tight_layout()
    figura.savefig(ruta, dpi=150)
    plt.close(figura)
    print(f"  -> {ruta}")


def grafica_error_vs_particiones(filas, carpeta):
    """Error máximo en la malla vs número de particiones (escala log-log)."""
    figura, eje = plt.subplots(figsize=(8, 5.5))
    omitidas = []
    for funcion, datos in agrupar(filas, "funcion").items():
        puntos = [(r["n"], r["error_max_malla"]) for r in datos
                  if r["error_max_malla"] > 1e-14]
        if len(puntos) < 2:
            omitidas.append(funcion)     # error exactamente 0: no cabe en log
            continue
        eje.loglog(*zip(*puntos), marker="o", markersize=4, label=funcion)

    # Recta de referencia O(1/n^2): así se ve que el error cae con orden 2.
    n_ref = [2, 65536]
    eje.loglog(n_ref, [0.5 * n ** -2 for n in n_ref], "k--", linewidth=1,
               label="referencia O(1/n²)")
    eje.set_xlabel("Número de particiones n")
    eje.set_ylabel("Error absoluto máximo en la malla")
    eje.set_title("Error vs. número de particiones (diferencia central)")
    eje.grid(True, which="both", alpha=0.3)
    eje.legend(fontsize=8)
    if omitidas:
        eje.text(0.02, 0.02, "No se grafica (error ≈ 0, el método es exacto "
                 "para polinomios de grado ≤ 2): " + ", ".join(omitidas),
                 transform=eje.transAxes, fontsize=7, wrap=True)
    guardar(figura, carpeta, "1_error_vs_particiones.png")


def grafica_tiempo_vs_particiones(filas, carpeta):
    """Tiempo de ejecución del barrido vs número de particiones."""
    figura, eje = plt.subplots(figsize=(8, 5.5))
    for funcion, datos in agrupar(filas, "funcion").items():
        eje.loglog([r["n"] for r in datos], [r["tiempo_s"] for r in datos],
                   marker="o", markersize=4, label=funcion)
    n_ref = [2, 65536]
    eje.loglog(n_ref, [5e-7 * n for n in n_ref], "k--", linewidth=1,
               label="referencia lineal O(n)")
    eje.set_xlabel("Número de particiones n")
    eje.set_ylabel("Tiempo de ejecución (s)")
    eje.set_title("Tiempo vs. número de particiones (diferencia central)")
    eje.grid(True, which="both", alpha=0.3)
    eje.legend(fontsize=8)
    guardar(figura, carpeta, "2_tiempo_vs_particiones.png")


def grafica_error_vs_h(filas, carpeta):
    """Error vs h con potencias de 10: muestra el error de truncamiento
    (baja con h) y el de redondeo (sube cuando h es muy pequeño)."""
    figura, eje = plt.subplots(figsize=(8, 5.5))
    for funcion, datos in agrupar(filas, "funcion").items():
        puntos = [(r["h"], r["error_absoluto"]) for r in datos
                  if r["error_absoluto"] > 0]
        if puntos:
            eje.loglog(*zip(*puntos), marker="o", markersize=4, label=funcion)
    eje.invert_xaxis()                   # h disminuye hacia la derecha
    eje.set_xlabel("Tamaño del paso h  (disminuye →)")
    eje.set_ylabel("Error absoluto")
    eje.set_title("Error vs. h: truncamiento y redondeo (diferencia central)")
    eje.grid(True, which="both", alpha=0.3)
    eje.legend(fontsize=8)
    guardar(figura, carpeta, "3_error_vs_h_estabilidad.png")


def grafica_tiempo_acumulado(filas, carpeta):
    """Tiempo acumulado vs número de iteraciones (refinamiento de h)."""
    figura, eje = plt.subplots(figsize=(8, 5.5))
    for funcion, datos in agrupar(filas, "funcion").items():
        eje.plot([r["iteraciones"] for r in datos],
                 [r["tiempo_acum_s"] for r in datos],
                 marker="o", markersize=4, label=funcion)
    eje.set_xlabel("Iteraciones (cada una reduce h a la mitad)")
    eje.set_ylabel("Tiempo acumulado (s)")
    eje.set_title("Tiempo acumulado vs. iteraciones")
    eje.grid(True, alpha=0.3)
    eje.legend(fontsize=8)
    guardar(figura, carpeta, "4_tiempo_acumulado_iteraciones.png")


def grafica_comparacion(filas, carpeta):
    """Adelante, atrás y central: un panel por función."""
    por_funcion = agrupar(filas, "funcion")
    columnas = 3
    renglones = (len(por_funcion) + columnas - 1) // columnas
    figura, ejes = plt.subplots(renglones, columnas,
                                figsize=(5 * columnas, 4 * renglones))
    ejes = ejes.flatten()
    for eje, (funcion, datos) in zip(ejes, por_funcion.items()):
        for metodo, parte in agrupar(datos, "metodo").items():
            puntos = [(r["h"], r["error_absoluto"]) for r in parte
                      if r["error_absoluto"] > 0]
            if puntos:
                eje.loglog(*zip(*puntos), marker="o", markersize=3,
                           label=metodo)
        eje.invert_xaxis()
        eje.set_title(funcion, fontsize=9)
        eje.set_xlabel("h")
        eje.set_ylabel("Error absoluto")
        eje.grid(True, which="both", alpha=0.3)
        eje.legend(fontsize=7)
    for eje in ejes[len(por_funcion):]:
        eje.axis("off")                  # oculta paneles sobrantes
    figura.suptitle("Comparación: adelante O(h), atrás O(h), central O(h²)")
    guardar(figura, carpeta, "5_comparacion_formulas.png")


def main():
    parser = argparse.ArgumentParser(description="Gráficas del proyecto.")
    parser.add_argument("--carpeta", default="resultados",
                        help="carpeta con los CSV (por defecto: resultados)")
    args = parser.parse_args()

    salida = os.path.join(args.carpeta, "graficas")
    os.makedirs(salida, exist_ok=True)
    print("Generando gráficas...")

    malla = leer_csv(os.path.join(args.carpeta, "malla_particiones.csv"))
    potencias = leer_csv(
        os.path.join(args.carpeta, "barrido_h_potencias10.csv"))
    mitades = leer_csv(
        os.path.join(args.carpeta, "refinamiento_h_mitades.csv"))
    comparacion = leer_csv(
        os.path.join(args.carpeta, "comparacion_formulas.csv"))

    grafica_error_vs_particiones(malla, salida)
    grafica_tiempo_vs_particiones(malla, salida)
    grafica_error_vs_h(potencias, salida)
    grafica_tiempo_acumulado(mitades, salida)
    grafica_comparacion(comparacion, salida)
    print("Listo.")


if __name__ == "__main__":
    main()

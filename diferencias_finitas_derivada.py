"""
PROYECTO DE CÁLCULO NUMÉRICO
Método de diferencias finitas para aproximar la primera derivada.

Integrante responsable: Derek Chavarria Mata
Curso: Cálculo Diferencial e Integral
Universidad CENFOTEC

Este programa:
- Aplica la diferencia finita central sin usar bibliotecas de derivación.
- Permite ingresar la función, el punto x0 y varios tamaños de paso h.
- Solicita la expresión de la derivada exacta para calcular los errores.
- Calcula error absoluto, error relativo porcentual, tiempo y evaluaciones.
- Muestra los cálculos paso a paso y una tabla de resultados.

IMPORTANTE:
La derivada exacta se escribe manualmente por el usuario. El programa no
la obtiene con una biblioteca; solamente evalúa la expresión proporcionada.
"""

import math
import time

# Funciones matemáticas permitidas al ingresar expresiones.
FUNCIONES_PERMITIDAS = {
    "sin": math.sin,
    "cos": math.cos,
    "tan": math.tan,
    "asin": math.asin,
    "acos": math.acos,
    "atan": math.atan,
    "sqrt": math.sqrt,
    "log": math.log,
    "log10": math.log10,
    "exp": math.exp,
    "sinh": math.sinh,
    "cosh": math.cosh,
    "tanh": math.tanh,
    "pi": math.pi,
    "e": math.e,
    "abs": abs
}


def evaluar_funcion(expresion, x):
    """
    Evalúa una expresión matemática en el valor x.
    Ejemplos: x**2, x**3 - 2*x, sin(x) + x.
    """
    entorno_seguro = {"__builtins__": {}}
    entorno_seguro.update(FUNCIONES_PERMITIDAS)
    entorno_seguro["x"] = x

    try:
        resultado = eval(expresion, entorno_seguro, {})
        return float(resultado)
    except ZeroDivisionError:
        raise ValueError("La expresión produjo una división entre cero.")
    except Exception as error:
        raise ValueError(
            "No se pudo evaluar la expresión. Revise la sintaxis. "
            "Use ** para potencias y funciones como sin(x), cos(x), exp(x)."
        ) from error


def diferencia_finita_central(funcion, x0, h):
    """
    Calcula f'(x0) aproximadamente mediante diferencia central:
    f'(x0) ≈ [f(x0+h) - f(x0-h)] / (2h).

    Devuelve la aproximación, los puntos evaluados, sus valores
    y el número de evaluaciones de la función.
    """
    if h == 0:
        raise ValueError("El tamaño del paso h no puede ser cero.")

    x_adelante = x0 + h
    x_atras = x0 - h

    valor_adelante = evaluar_funcion(funcion, x_adelante)
    valor_atras = evaluar_funcion(funcion, x_atras)

    derivada_aproximada = (valor_adelante - valor_atras) / (2 * h)
    evaluaciones = 2

    return (
        derivada_aproximada,
        x_adelante,
        x_atras,
        valor_adelante,
        valor_atras,
        evaluaciones
    )


def calcular_errores(valor_aproximado, valor_exacto):
    """Calcula error absoluto y error relativo porcentual."""
    error_absoluto = abs(valor_exacto - valor_aproximado)

    if valor_exacto == 0:
        error_relativo = None
    else:
        error_relativo = (error_absoluto / abs(valor_exacto)) * 100

    return error_absoluto, error_relativo


def ejecutar_experimento(funcion, derivada_exacta, x0, h):
    """
    Ejecuta una prueba, mide su tiempo y calcula los errores.
    El contador de iteraciones representa una aplicación del método
    para un tamaño de paso h. Se realizan dos evaluaciones de f.
    """
    inicio = time.perf_counter()

    datos = diferencia_finita_central(funcion, x0, h)
    (aproximacion, x_adelante, x_atras,
     f_adelante, f_atras, evaluaciones) = datos

    valor_exacto = evaluar_funcion(derivada_exacta, x0)
    error_absoluto, error_relativo = calcular_errores(
        aproximacion, valor_exacto
    )

    fin = time.perf_counter()
    tiempo = fin - inicio

    return {
        "h": h,
        "x_adelante": x_adelante,
        "x_atras": x_atras,
        "f_adelante": f_adelante,
        "f_atras": f_atras,
        "aproximacion": aproximacion,
        "valor_exacto": valor_exacto,
        "error_absoluto": error_absoluto,
        "error_relativo": error_relativo,
        "tiempo": tiempo,
        "iteraciones": 1,
        "evaluaciones": evaluaciones
    }


def mostrar_paso_a_paso(resultado, numero):
    """Imprime el desarrollo de una prueba."""
    print("\n" + "=" * 68)
    print(f"DESARROLLO DEL EXPERIMENTO {numero}")
    print("=" * 68)
    print(f"Tamaño del paso: h = {resultado['h']}")
    print(f"Punto hacia adelante: x0 + h = {resultado['x_adelante']:.10f}")
    print(f"Punto hacia atrás:    x0 - h = {resultado['x_atras']:.10f}")
    print(f"Valor hacia adelante: f(x0+h) = {resultado['f_adelante']:.10f}")
    print(f"Valor hacia atrás:    f(x0-h) = {resultado['f_atras']:.10f}")

    print("\nSustitución en la fórmula:")
    print("f'(x0) ≈ [f(x0+h) - f(x0-h)] / (2h)")
    print(
        "f'(x0) ≈ "
        f"({resultado['f_adelante']:.10f} - "
        f"{resultado['f_atras']:.10f}) / "
        f"(2 × {resultado['h']})"
    )
    print(f"Derivada aproximada: {resultado['aproximacion']:.10f}")
    print(f"Derivada exacta:     {resultado['valor_exacto']:.10f}")
    print(f"Error absoluto:      {resultado['error_absoluto']:.10e}")

    if resultado["error_relativo"] is None:
        print("Error relativo:     No se calcula porque el valor exacto es cero.")
    else:
        print(f"Error relativo:      {resultado['error_relativo']:.10e} %")

    print(f"Tiempo de ejecución: {resultado['tiempo']:.10e} segundos")
    print(f"Iteraciones:         {resultado['iteraciones']}")
    print(f"Evaluaciones de f:   {resultado['evaluaciones']}")


def mostrar_tabla(resultados):
    """Presenta el resumen de todos los experimentos."""
    print("\n\nTABLA RESUMEN DE RESULTADOS")
    print("-" * 112)
    encabezado = (
        f"{'h':>10} {'Aprox.':>15} {'Exacto':>15} "
        f"{'Error abs.':>14} {'Error rel. %':>14} "
        f"{'Tiempo (s)':>14} {'Iter.':>7}"
    )
    print(encabezado)
    print("-" * 112)

    for r in resultados:
        relativo = (
            "N/A" if r["error_relativo"] is None
            else f"{r['error_relativo']:.6e}"
        )
        print(
            f"{r['h']:>10.3g} "
            f"{r['aproximacion']:>15.8f} "
            f"{r['valor_exacto']:>15.8f} "
            f"{r['error_absoluto']:>14.6e} "
            f"{relativo:>14} "
            f"{r['tiempo']:>14.6e} "
            f"{r['iteraciones']:>7}"
        )
    print("-" * 112)
    print("Nota: cada fila es una iteración del método para un valor de h.")
    print("En cada iteración se realizan dos evaluaciones de la función f.")


def leer_numero(mensaje):
    """Solicita un número real y valida la entrada."""
    while True:
        try:
            return float(input(mensaje).strip().replace(",", "."))
        except ValueError:
            print("Entrada no válida. Ingrese un número, por ejemplo 0.1.")


def main():
    print("=" * 68)
    print("MÉTODO DE DIFERENCIAS FINITAS - DIFERENCIA CENTRAL")
    print("Aproximación numérica de la primera derivada")
    print("=" * 68)

    print("\nEjemplos de funciones válidas:")
    print("  x**2")
    print("  x**3 - 2*x")
    print("  sin(x) + x")
    print("  exp(x)")
    funcion = input("\nIngrese la función f(x): ").strip()

    print("\nIngrese la derivada exacta de la función.")
    print("Ejemplo: si f(x)=x**2, escriba 2*x.")
    derivada_exacta = input("Ingrese f'(x): ").strip()

    x0 = leer_numero("Ingrese el punto donde desea derivar, x0: ")

    while True:
        cantidad_texto = input(
            "¿Cuántos tamaños de paso h desea probar? "
        ).strip()
        try:
            cantidad = int(cantidad_texto)
            if cantidad > 0:
                break
            print("La cantidad debe ser mayor que cero.")
        except ValueError:
            print("Ingrese un número entero.")

    pasos = []
    for i in range(cantidad):
        while True:
            h = leer_numero(f"Ingrese el tamaño de paso h #{i + 1}: ")
            if h > 0:
                pasos.append(h)
                break
            print("Use un valor de h mayor que cero.")

    # Verifica las expresiones antes de comenzar los experimentos.
    try:
        evaluar_funcion(funcion, x0)
        evaluar_funcion(derivada_exacta, x0)
    except ValueError as error:
        print(f"\nError en los datos ingresados: {error}")
        return

    resultados = []

    for numero, h in enumerate(pasos, start=1):
        try:
            resultado = ejecutar_experimento(
                funcion, derivada_exacta, x0, h
            )
            resultados.append(resultado)
            mostrar_paso_a_paso(resultado, numero)
        except ValueError as error:
            print(f"\nNo se pudo completar la prueba con h={h}: {error}")

    if resultados:
        mostrar_tabla(resultados)
        print("\nProceso finalizado correctamente.")
    else:
        print("\nNo se generaron resultados. Revise los datos ingresados.")


if __name__ == "__main__":
    main()

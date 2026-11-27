"""
PROYECTO DE CÁLCULO NUMÉRICO - SEGUNDO AVANCE
Método de diferencias finitas para aproximar la primera derivada.

Integrante responsable: Derek Chavarria Mata
Curso: Cálculo Diferencial e Integral (MAT-03 / FUN-05)
Universidad CENFOTEC

REQUISITOS: Python 3.9 o superior. Solo usa la biblioteca estándar.

QUÉ HACE ESTE PROGRAMA
- Aplica la diferencia finita central (método asignado) paso a paso, sin usar
  ninguna biblioteca de derivación. Además incluye las fórmulas hacia
  adelante y hacia atrás únicamente para COMPARARLAS con la central.
- Permite modificar la función, el punto de derivación x0, el paso h y el
  número de particiones n de un intervalo [a, b].
- Calcula error absoluto, error relativo (%), tiempo de ejecución,
  iteraciones y evaluaciones de la función.
- Exporta los resultados a archivos CSV, listos para tablas y gráficas.

EXPERIMENTOS DISPONIBLES
1. Paso a paso:        una derivada con uno o varios h, mostrando el algoritmo.
2. Barrido de h:       h = h0/2^k (refinamiento) o h = 10^-k (estabilidad).
3. Malla de n          Se divide [a, b] en n particiones, h = (b - a)/n, y se
   particiones:        deriva en los n+1 nodos. Da "tiempo vs particiones".
4. Comparación:        adelante vs atrás vs central con los mismos h.
5. Automático:         corre todo con x^2, x^3, sin(x), exp(x) y guarda CSV.

DEFINICIÓN DE "ITERACIÓN" (usada en todo el programa)
Una iteración es UNA aplicación de la fórmula de diferencias finitas.
- En el barrido de h, la iteración k usa el k-ésimo valor de h; por eso el
  número de iteraciones coincide con el número de refinamientos realizados.
- En la malla, se hace una iteración por nodo: n + 1 iteraciones.
Cada iteración cuesta 2 evaluaciones de la función f.

IMPORTANTE
La derivada exacta la escribe el usuario (o viene en el catálogo). El
programa solo la evalúa para poder calcular los errores; no la deriva.
"""

import argparse
import ast
import csv
import math
import os
import time

# ----------------------------------------------------------------------
# CONFIGURACIÓN GENERAL
# ----------------------------------------------------------------------

# Funciones matemáticas permitidas al escribir expresiones.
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
    "abs": abs,
}

LONGITUD_MAXIMA_EXPRESION = 200   # evita expresiones absurdamente largas
TOLERANCIA_CERO = 1e-12           # si |valor exacto| < esto, no se calcula el error relativo
TOLERANCIA_CONVERGENCIA = 1e-6    # error absoluto que se considera "convergió"
REPETICIONES_PUNTO = 2000         # repeticiones para cronometrar un solo punto
CARPETA_RESULTADOS = "resultados"

# Errores matemáticos que pueden aparecer al evaluar una función.
ERRORES_MATEMATICOS = (ValueError, ZeroDivisionError, OverflowError, TypeError)

# Catálogo de funciones de prueba: (función, derivada exacta, punto x0,
# intervalo [a, b]). x0 es el centro de [a, b] en todos los casos.
CATALOGO = [
    {"nombre": "x^2", "f": "x**2", "df": "2*x",
     "x0": 2.0, "a": 1.0, "b": 3.0},
    {"nombre": "x^3", "f": "x**3", "df": "3*x**2",
     "x0": 2.0, "a": 1.0, "b": 3.0},
    {"nombre": "sin(x)", "f": "sin(x)", "df": "cos(x)",
     "x0": 1.0, "a": 0.0, "b": 2.0},
    {"nombre": "exp(x)", "f": "exp(x)", "df": "exp(x)",
     "x0": 1.0, "a": 0.0, "b": 2.0},
    {"nombre": "x^3-2x^2+x (ejemplo del avance 1)",
     "f": "x**3 - 2*x**2 + x", "df": "3*x**2 - 4*x + 1",
     "x0": 2.0, "a": 1.0, "b": 3.0},
]

# Listas de h y de n por defecto para los experimentos.
LISTA_H_MITADES = [1.0 / 2 ** k for k in range(20)]        # 1, 1/2, 1/4, ...
LISTA_H_POTENCIAS = [10.0 ** (-k) for k in range(1, 17)]   # 1e-1 ... 1e-16
LISTA_N = [2 ** k for k in range(1, 17)]                   # 2, 4, ..., 65536

# Columnas de los archivos CSV.
COLUMNAS_BARRIDO = [
    "funcion", "metodo", "x0", "h", "iteraciones", "aproximacion",
    "valor_exacto", "error_absoluto", "error_relativo_pct", "tiempo_s",
    "tiempo_acum_s", "evaluaciones_acum", "orden_observado",
]
COLUMNAS_MALLA = [
    "funcion", "metodo", "a", "b", "n", "h", "x0", "aproximacion",
    "valor_exacto", "error_absoluto", "error_relativo_pct",
    "error_max_malla", "tiempo_s", "iteraciones", "evaluaciones",
]


# ----------------------------------------------------------------------
# 1. LECTURA SEGURA DE EXPRESIONES MATEMÁTICAS
# ----------------------------------------------------------------------

OPERADORES_BINARIOS = (ast.Add, ast.Sub, ast.Mult, ast.Div, ast.Pow)


def _validar_arbol(nodo):
    """
    Revisa que la expresión solo tenga números, la variable x, las
    operaciones + - * / ** y las funciones de FUNCIONES_PERMITIDAS.
    Así se evita ejecutar código arbitrario.
    """
    if isinstance(nodo, ast.BinOp):
        if not isinstance(nodo.op, OPERADORES_BINARIOS):
            raise ValueError("Operador no permitido. Use + - * / **")
        _validar_arbol(nodo.left)
        _validar_arbol(nodo.right)
    elif isinstance(nodo, ast.UnaryOp):
        if not isinstance(nodo.op, (ast.UAdd, ast.USub)):
            raise ValueError("Operador no permitido.")
        _validar_arbol(nodo.operand)
    elif isinstance(nodo, ast.Constant):
        valor = nodo.value
        if isinstance(valor, bool) or not isinstance(valor, (int, float)):
            raise ValueError("Solo se permiten números reales.")
    elif isinstance(nodo, ast.Name):
        if nodo.id != "x" and nodo.id not in FUNCIONES_PERMITIDAS:
            raise ValueError(f"Nombre no permitido: '{nodo.id}'.")
    elif isinstance(nodo, ast.Call):
        es_funcion_valida = (
            isinstance(nodo.func, ast.Name)
            and callable(FUNCIONES_PERMITIDAS.get(nodo.func.id))
            and not nodo.keywords
        )
        if not es_funcion_valida:
            raise ValueError("Función no permitida.")
        for argumento in nodo.args:
            _validar_arbol(argumento)
    else:
        raise ValueError("La expresión contiene elementos no permitidos.")


class _ConstantesFlotantes(ast.NodeTransformer):
    """
    Convierte los enteros en decimales (2 -> 2.0). Con decimales, una
    expresión como 9**9**9 produce un OverflowError inmediato en lugar de
    quedarse calculando un número gigante.
    """

    def visit_Constant(self, nodo):
        if isinstance(nodo.value, int) and not isinstance(nodo.value, bool):
            return ast.copy_location(ast.Constant(float(nodo.value)), nodo)
        return nodo


def compilar_expresion(texto):
    """
    Convierte un texto como 'x**3 - 2*x' en una función de Python f(x).
    Se compila UNA sola vez; así el tiempo medido después corresponde al
    método numérico y no al análisis del texto.
    Se acepta ^ como potencia (se convierte a **).
    """
    texto = texto.strip().replace("^", "**")
    if not texto:
        raise ValueError("La expresión está vacía.")
    if len(texto) > LONGITUD_MAXIMA_EXPRESION:
        raise ValueError("La expresión es demasiado larga.")

    try:
        arbol = ast.parse(texto, mode="eval")
    except SyntaxError as error:
        raise ValueError(
            "Sintaxis inválida. Use ** para potencias, * para multiplicar "
            "(2*x, no 2x) y funciones como sin(x), cos(x), exp(x)."
        ) from error

    _validar_arbol(arbol.body)
    try:
        arbol = _ConstantesFlotantes().visit(arbol)
    except OverflowError as error:
        raise ValueError("Número demasiado grande.") from error
    ast.fix_missing_locations(arbol)

    # La expresión ya fue validada, por eso es seguro construir la función.
    entorno = {"__builtins__": {}}
    entorno.update(FUNCIONES_PERMITIDAS)
    return eval("lambda x: " + ast.unparse(arbol.body), entorno)


def evaluar_funcion(f, x):
    """
    Evalúa f en x y devuelve un decimal. Convierte los errores
    matemáticos (dominio, división entre cero, desbordamiento) en un
    ValueError con un mensaje claro.
    """
    try:
        return float(f(x))
    except ZeroDivisionError as error:
        raise ValueError(f"División entre cero al evaluar en x = {x}.") from error
    except (OverflowError, ValueError, TypeError) as error:
        raise ValueError(
            f"No se pudo evaluar en x = {x} (fuera del dominio o "
            "desbordamiento)."
        ) from error


def preparar_funcion(nombre, f_txt, df_txt, x0, a, b):
    """Compila f y f' y comprueba que se puedan evaluar en x0."""
    funcion = {
        "nombre": nombre, "f_txt": f_txt, "df_txt": df_txt,
        "f": compilar_expresion(f_txt), "df": compilar_expresion(df_txt),
        "x0": x0, "a": a, "b": b,
    }
    evaluar_funcion(funcion["f"], x0)
    evaluar_funcion(funcion["df"], x0)
    return funcion


# ----------------------------------------------------------------------
# 2. FUNCIONES PRINCIPALES DEL MÉTODO
# ----------------------------------------------------------------------

def diferencia_finita_central(f, x0, h):
    """
    MÉTODO ASIGNADO. Diferencia finita central, error O(h^2):

        f'(x0) ≈ [f(x0+h) - f(x0-h)] / (2h)

    Devuelve (aproximación, x_superior, x_inferior, f_superior,
    f_inferior, evaluaciones).
    """
    if h == 0:
        raise ValueError("El tamaño del paso h no puede ser cero.")

    # Paso 2: puntos a ambos lados de x0
    x_adelante = x0 + h
    x_atras = x0 - h

    # Paso 3: evaluar la función en esos puntos
    valor_adelante = evaluar_funcion(f, x_adelante)
    valor_atras = evaluar_funcion(f, x_atras)

    # Paso 4: aplicar la fórmula
    derivada_aproximada = (valor_adelante - valor_atras) / (2 * h)
    evaluaciones = 2

    return (derivada_aproximada, x_adelante, x_atras,
            valor_adelante, valor_atras, evaluaciones)


def diferencia_finita_adelante(f, x0, h):
    """Diferencia hacia adelante, error O(h): [f(x0+h) - f(x0)] / h.
    Solo se usa para comparar con la central."""
    if h == 0:
        raise ValueError("El tamaño del paso h no puede ser cero.")
    x_adelante = x0 + h
    valor_adelante = evaluar_funcion(f, x_adelante)
    valor_actual = evaluar_funcion(f, x0)
    derivada = (valor_adelante - valor_actual) / h
    return derivada, x_adelante, x0, valor_adelante, valor_actual, 2


def diferencia_finita_atras(f, x0, h):
    """Diferencia hacia atrás, error O(h): [f(x0) - f(x0-h)] / h.
    Solo se usa para comparar con la central."""
    if h == 0:
        raise ValueError("El tamaño del paso h no puede ser cero.")
    x_atras = x0 - h
    valor_actual = evaluar_funcion(f, x0)
    valor_atras = evaluar_funcion(f, x_atras)
    derivada = (valor_actual - valor_atras) / h
    return derivada, x0, x_atras, valor_actual, valor_atras, 2


METODOS = {
    "central": {
        "funcion": diferencia_finita_central,
        "formula": "f'(x0) ≈ [f(x0+h) - f(x0-h)] / (2h)",
        "puntos": ("x0 + h", "x0 - h"), "factor": 2, "orden": "O(h^2)",
    },
    "adelante": {
        "funcion": diferencia_finita_adelante,
        "formula": "f'(x0) ≈ [f(x0+h) - f(x0)] / h",
        "puntos": ("x0 + h", "x0"), "factor": 1, "orden": "O(h)",
    },
    "atras": {
        "funcion": diferencia_finita_atras,
        "formula": "f'(x0) ≈ [f(x0) - f(x0-h)] / h",
        "puntos": ("x0", "x0 - h"), "factor": 1, "orden": "O(h)",
    },
}


def calcular_errores(valor_aproximado, valor_exacto):
    """
    Error absoluto  = |exacto - aproximado|
    Error relativo  = error absoluto / |exacto| * 100  (en porcentaje)
    Si el valor exacto es (casi) cero, el error relativo no está definido
    y se devuelve None. Se usa una tolerancia porque, por ejemplo,
    cos(pi/2) vale 6e-17 en computadora y no exactamente 0.
    """
    error_absoluto = abs(valor_exacto - valor_aproximado)

    if abs(valor_exacto) < TOLERANCIA_CERO:
        error_relativo = None
    else:
        error_relativo = (error_absoluto / abs(valor_exacto)) * 100

    return error_absoluto, error_relativo


def medir_tiempo_e_iteraciones(metodo, repeticiones=REPETICIONES_PUNTO):
    """
    Mide el tiempo de ejecución y obtiene el número de iteraciones.

    'metodo' es una función sin argumentos que ejecuta el método y devuelve
    (resultado, iteraciones). Un solo cálculo dura microsegundos, que es
    menos de lo que mide con fiabilidad el reloj; por eso se repite el
    método 'repeticiones' veces y se devuelve el tiempo PROMEDIO.

    Devuelve (resultado, tiempo_promedio_en_segundos, iteraciones).
    """
    resultado, iteraciones = metodo()      # primera ejecución: resultado y conteo
    inicio = time.perf_counter()
    for _ in range(repeticiones):
        metodo()
    tiempo_promedio = (time.perf_counter() - inicio) / repeticiones
    return resultado, tiempo_promedio, iteraciones


# ----------------------------------------------------------------------
# 3. EXPERIMENTOS
# ----------------------------------------------------------------------

def ejecutar_experimento(funcion, x0, h, metodo="central",
                         repeticiones=REPETICIONES_PUNTO):
    """
    Aplica el método en un punto x0 con un paso h. Solo se cronometra el
    método; el valor exacto y los errores se calculan fuera del cronómetro.
    """
    formula = METODOS[metodo]["funcion"]
    f = funcion["f"]

    def una_aplicacion():
        return formula(f, x0, h), 1          # 1 iteración = 1 aplicación

    datos, tiempo, iteraciones = medir_tiempo_e_iteraciones(
        una_aplicacion, repeticiones)
    (aproximacion, x_sup, x_inf, f_sup, f_inf, evaluaciones) = datos

    valor_exacto = evaluar_funcion(funcion["df"], x0)
    error_absoluto, error_relativo = calcular_errores(
        aproximacion, valor_exacto)

    return {
        "funcion": funcion["nombre"], "f_txt": funcion["f_txt"],
        "metodo": metodo, "x0": x0, "h": h,
        "x_superior": x_sup, "x_inferior": x_inf,
        "f_superior": f_sup, "f_inferior": f_inf,
        "aproximacion": aproximacion, "valor_exacto": valor_exacto,
        "error_absoluto": error_absoluto,
        "error_relativo_pct": error_relativo,
        "tiempo_s": tiempo, "iteraciones": iteraciones,
        "evaluaciones": evaluaciones,
    }


def _orden_observado(h_ant, e_ant, h, e):
    """
    Orden de convergencia observado entre dos pasos consecutivos:
        p = ln(e_ant / e) / ln(h_ant / h)
    Debe dar ~2 para la central y ~1 para adelante/atrás. No es confiable
    cuando el error es del tamaño del redondeo (~1e-13 o menos).
    """
    if e_ant > 0 and e > 0 and h_ant > 0 and h > 0 and h_ant != h:
        return math.log(e_ant / e) / math.log(h_ant / h)
    return None


def experimento_barrido_h(funcion, lista_h, metodo="central", x0=None):
    """
    Aplica el método con cada h de la lista, en orden. La iteración k es
    la k-ésima aplicación; 'iteraciones' y 'tiempo_acum_s' son acumulados.
    """
    if x0 is None:
        x0 = funcion["x0"]
    filas = []
    tiempo_acumulado = 0.0

    for h in lista_h:
        try:
            fila = ejecutar_experimento(funcion, x0, h, metodo)
        except ERRORES_MATEMATICOS as error:
            print(f"  (h = {h:g} omitido: {error})")
            continue

        k = len(filas) + 1
        tiempo_acumulado += fila["tiempo_s"]
        fila["iteraciones"] = k
        fila["tiempo_acum_s"] = tiempo_acumulado
        fila["evaluaciones_acum"] = fila["evaluaciones"] * k
        if filas:
            ant = filas[-1]
            fila["orden_observado"] = _orden_observado(
                ant["h"], ant["error_absoluto"],
                fila["h"], fila["error_absoluto"])
        else:
            fila["orden_observado"] = None
        filas.append(fila)

    return filas


def derivar_en_malla(f, a, b, n, metodo="central"):
    """
    Divide [a, b] en n particiones (h = (b-a)/n) y aplica la fórmula en
    cada uno de los n+1 nodos x_i = a + i*h.
    Devuelve ((nodos, derivadas, h), iteraciones) con iteraciones = n + 1.
    """
    formula = METODOS[metodo]["funcion"]
    h = (b - a) / n
    nodos = [a + i * h for i in range(n + 1)]
    derivadas = [formula(f, x, h)[0] for x in nodos]
    return (nodos, derivadas, h), n + 1


def experimento_malla(funcion, a, b, lista_n, metodo="central"):
    """
    Para cada número de particiones n: deriva en todos los nodos de
    [a, b], mide el tiempo del barrido completo y calcula los errores:
    - en el nodo central (x0 = punto medio) -> error absoluto/relativo
    - el error máximo entre todos los nodos  -> error_max_malla
    """
    filas = []
    for n in lista_n:
        # Más particiones = barrido más largo, así que se repite menos.
        repeticiones = max(3, 20000 // (n + 1))
        try:
            (nodos, derivadas, h), tiempo, iteraciones = \
                medir_tiempo_e_iteraciones(
                    lambda: derivar_en_malla(funcion["f"], a, b, n, metodo),
                    repeticiones)
            exactos = [evaluar_funcion(funcion["df"], x) for x in nodos]
        except ERRORES_MATEMATICOS as error:
            print(f"  (n = {n} omitido: {error})")
            continue

        errores = [abs(e - d) for e, d in zip(exactos, derivadas)]
        centro = n // 2
        error_abs, error_rel = calcular_errores(
            derivadas[centro], exactos[centro])

        filas.append({
            "funcion": funcion["nombre"], "metodo": metodo,
            "a": a, "b": b, "n": n, "h": h, "x0": nodos[centro],
            "aproximacion": derivadas[centro],
            "valor_exacto": exactos[centro],
            "error_absoluto": error_abs, "error_relativo_pct": error_rel,
            "error_max_malla": max(errores),
            "tiempo_s": tiempo, "iteraciones": iteraciones,
            "evaluaciones": 2 * iteraciones,
        })
    return filas


def experimento_comparacion(funcion, lista_h):
    """Mismos h con las tres fórmulas (adelante, atrás y central)."""
    filas = []
    for metodo in ("adelante", "atras", "central"):
        filas.extend(experimento_barrido_h(funcion, lista_h, metodo))
    return filas


# ----------------------------------------------------------------------
# 4. RESÚMENES PARA EL ANÁLISIS
# ----------------------------------------------------------------------

def pendiente_loglog(xs, ys):
    """
    Pendiente de la recta que mejor ajusta log(y) contra log(x)
    (mínimos cuadrados). Si tiempo ~ n^p, la pendiente es p.
    """
    pares = [(math.log(x), math.log(y)) for x, y in zip(xs, ys)
             if x > 0 and y > 0]
    if len(pares) < 2:
        return None
    media_x = sum(p[0] for p in pares) / len(pares)
    media_y = sum(p[1] for p in pares) / len(pares)
    numerador = sum((px - media_x) * (py - media_y) for px, py in pares)
    denominador = sum((px - media_x) ** 2 for px, _ in pares)
    return numerador / denominador if denominador else None


def mejor_h(filas):
    """Fila con el menor error absoluto (el h 'óptimo' observado)."""
    return min(filas, key=lambda r: r["error_absoluto"]) if filas else None


def iteraciones_hasta_tolerancia(filas, tolerancia=TOLERANCIA_CONVERGENCIA):
    """Primera fila cuyo error absoluto es menor que la tolerancia."""
    for fila in filas:
        if fila["error_absoluto"] < tolerancia:
            return fila
    return None


# ----------------------------------------------------------------------
# 5. SALIDA EN PANTALLA Y EXPORTACIÓN A CSV
# ----------------------------------------------------------------------

def mostrar_paso_a_paso(r, numero):
    """Imprime el algoritmo completo (los 5 pasos) de una aplicación."""
    info = METODOS[r["metodo"]]
    print("\n" + "=" * 68)
    print(f"DESARROLLO DEL EXPERIMENTO {numero}  "
          f"[{r['metodo']}, error {info['orden']}]")
    print("=" * 68)
    print("PASO 1 - Entradas")
    print(f"   f(x) = {r['f_txt']}")
    print(f"   x0 = {r['x0']}      h = {r['h']}")
    print("PASO 2 - Puntos de evaluación")
    print(f"   {info['puntos'][0]} = {r['x_superior']:.10f}")
    print(f"   {info['puntos'][1]} = {r['x_inferior']:.10f}")
    print("PASO 3 - Evaluar la función")
    print(f"   f({info['puntos'][0]}) = {r['f_superior']:.10f}")
    print(f"   f({info['puntos'][1]}) = {r['f_inferior']:.10f}")
    print("PASO 4 - Aplicar la fórmula")
    print(f"   {info['formula']}")
    denominador = f"2 × {r['h']}" if info["factor"] == 2 else f"{r['h']}"
    valor_sup = f"{r['f_superior']:.10f}"
    valor_inf = f"{r['f_inferior']:.10f}"
    print(f"   f'(x0) ≈ ({valor_sup} - {valor_inf}) / ({denominador})")
    print("PASO 5 - Resultado")
    print(f"   Derivada aproximada: {r['aproximacion']:.10f}")
    print(f"   Derivada exacta:     {r['valor_exacto']:.10f}")
    print(f"   Error absoluto:      {r['error_absoluto']:.10e}")
    if r["error_relativo_pct"] is None:
        print("   Error relativo:      no se calcula (valor exacto ≈ 0)")
    else:
        print(f"   Error relativo:      {r['error_relativo_pct']:.10e} %")
    print(f"   Tiempo de ejecución: {r['tiempo_s']:.6e} s (promedio)")
    print(f"   Iteraciones:         {r['iteraciones']}")
    print(f"   Evaluaciones de f:   {r['evaluaciones']} por iteración")


def mostrar_tabla(filas, titulo="TABLA RESUMEN DE RESULTADOS"):
    """Tabla de un experimento de h (una fila por iteración)."""
    print(f"\n{titulo}")
    print("-" * 112)
    print(f"{'h':>10} {'Aprox.':>15} {'Exacto':>15} {'Error abs.':>14} "
          f"{'Error rel. %':>14} {'Tiempo (s)':>14} {'Iter.':>7}")
    print("-" * 112)
    for r in filas:
        relativo = ("N/A" if r["error_relativo_pct"] is None
                    else f"{r['error_relativo_pct']:.6e}")
        print(f"{r['h']:>10.3g} {r['aproximacion']:>15.8f} "
              f"{r['valor_exacto']:>15.8f} {r['error_absoluto']:>14.6e} "
              f"{relativo:>14} {r['tiempo_s']:>14.6e} "
              f"{r['iteraciones']:>7}")
    print("-" * 112)
    print("Iter. = iteración acumulada (una aplicación de la fórmula por "
          "cada h). Cada una usa 2 evaluaciones de f.")


def mostrar_tabla_malla(filas, titulo="TABLA DE LA MALLA DE PARTICIONES"):
    """Tabla del experimento por número de particiones n."""
    print(f"\n{titulo}")
    print("-" * 118)
    print(f"{'n':>7} {'h':>10} {'Aprox.(x0)':>14} {'Exacto(x0)':>14} "
          f"{'Error abs.':>12} {'Error rel. %':>13} {'Error máx.':>12} "
          f"{'Tiempo (s)':>12} {'Iter.':>7}")
    print("-" * 118)
    for r in filas:
        relativo = ("N/A" if r["error_relativo_pct"] is None
                    else f"{r['error_relativo_pct']:.4e}")
        print(f"{r['n']:>7} {r['h']:>10.3g} {r['aproximacion']:>14.8f} "
              f"{r['valor_exacto']:>14.8f} {r['error_absoluto']:>12.4e} "
              f"{relativo:>13} {r['error_max_malla']:>12.4e} "
              f"{r['tiempo_s']:>12.4e} {r['iteraciones']:>7}")
    print("-" * 118)
    print("Iter. = n + 1 nodos (una aplicación de la fórmula por nodo). "
          "Error máx. = mayor error en toda la malla.")


def mostrar_malla_detalle(funcion, a, b, n):
    """Muestra nodo por nodo una malla pequeña (para explicar en el video)."""
    (nodos, derivadas, h), _ = derivar_en_malla(funcion["f"], a, b, n)
    print(f"\nDETALLE DE LA MALLA: [{a}, {b}] con n = {n} -> "
          f"h = (b - a)/n = {h:g}")
    titulo_aprox = "f'(x_i) aprox."
    titulo_exacta = "f'(x_i) exacta"
    print(f"{'i':>3} {'x_i':>12} {titulo_aprox:>18} "
          f"{titulo_exacta:>18} {'Error abs.':>14}")
    for i, (x, d) in enumerate(zip(nodos, derivadas)):
        exacto = evaluar_funcion(funcion["df"], x)
        print(f"{i:>3} {x:>12.6f} {d:>18.10f} {exacto:>18.10f} "
              f"{abs(exacto - d):>14.6e}")


def exportar_csv(filas, ruta, columnas):
    """Guarda las filas en un CSV (UTF-8, abre bien en Excel)."""
    carpeta = os.path.dirname(ruta)
    if carpeta:
        os.makedirs(carpeta, exist_ok=True)
    with open(ruta, "w", newline="", encoding="utf-8-sig") as archivo:
        escritor = csv.writer(archivo)
        escritor.writerow(columnas)
        for fila in filas:
            escritor.writerow(
                ["" if fila.get(c) is None else fila.get(c)
                 for c in columnas])
    print(f"  -> Archivo guardado: {ruta}  ({len(filas)} filas)")


# ----------------------------------------------------------------------
# 6. ENTRADA DE DATOS POR TECLADO
# ----------------------------------------------------------------------

def leer_numero(mensaje, por_defecto=None):
    """Pide un número real. Con Enter se usa el valor por defecto."""
    while True:
        texto = input(mensaje).strip().replace(",", ".")
        if texto == "" and por_defecto is not None:
            return por_defecto
        try:
            return float(texto)
        except ValueError:
            print("Entrada no válida. Ingrese un número, por ejemplo 0.1.")


def leer_lista(mensaje, convertir, por_defecto, positivos=True):
    """
    Pide varios valores separados por espacios o ';'. Con Enter se usa la
    lista por defecto.
    """
    while True:
        texto = input(mensaje).strip()
        if texto == "":
            return list(por_defecto)
        try:
            partes = texto.replace(";", " ").split()
            valores = [convertir(p.replace(",", ".")) for p in partes]
            if positivos and any(v <= 0 for v in valores):
                print("Todos los valores deben ser mayores que cero.")
                continue
            return valores
        except ValueError:
            print("Entrada no válida. Separe los valores con espacios.")


def leer_expresion(mensaje):
    """Pide una expresión y la valida al momento; repite hasta que sea válida."""
    while True:
        texto = input(mensaje).strip()
        try:
            compilar_expresion(texto)
            return texto
        except ValueError as error:
            print(f"Expresión no válida: {error}")


def elegir_funcion():
    """Muestra el catálogo y devuelve la función elegida ya compilada."""
    while True:
        print("\nFunciones disponibles:")
        for i, c in enumerate(CATALOGO, start=1):
            print(f"  {i}. f(x) = {c['f']:<20} f'(x) = {c['df']}")
        print(f"  {len(CATALOGO) + 1}. Escribir otra función")
        opcion = input("Elija una opción: ").strip()

        try:
            if opcion == str(len(CATALOGO) + 1):
                print("Ejemplos: x**2, x**3 - 2*x, sin(x) + x, exp(x), x^2")
                f_txt = leer_expresion("Ingrese la función f(x): ")
                print("Ingrese la derivada exacta (ej.: si f(x)=x**2, escriba 2*x).")
                df_txt = leer_expresion("Ingrese f'(x): ")
                x0 = leer_numero("Ingrese el punto x0: ")
                return preparar_funcion("personalizada", f_txt, df_txt,
                                        x0, x0 - 1.0, x0 + 1.0)
            c = CATALOGO[int(opcion) - 1]
            return preparar_funcion(c["nombre"], c["f"], c["df"],
                                    c["x0"], c["a"], c["b"])
        except (ValueError, IndexError) as error:
            print(f"Opción o expresión no válida: {error}")


def elegir_metodo():
    print("\nFórmula a usar:")
    print("  1. Central (método asignado, O(h^2))")
    print("  2. Hacia adelante (O(h))")
    print("  3. Hacia atrás (O(h))")
    opcion = input("Elija [Enter = central]: ").strip()
    return {"2": "adelante", "3": "atras"}.get(opcion, "central")


# ----------------------------------------------------------------------
# 7. OPCIONES DEL MENÚ
# ----------------------------------------------------------------------

def opcion_paso_a_paso(carpeta):
    funcion = elegir_funcion()
    metodo = elegir_metodo()
    x0 = leer_numero(f"Punto x0 [Enter = {funcion['x0']}]: ", funcion["x0"])
    try:
        evaluar_funcion(funcion["f"], x0)
        evaluar_funcion(funcion["df"], x0)
    except ValueError as error:
        print(f"\nError en los datos ingresados: {error}")
        return
    lista_h = leer_lista(
        "Valores de h separados por espacios [Enter = 0.1 0.01 0.001]: ",
        float, [0.1, 0.01, 0.001])

    filas = experimento_barrido_h(funcion, lista_h, metodo, x0)
    for i, fila in enumerate(filas, start=1):
        mostrar_paso_a_paso(fila, i)
    if filas:
        mostrar_tabla(filas)
        exportar_csv(filas, os.path.join(carpeta, "paso_a_paso.csv"),
                     COLUMNAS_BARRIDO)
    else:
        print("\nNo se generaron resultados. Revise los datos ingresados.")


def opcion_barrido_h(carpeta):
    funcion = elegir_funcion()
    metodo = elegir_metodo()
    print("\nTipo de barrido:")
    print("  1. Mitades: h = 1, 1/2, 1/4, ... (convergencia, 20 iteraciones)")
    print("  2. Potencias de 10: h = 1e-1 ... 1e-16 (estabilidad y redondeo)")
    if input("Elija [Enter = 1]: ").strip() == "2":
        lista_h, nombre = LISTA_H_POTENCIAS, "barrido_h_potencias10.csv"
    else:
        lista_h, nombre = LISTA_H_MITADES, "refinamiento_h_mitades.csv"

    filas = experimento_barrido_h(funcion, lista_h, metodo)
    if not filas:
        print("\nNo se generaron resultados.")
        return
    mostrar_tabla(filas, f"BARRIDO DE h - f(x) = {funcion['f_txt']}")
    resumen_barrido(filas, con_orden=(lista_h is LISTA_H_MITADES))
    exportar_csv(filas, os.path.join(carpeta, nombre), COLUMNAS_BARRIDO)


def opcion_malla(carpeta):
    funcion = elegir_funcion()
    metodo = elegir_metodo()
    a = leer_numero(f"Límite inferior a [Enter = {funcion['a']}]: ",
                    funcion["a"])
    b = leer_numero(f"Límite superior b [Enter = {funcion['b']}]: ",
                    funcion["b"])
    if b <= a:
        print("\nb debe ser mayor que a.")
        return
    lista_n = leer_lista(
        "Números de particiones n separados por espacios "
        "[Enter = 2, 4, ..., 65536]: ", int, LISTA_N)

    filas = experimento_malla(funcion, a, b, lista_n, metodo)
    if not filas:
        print("\nNo se generaron resultados.")
        return
    if min(lista_n) <= 10:
        mostrar_malla_detalle(funcion, a, b, min(lista_n))
    mostrar_tabla_malla(filas, f"MALLA - f(x) = {funcion['f_txt']}")
    resumen_malla(filas)
    exportar_csv(filas, os.path.join(carpeta, "malla_particiones.csv"),
                 COLUMNAS_MALLA)


def opcion_comparacion(carpeta):
    funcion = elegir_funcion()
    lista_h = leer_lista(
        "Valores de h separados por espacios [Enter = 1e-1 ... 1e-8]: ",
        float, LISTA_H_POTENCIAS[:8])
    filas = experimento_comparacion(funcion, lista_h)
    for metodo in ("adelante", "atras", "central"):
        parte = [r for r in filas if r["metodo"] == metodo]
        mostrar_tabla(parte, f"FÓRMULA {metodo.upper()} "
                      f"({METODOS[metodo]['orden']}) - "
                      f"f(x) = {funcion['f_txt']}")
    exportar_csv(filas, os.path.join(carpeta, "comparacion_formulas.csv"),
                 COLUMNAS_BARRIDO)


def resumen_barrido(filas, con_orden=False):
    """
    Datos clave para la discusión técnica de un barrido de h.
    El orden observado solo tiene sentido en el refinamiento por mitades
    (h >= 1e-6); con potencias de 10 el redondeo domina y daría valores
    sin significado, por eso 'con_orden' es False por defecto.
    """
    mejor = mejor_h(filas)
    print(f"\n  Menor error: {mejor['error_absoluto']:.3e} con "
          f"h = {mejor['h']:.3g}")
    conv = iteraciones_hasta_tolerancia(filas)
    if conv:
        print(f"  Error < {TOLERANCIA_CONVERGENCIA:g} desde la iteración "
              f"{conv['iteraciones']} (h = {conv['h']:.3g}, tiempo "
              f"acumulado {conv['tiempo_acum_s']:.3e} s)")
    else:
        print(f"  Ningún h alcanzó error < {TOLERANCIA_CONVERGENCIA:g}.")
    ordenes = [r["orden_observado"] for r in filas
               if con_orden and r["orden_observado"] is not None
               and r["error_absoluto"] > 1e-10]
    if ordenes:
        print(f"  Orden observado (zona sin redondeo): "
              f"{sum(ordenes) / len(ordenes):.2f}")


def resumen_malla(filas):
    """Datos clave para la discusión técnica de la malla."""
    p = pendiente_loglog([r["n"] for r in filas],
                         [r["tiempo_s"] for r in filas])
    if p is not None:
        print(f"\n  Tiempo ~ n^{p:.2f} (pendiente log-log; 1.0 = "
              "crecimiento lineal)")
    p_err = pendiente_loglog(
        [r["h"] for r in filas if r["error_max_malla"] > 1e-10],
        [r["error_max_malla"] for r in filas if r["error_max_malla"] > 1e-10])
    if p_err is not None:
        print(f"  Error máximo ~ h^{p_err:.2f} (zona sin redondeo)")


def modo_automatico(carpeta):
    """
    Corre todos los experimentos con las funciones del catálogo, sin pedir
    datos, y guarda los CSV en 'carpeta'. Es la forma de obtener las tablas
    y los datos de las gráficas de manera reproducible.
    """
    print("\nMODO AUTOMÁTICO - se ejecutan todos los experimentos.")
    todo_mitades, todo_potencias, todo_malla, todo_comparacion = [], [], [], []

    for c in CATALOGO:
        funcion = preparar_funcion(c["nombre"], c["f"], c["df"],
                                   c["x0"], c["a"], c["b"])
        print("\n" + "#" * 70)
        print(f"# f(x) = {c['f']}    x0 = {c['x0']}    "
              f"intervalo [{c['a']}, {c['b']}]")
        print("#" * 70)

        mitades = experimento_barrido_h(funcion, LISTA_H_MITADES)
        mostrar_tabla(mitades, "REFINAMIENTO: h = 1, 1/2, 1/4, ...")
        resumen_barrido(mitades, con_orden=True)

        potencias = experimento_barrido_h(funcion, LISTA_H_POTENCIAS)
        mostrar_tabla(potencias, "ESTABILIDAD: h = 1e-1 ... 1e-16")
        resumen_barrido(potencias)

        malla = experimento_malla(funcion, c["a"], c["b"], LISTA_N)
        mostrar_tabla_malla(malla)
        resumen_malla(malla)

        todo_mitades += mitades
        todo_potencias += potencias
        todo_malla += malla
        todo_comparacion += experimento_comparacion(
            funcion, LISTA_H_POTENCIAS[:8])

    print("\n" + "=" * 70)
    print("ARCHIVOS GENERADOS")
    exportar_csv(todo_mitades,
                 os.path.join(carpeta, "refinamiento_h_mitades.csv"),
                 COLUMNAS_BARRIDO)
    exportar_csv(todo_potencias,
                 os.path.join(carpeta, "barrido_h_potencias10.csv"),
                 COLUMNAS_BARRIDO)
    exportar_csv(todo_malla,
                 os.path.join(carpeta, "malla_particiones.csv"),
                 COLUMNAS_MALLA)
    exportar_csv(todo_comparacion,
                 os.path.join(carpeta, "comparacion_formulas.csv"),
                 COLUMNAS_BARRIDO)
    print("\nProceso finalizado correctamente.")


# ----------------------------------------------------------------------
# 8. PROGRAMA PRINCIPAL
# ----------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Diferencias finitas para aproximar derivadas.")
    parser.add_argument("--auto", action="store_true",
                        help="ejecuta todos los experimentos sin menú")
    parser.add_argument("--salida", default=CARPETA_RESULTADOS,
                        help="carpeta donde se guardan los CSV")
    args = parser.parse_args()

    if args.auto:
        modo_automatico(args.salida)
        return

    print("=" * 68)
    print("MÉTODO DE DIFERENCIAS FINITAS - DIFERENCIA CENTRAL")
    print("Aproximación numérica de la primera derivada")
    print("=" * 68)

    opciones = {
        "1": opcion_paso_a_paso,
        "2": opcion_barrido_h,
        "3": opcion_malla,
        "4": opcion_comparacion,
    }
    while True:
        print("\nMENÚ")
        print("  1. Cálculo paso a paso (función, x0 y h a elección)")
        print("  2. Experimento: barrido de h (convergencia y estabilidad)")
        print("  3. Experimento: malla de n particiones (tiempo vs n)")
        print("  4. Comparar fórmulas: adelante, atrás y central")
        print("  5. Ejecutar TODO automáticamente (genera los CSV)")
        print("  0. Salir")
        opcion = input("Elija una opción: ").strip()

        if opcion == "0":
            print("Programa finalizado.")
            break
        elif opcion == "5":
            modo_automatico(args.salida)
        elif opcion in opciones:
            opciones[opcion](args.salida)
        else:
            print("Opción no válida.")


if __name__ == "__main__":
    try:
        main()
    except (KeyboardInterrupt, EOFError):
        # Ctrl+C o fin de la entrada: se sale sin mostrar un error técnico.
        print("\nPrograma finalizado.")

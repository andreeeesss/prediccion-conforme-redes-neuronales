"""
Clasificación selectiva con control estadístico del riesgo (marco Learn then Test).

Versión reutilizable e independiente del modelo del algoritmo empleado en los
notebooks del TFG «Predicción conforme en redes neuronales». Solo necesita, para
cada observación, la confianza del modelo (probabilidad máxima) y si la
predicción fue correcta, por lo que sirve para cualquier clasificador.

Idea:
    1. Con un conjunto de calibración independiente del de entrenamiento, para cada
       umbral candidato λ se cuentan las predicciones aceptadas n(λ) (confianza ≥ λ)
       y los errores entre ellas k(λ).
    2. Se calcula una cota superior binomial (Clopper-Pearson) del riesgo selectivo
       con nivel δ: el valor r que cumple P(Bin(n(λ), r) ≤ k(λ)) = δ.
    3. Se recorren los umbrales de mayor a menor y se elige el más permisivo tal que
       la cota no supera α para él ni para ningún umbral más exigente.

Garantía: con probabilidad al menos 1 - δ sobre el conjunto de calibración, el riesgo
entre las predicciones aceptadas no supera α.

Autor: Andrés Murillo Salguero
"""

from __future__ import annotations

import numpy as np
from scipy.stats import beta


def cota_superior_riesgo(errores: int, aceptadas: int, delta: float) -> float:
    """Cota superior binomial (Clopper-Pearson unilateral) del riesgo selectivo.

    Resuelve P(Bin(aceptadas, r) <= errores) = delta en r.
    """
    if aceptadas <= 0:
        return 1.0
    if errores >= aceptadas:
        return 1.0
    return float(beta.ppf(1 - delta, errores + 1, aceptadas - errores))


def calibrar_umbral(
    confianza_cal: np.ndarray,
    acierto_cal: np.ndarray,
    alpha: float = 0.1,
    delta: float = 0.1,
    n_min: int = 30,
    n_rejilla: int = 2000,
) -> float:
    """Elige el umbral de confianza con el procedimiento de secuencia fija de Learn then Test.

    Parámetros
    ----------
    confianza_cal : confianza del modelo en cada observación de calibración.
    acierto_cal   : True si la predicción de esa observación es correcta.
    alpha         : riesgo máximo admitido entre las predicciones aceptadas.
    delta         : probabilidad máxima de que la garantía falle.
    n_min         : mínimo de observaciones aceptadas para considerar un umbral.
    n_rejilla     : número de umbrales candidatos en [0, 1].

    Devuelve
    --------
    El umbral λ̂. Si ningún umbral cumple la condición devuelve np.inf
    (el sistema se abstiene siempre).
    """
    confianza_cal = np.asarray(confianza_cal, dtype=float)
    error_cal = ~np.asarray(acierto_cal, dtype=bool)

    lambdas = np.linspace(0.0, 1.0, n_rejilla)
    umbral = np.inf
    for lam in lambdas[::-1]:  # del más exigente al más permisivo
        aceptadas = confianza_cal >= lam
        n_lam = int(aceptadas.sum())
        if n_lam < n_min:
            continue
        k_lam = int(error_cal[aceptadas].sum())
        if cota_superior_riesgo(k_lam, n_lam, delta) > alpha:
            break
        umbral = lam
    return umbral


def evaluar(confianza: np.ndarray, acierto: np.ndarray, umbral: float) -> dict:
    """Métricas de la regla selectiva sobre un conjunto de evaluación independiente."""
    confianza = np.asarray(confianza, dtype=float)
    acierto = np.asarray(acierto, dtype=bool)
    aceptadas = confianza >= umbral
    n_acept = int(aceptadas.sum())
    n_rech = int((~aceptadas).sum())
    return {
        "cobertura": n_acept / len(confianza),
        "exactitud_selectiva": acierto[aceptadas].mean() if n_acept else float("nan"),
        "riesgo_selectivo": (~acierto[aceptadas]).mean() if n_acept else float("nan"),
        "error_en_rechazadas": (~acierto[~aceptadas]).mean() if n_rech else float("nan"),
        "exactitud_sin_abstencion": acierto.mean(),
    }


if __name__ == "__main__":
    # Ejemplo con datos simulados: un clasificador cuya probabilidad de acierto crece con la confianza.
    rng = np.random.default_rng(198)
    n_cal, n_eval = 1000, 9000
    conf = rng.beta(2, 1.5, n_cal + n_eval)
    acierto = rng.random(n_cal + n_eval) < conf

    lam = calibrar_umbral(conf[:n_cal], acierto[:n_cal], alpha=0.1, delta=0.1)
    print(f"Umbral calibrado: {lam:.4f}")
    for nombre, valor in evaluar(conf[n_cal:], acierto[n_cal:], lam).items():
        print(f"{nombre:>26}: {valor:.4f}")

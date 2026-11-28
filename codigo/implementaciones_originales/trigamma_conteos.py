"""Trigamma real positiva por recurrencia y expansión a precisión de máquina.

NIST DLMF5.15.E5 y5.15.E8. Comparada independientemente con SciPy.
NumExpr es opcional: solo evita temporales; no modifica la pérdida estadística.
"""
import numpy as np
try:
    import numexpr as ne
    ne.set_num_threads(1)
except ImportError:
    ne = None

POLYNOMIAL = "r+r2/2+r*r2*(1/6+r2*(-1/30+r2*(1/42+r2*(-1/30+r2*(5/66+r2*(-691/2730+r2*(7/6+r2*(-3617/510))))))))"
EXPRESSION = POLYNOMIAL + "+1/(x*x)" + "".join(f"+1/((x+{j})*(x+{j}))" for j in range(1, 8))


def trigamma(x):
    x = np.asarray(x, dtype=float)
    r = 1/(x+8)
    r2 = r*r
    if ne is not None:
        return ne.evaluate(EXPRESSION, local_dict={"x": x, "r": r, "r2": r2}, optimization="moderate")
    p = 1/6+r2*(-1/30+r2*(1/42+r2*(-1/30+r2*(5/66+r2*(-691/2730+r2*(7/6+r2*(-3617/510)))))))
    value = r+r2/2+r*r2*p
    for j in range(8):
        a = 1/(x+j)
        value += a*a
    return value

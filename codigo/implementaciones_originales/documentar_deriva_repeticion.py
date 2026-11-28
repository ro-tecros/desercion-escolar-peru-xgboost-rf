"""Separa evidencia descriptiva, documento institucional e hipótesis explicativa."""
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "resultados_modelamiento_s2/mejora_bibliografica_20261126"
REPETITION = OUT / "estabilidad_temporal_v1/distribucion_repeticion_por_anio.csv"
TARGET = OUT / "estabilidad_temporal_v1/distribucion_respuesta_por_anio.csv"

def main():
    repetition = pd.read_csv(REPETITION, sep=";")
    target = pd.read_csv(TARGET, sep=";")
    table = repetition.merge(target[["año", "media_tasa_pp", "fraccion_ceros"]], on="año", validate="one_to_one")
    table.to_csv(OUT / "deriva_repeticion_y_respuesta.csv", sep=";", index=False, encoding="utf-8-sig")
    lines = ["CAMBIO DE DISTRIBUCIÓN DE REPETICIÓN Y RESPUESTA", "",
        "Secundaria; unidad servicio-grado-año. Conteos de la misma fuente y cohortes del experimento.",
        table.round(6).to_string(index=False), "",
        "La razón agregada repetidores/matrículas cae de3,7783% en2020 a0,4825% en2021. "
        "Los grupos sin repetidores pasan de59,66% a88,73%. En2022 y2023 la repetición sigue muy por debajo de la etapa anterior.",
        "La tasa media de no matrícula al año siguiente también cambia y no sigue una caída monótona: pasa de2,1872pp en2020 a2,7324pp en2021.", "",
        "MINEDU informó el12 de octubre de2020 que la promoción guiada permitiría avanzar al grado siguiente en2021. "
        "Su documentación posterior aborda la regularización de esa situación para2020,2021 y2022. "
        "El diccionario local también advierte un tratamiento particular del egreso en esos años.",
        "La coincidencia temporal ofrece una hipótesis para el cambio de relación predictiva. "
        "Estos cuadros no prueban que la política causara toda la caída de repetición o del rendimiento del modelo, ni distinguen revisiones de registro de cambios reales.",
        "Una asociación encontrada antes de2020 no asegura estabilidad posterior. Los resultados deben reportarse por año y régimen, conservando los periodos adversos. "
        "La razón de conteos no se presenta como seguimiento de personas únicas a través de los años.", "",
        "Fuentes institucionales primarias:",
        "MINEDU(2020), Minedu aprueba orientaciones para la evaluación del desempeño escolar2020:",
        "https://www.gob.pe/institucion/minedu/noticias/306771-minedu-apruebaorientaciones-para-la-evaluacion-del-desempeno-escolar-2020",
        "MINEDU, Orientaciones para la regularización de la Promoción Guiada en Educación Básica(2020,2021 y2022):",
        "https://cdn.www.gob.pe/uploads/document/file/7167912/6147081-20241031_14578_promocion_guiada.pdf?v=1730755255", "",
        "Evidencia local: distribucion_repeticion_por_anio.csv y distribucion_respuesta_por_anio.csv, generados por auditar_estabilidad_temporal.py. "
        "Fuente original, claves e índices contrastados contra los hashes del protocolo."]
    path = OUT / "DERIVA_Y_PROMOCION_GUIADA.txt"
    path.write_text("\n".join(lines)+"\n", encoding="utf-8")
    print(path, flush=True)

if __name__ == "__main__":
    main()

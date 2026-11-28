"""Compatibilidad con columnas numéricas sin observaciones para HistGBM.

El descarte se aprende solo en ajuste. Una columna constante con valores
observados se conserva, incluida su señal de ausencia. No se imputa el target.
"""

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.utils.validation import check_is_fitted


class DropEmptyNumericFeatures(TransformerMixin, BaseEstimator):
    def fit(self, x, y=None):
        if not isinstance(x, pd.DataFrame):
            raise TypeError("Se requiere DataFrame para preservar categorías y nombres.")
        self.feature_names_in_ = np.asarray(x.columns, dtype=object)
        self.n_features_in_ = len(x.columns)
        self.empty_columns_ = [c for c in x if pd.api.types.is_numeric_dtype(x[c]) and x[c].isna().all()]
        self.retained_columns_ = [c for c in x if c not in self.empty_columns_]
        if not self.retained_columns_:
            raise ValueError("No queda ninguna entrada observada para ajustar.")
        return self

    def transform(self, x):
        check_is_fitted(self, "retained_columns_")
        if list(x.columns) != list(self.feature_names_in_):
            raise ValueError("El esquema de entrada cambió respecto al ajuste.")
        return x.loc[:, self.retained_columns_].copy()

    def get_feature_names_out(self, input_features=None):
        check_is_fitted(self, "retained_columns_")
        return np.asarray(self.retained_columns_, dtype=object)

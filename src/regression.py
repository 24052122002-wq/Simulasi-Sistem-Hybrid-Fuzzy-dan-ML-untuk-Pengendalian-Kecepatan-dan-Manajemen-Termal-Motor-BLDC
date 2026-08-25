import os
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.linear_model import LinearRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PolynomialFeatures
from sklearn.metrics import (
    r2_score,
    mean_absolute_error,
    mean_squared_error
)


class RegressionAnalysis:

    def __init__(self):

        self.model = None

    # =====================================================
    # Linear Regression
    # =====================================================

    def linear(self, df, x, y):

        X = df[[x]]

        Y = df[y]

        self.model = LinearRegression()

        self.model.fit(X, Y)

        pred = self.model.predict(X)

        return pred

    # =====================================================
    # Polynomial Regression
    # =====================================================

    def polynomial(self,
                   df,
                   x,
                   y,
                   degree=2):

        X = df[[x]]

        Y = df[y]

        self.model = Pipeline([

            ("poly", PolynomialFeatures(degree)),

            ("linear", LinearRegression())

        ])

        self.model.fit(X, Y)

        pred = self.model.predict(X)

        return pred

    # =====================================================
    # Multiple Regression
    # =====================================================

    def multiple(self,
                 df,
                 x_columns,
                 y):

        X = df[x_columns]

        Y = df[y]

        self.model = LinearRegression()

        self.model.fit(X, Y)

        pred = self.model.predict(X)

        return pred

    # =====================================================
    # Evaluasi Model
    # =====================================================

    def evaluate(self,
                 y_true,
                 y_pred):

        r2 = r2_score(
            y_true,
            y_pred
        )

        mae = mean_absolute_error(
            y_true,
            y_pred
        )

        rmse = np.sqrt(

            mean_squared_error(

                y_true,

                y_pred

            )

        )

        # menghindari pembagian nol

        y_true = np.array(y_true)

        y_pred = np.array(y_pred)

        mask = y_true != 0

        if mask.sum() > 0:

            mape = np.mean(

                np.abs(

                    (y_true[mask] - y_pred[mask])

                    / y_true[mask]

                )

            ) * 100

        else:

            mape = np.nan

        hasil = {

            "R2": r2,

            "MAE": mae,

            "RMSE": rmse,

            "MAPE": mape

        }

        return hasil

    # =====================================================
    # Plot
    # =====================================================

    def plot(self,
             df,
             x,
             y,
             pred,
             filename):

        os.makedirs(

            os.path.dirname(filename),

            exist_ok=True

        )

        urut = np.argsort(df[x])

        x_sort = df[x].values[urut]

        y_sort = pred[urut]

        plt.figure(figsize=(8,5))

        plt.scatter(

            df[x],

            df[y],

            label="Data"

        )

        plt.plot(

            x_sort,

            y_sort,

            linewidth=2,

            label="Regression"

        )

        plt.xlabel(x)

        plt.ylabel(y)

        plt.grid(True)

        plt.legend()

        plt.tight_layout()

        plt.savefig(

            filename,

            dpi=300

        )

        plt.close()

    # =====================================================
    # Save Model
    # =====================================================

    def save_model(self,
                   filename):

        os.makedirs(

            os.path.dirname(filename),

            exist_ok=True

        )

        joblib.dump(

            self.model,

            filename

        )

    # =====================================================
    # Load Model
    # =====================================================

    def load_model(self,
                   filename):

        self.model = joblib.load(filename)

        return self.model

    # =====================================================
    # Predict Data Baru
    # =====================================================

    def predict(self,
                x):

        if self.model is None:

            raise Exception(

                "Model belum dilatih."

            )

        return self.model.predict(x)

    # =====================================================
    # Ringkasan Model
    # =====================================================

    def summary(self,
                hasil):

        print()

        print("========== HASIL REGRESI ==========")

        for k, v in hasil.items():

            print(f"{k:10s}: {v:.5f}")

        print("===================================")
        
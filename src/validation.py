import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.metrics import (
    mean_squared_error,
    mean_absolute_error,
    r2_score
)


class Validation:

    """
    =====================================================
    Thermal Model Validation
    =====================================================
    """

    def __init__(self):

        self.result = None

        self.metric = {}

    # =====================================================
    # Evaluate Prediction
    # =====================================================

    def evaluate(

            self,

            result

    ):

        self.result = result.copy()

        actual = self.result["Temperatur"].values

        pred = self.result["PredictedTemperature"].values

        # ---------------------------------------------
        # RMSE
        # ---------------------------------------------

        rmse = np.sqrt(

            mean_squared_error(

                actual,

                pred

            )

        )

        # ---------------------------------------------
        # MAE
        # ---------------------------------------------

        mae = mean_absolute_error(

            actual,

            pred

        )

        # ---------------------------------------------
        # MAPE (aman terhadap pembagian nol)
        # ---------------------------------------------

        mask = actual != 0

        if np.sum(mask) > 0:

            mape = np.mean(

                np.abs(

                    (actual[mask] - pred[mask])

                    /

                    actual[mask]

                )

            ) * 100

        else:

            mape = np.nan

        # ---------------------------------------------
        # R²
        # ---------------------------------------------

        r2 = r2_score(

            actual,

            pred

        )

        self.metric = {

            "RMSE": rmse,

            "MAE": mae,

            "MAPE": mape,

            "R2": r2

        }

        # ---------------------------------------------
        # Tambahkan kolom evaluasi
        # ---------------------------------------------

        self.result["Residual"] = (

            actual -

            pred

        )

        self.result["AbsoluteError"] = np.abs(

            self.result["Residual"]

        )

        mask_series = self.result["Temperatur"] != 0

        self.result["ErrorPercent"] = np.nan

        self.result.loc[mask_series, "ErrorPercent"] = (

            self.result.loc[mask_series, "AbsoluteError"]

            /

            self.result.loc[mask_series, "Temperatur"]

        ) * 100

        self.result["SquaredError"] = (

            self.result["Residual"] ** 2

        )

        return self.metric

    # =====================================================
    # Score
    # =====================================================

    def score(self):

        return self.metric

    # =====================================================
    # Summary
    # =====================================================

    def summary(self):

        if len(self.metric) == 0:

            print("Belum ada hasil validasi.")

            return

        print()

        print("=" * 60)

        print("MODEL VALIDATION")

        print("=" * 60)

        print(f"RMSE       : {self.metric['RMSE']:.5f}")

        print(f"MAE        : {self.metric['MAE']:.5f}")

        print(f"MAPE       : {self.metric['MAPE']:.3f} %")

        print(f"R²         : {self.metric['R2']:.5f}")

        print("=" * 60)

    # =====================================================
    # Save Prediction
    # =====================================================

    def save(

            self,

            filename

    ):

        if self.result is None:

            raise Exception(

                "Belum ada hasil validasi."

            )

        os.makedirs(

            os.path.dirname(filename),

            exist_ok=True

        )

        self.result.to_csv(

            filename,

            index=False

        )

    # =====================================================
    # Save Excel
    # =====================================================

    def save_excel(

            self,

            filename

    ):

        if self.result is None:

            raise Exception(

                "Belum ada hasil validasi."

            )

        os.makedirs(

            os.path.dirname(filename),

            exist_ok=True

        )

        self.result.to_excel(

            filename,

            index=False

        )

    # =====================================================
    # Save Metric
    # =====================================================

    def save_metric(

            self,

            filename

    ):

        if len(self.metric) == 0:

            raise Exception(

                "Belum ada hasil validasi."

            )

        os.makedirs(

            os.path.dirname(filename),

            exist_ok=True

        )

        df = pd.DataFrame(

            [self.metric]

        )

        df.to_csv(

            filename,

            index=False

        )

    # =====================================================
    # Plot Actual vs Prediction
    # =====================================================

    def plot(

            self,

            filename

    ):

        if self.result is None:

            raise Exception(

                "Belum ada hasil validasi."

            )

        os.makedirs(

            os.path.dirname(filename),

            exist_ok=True

        )

        plt.figure(figsize=(12,5))

        plt.plot(

            self.result["Time_s"],

            self.result["Temperatur"],

            linewidth=2,

            label="Actual"

        )

        plt.plot(

            self.result["Time_s"],

            self.result["PredictedTemperature"],

            linewidth=2,

            label="Prediction"

        )

        plt.xlabel("Time (s)")

        plt.ylabel("Temperature (°C)")

        plt.title("Actual vs Predicted Temperature")

        plt.grid(True)

        plt.legend()

        plt.tight_layout()

        plt.savefig(

            filename,

            dpi=300

        )

        plt.close()

    # =====================================================
    # Scatter Plot
    # =====================================================

    def scatter(

            self,

            filename

    ):

        if self.result is None:

            raise Exception(

                "Belum ada hasil validasi."

            )

        os.makedirs(

            os.path.dirname(filename),

            exist_ok=True

        )

        actual = self.result["Temperatur"]

        pred = self.result["PredictedTemperature"]

        minimum = min(

            actual.min(),

            pred.min()

        )

        maximum = max(

            actual.max(),

            pred.max()

        )

        plt.figure(figsize=(6,6))

        plt.scatter(

            actual,

            pred,

            alpha=0.7

        )

        plt.plot(

            [minimum, maximum],

            [minimum, maximum],

            'r--',

            linewidth=2

        )

        plt.xlabel("Actual Temperature (°C)")

        plt.ylabel("Predicted Temperature (°C)")

        plt.title("Prediction Scatter")

        plt.grid(True)

        plt.tight_layout()

        plt.savefig(

            filename,

            dpi=300

        )

        plt.close()

    # =====================================================
    # Residual Plot
    # =====================================================

    def residual_plot(

            self,

            filename

    ):

        if self.result is None:

            raise Exception(

                "Belum ada hasil validasi."

            )

        os.makedirs(

            os.path.dirname(filename),

            exist_ok=True

        )

        plt.figure(figsize=(12,4))

        plt.plot(

            self.result["Time_s"],

            self.result["Residual"],

            linewidth=1.5

        )

        plt.axhline(

            0,

            color="red",

            linestyle="--"

        )

        plt.xlabel("Time (s)")

        plt.ylabel("Residual (°C)")

        plt.title("Residual Error")

        plt.grid(True)

        plt.tight_layout()

        plt.savefig(

            filename,

            dpi=300

        )

        plt.close()

    # =====================================================
    # Residual Histogram
    # =====================================================

    def residual_histogram(

            self,

            filename

    ):

        if self.result is None:

            raise Exception(

                "Belum ada hasil validasi."

            )

        os.makedirs(

            os.path.dirname(filename),

            exist_ok=True

        )

        plt.figure(figsize=(7,5))

        plt.hist(

            self.result["Residual"],

            bins=25,

            edgecolor="black"

        )

        plt.xlabel("Residual (°C)")

        plt.ylabel("Frequency")

        plt.title("Residual Distribution")

        plt.grid(True)

        plt.tight_layout()

        plt.savefig(

            filename,

            dpi=300

        )

        plt.close()
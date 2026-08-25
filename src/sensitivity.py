import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.metrics import (
    mean_squared_error,
    mean_absolute_error,
    r2_score
)

from src.thermal_model import ThermalModel


class SensitivityAnalysis:

    """
    ============================================================
    Sensitivity Analysis
    Thermal Model BLDC Motor
    ============================================================

    Menguji sensitivitas parameter:

    - mass
    - cp
    - area
    - h0
    - kh
    - k_torque

    terhadap perubahan temperatur hasil simulasi.
    ============================================================
    """

    def __init__(self):

        self.parameter = {}

        self.result = None

    # ==========================================================
    # Load Parameter Optimasi
    # ==========================================================

    def load_parameter(
            self,
            filename
    ):

        df = pd.read_csv(filename)

        self.parameter = {

            "mass": float(df["mass"].iloc[0]),

            "cp": float(df["cp"].iloc[0]),

            "area": float(df["area"].iloc[0]),

            "h0": float(df["h0"].iloc[0]),

            "kh": float(df["kh"].iloc[0]),

            "k_torque": float(df["k_torque"].iloc[0])

        }

        return self.parameter

    # ==========================================================
    # Simulasi Thermal
    # ==========================================================

    def simulate(

            self,

            motor,

            cooling,

            parameter

    ):

        model = ThermalModel(

            mass=parameter["mass"],

            cp=parameter["cp"],

            area=parameter["area"],

            ambient_temp=motor["Temperatur"].min(),

            h0=parameter["h0"],

            kh=parameter["kh"],

            k_torque=parameter["k_torque"]

        )

        result = model.simulate(

            motor,

            cooling,

            dt=1

        )

        actual = result["Temperatur"]

        pred = result["PredictedTemperature"]

        rmse = np.sqrt(

            mean_squared_error(

                actual,

                pred

            )

        )

        mae = mean_absolute_error(

            actual,

            pred

        )

        r2 = r2_score(

            actual,

            pred

        )

        return {

            "RMSE": rmse,

            "MAE": mae,

            "R2": r2

        }

    # ==========================================================
    # Sensitivity Analysis
    # ==========================================================

    def analyze(

            self,

            motor,

            cooling

    ):

        if len(self.parameter) == 0:

            raise Exception(

                "Parameter belum dimuat."

            )

        parameter_list = [

            "mass",

            "cp",

            "area",

            "h0",

            "kh",

            "k_torque"

        ]

        variation = [

            -0.20,

            -0.10,

            0.00,

            0.10,

            0.20

        ]

        hasil = []

        # ---------------------------------------------
        # Loop seluruh parameter
        # ---------------------------------------------

        for param in parameter_list:

            base_parameter = self.parameter.copy()

            nilai_awal = base_parameter[param]

            # -----------------------------------------
            # Ubah parameter
            # -----------------------------------------

            for var in variation:

                new_parameter = base_parameter.copy()

                new_parameter[param] = nilai_awal * (

                    1 + var

                )

                metric = self.simulate(

                    motor,

                    cooling,

                    new_parameter

                )

                hasil.append({

                    "Parameter": param,

                    "Variation(%)": var * 100,

                    "Value": new_parameter[param],

                    "RMSE": metric["RMSE"],

                    "MAE": metric["MAE"],

                    "R2": metric["R2"]

                })

        self.result = pd.DataFrame(

            hasil

        )

        return self.result

    # ==========================================================
    # Summary
    # ==========================================================

    def summary(self):

        if self.result is None:

            raise Exception(

                "Sensitivity belum dijalankan."

            )

        print()

        print("=" * 70)

        print("SENSITIVITY ANALYSIS")

        print("=" * 70)

        print(self.result)

        print("=" * 70)

    # ==========================================================
    # Plot RMSE
    # ==========================================================

    def plot(

            self,

            folder

    ):

        if self.result is None:

            raise Exception(

                "Sensitivity belum dijalankan."

            )

        os.makedirs(

            folder,

            exist_ok=True

        )

        parameter_list = self.result["Parameter"].unique()

        for param in parameter_list:

            df = self.result[

                self.result["Parameter"] == param

            ]

            plt.figure(figsize=(7,5))

            plt.plot(

                df["Variation(%)"],

                df["RMSE"],

                marker="o",

                linewidth=2,

                label="RMSE"

            )

            plt.xlabel("Parameter Variation (%)")

            plt.ylabel("RMSE")

            plt.title(

                f"Sensitivity of {param}"

            )

            plt.grid(True)

            plt.legend()

            plt.tight_layout()

            plt.savefig(

                os.path.join(

                    folder,

                    f"{param}.png"

                ),

                dpi=300

            )

            plt.close()

        # ---------------------------------------
        # Plot gabungan
        # ---------------------------------------

        plt.figure(figsize=(10,6))

        for param in parameter_list:

            df = self.result[

                self.result["Parameter"] == param

            ]

            plt.plot(

                df["Variation(%)"],

                df["RMSE"],

                marker="o",

                linewidth=2,

                label=param

            )

        plt.xlabel("Variation (%)")

        plt.ylabel("RMSE")

        plt.title("Sensitivity Analysis")

        plt.grid(True)

        plt.legend()

        plt.tight_layout()

        plt.savefig(

            os.path.join(

                folder,

                "sensitivity_plot.png"

            ),

            dpi=300

        )

        plt.close()

    # ==========================================================
    # Save CSV
    # ==========================================================

    def save(

            self,

            filename

    ):

        if self.result is None:

            raise Exception(

                "Sensitivity belum dijalankan."

            )

        os.makedirs(

            os.path.dirname(filename),

            exist_ok=True

        )

        self.result.to_csv(

            filename,

            index=False

        )

    # ==========================================================
    # Save Excel
    # ==========================================================

    def save_excel(

            self,

            filename

    ):

        if self.result is None:

            raise Exception(

                "Sensitivity belum dijalankan."

            )

        os.makedirs(

            os.path.dirname(filename),

            exist_ok=True

        )

        self.result.to_excel(

            filename,

            index=False

        )
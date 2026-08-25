import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from scipy.optimize import least_squares
from sklearn.metrics import (
    mean_squared_error,
    mean_absolute_error,
    r2_score
)

from src.thermal_model import ThermalModel


class ParameterOptimizer:

    """
    ==========================================================
        Thermal Parameter Optimization
        Golden Motor HPM10KA 48V 10kW
    ==========================================================
    """

    def __init__(self):

        self.best_parameter = {}

        self.history = []

        self.result = None

    # ======================================================
    # Objective Function
    # ======================================================

    def objective(

            self,

            x,

            motor_df,

            cooling_df

    ):

        mass, cp, area, h0, kh, k_torque = x

        ambient = float(
            motor_df["Temperatur"].min()
        )

        model = ThermalModel(

            mass=mass,

            cp=cp,

            area=area,

            ambient_temp=ambient,

            h0=h0,

            kh=kh,

            k_torque=k_torque

        )

        sim = model.simulate(

            motor_df,

            cooling_df,

            dt=1

        )

        actual = sim["Temperatur"].values

        pred = sim["PredictedTemperature"].values

        residual = actual - pred

        rmse = np.sqrt(
            mean_squared_error(
                actual,
                pred
            )
        )

        self.history.append(rmse)

        return residual

    # ======================================================
    # OPTIMIZATION
    # ======================================================

    def optimize(

            self,

            motor_df,

            cooling_df

    ):

        print("\nOptimasi parameter thermal model...")

        # -------------------------------
        # Initial Guess
        # -------------------------------

        x0 = [

            17.0,      # mass (kg)

            600.0,     # cp (J/kg.K)

            0.38,      # area (m2)

            8.0,       # h0

            40.0,      # kh

            0.45       # k_torque

        ]

        # -------------------------------
        # Lower Bound
        # -------------------------------

        lower = [

            15.0,

            400.0,

            0.20,

            2.0,

            5.0,

            0.20

        ]

        # -------------------------------
        # Upper Bound
        # -------------------------------

        upper = [

            25.0,

            900.0,

            0.80,

            30.0,

            100.0,

            1.00

        ]

        # -------------------------------
        # Least Squares Optimization
        # -------------------------------

        solution = least_squares(

            self.objective,

            x0,

            bounds=(lower, upper),

            args=(

                motor_df,

                cooling_df

            ),

            verbose=1

        )

        mass, cp, area, h0, kh, k_torque = solution.x

        # -------------------------------
        # Bangun model terbaik
        # -------------------------------

        model = ThermalModel(

            mass=mass,

            cp=cp,

            area=area,

            ambient_temp=float(

                motor_df["Temperatur"].min()

            ),

            h0=h0,

            kh=kh,

            k_torque=k_torque

        )

        self.result = model.simulate(

            motor_df,

            cooling_df,

            dt=1

        )

        actual = self.result["Temperatur"]

        pred = self.result["PredictedTemperature"]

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

        self.best_parameter = {

            "mass": mass,

            "cp": cp,

            "area": area,

            "h0": h0,

            "kh": kh,

            "k_torque": k_torque,

            "RMSE": rmse,

            "MAE": mae,

            "R2": r2

        }

        print("Optimasi selesai.")

        return self.best_parameter

    # ======================================================
    # SUMMARY
    # ======================================================

    def summary(self):

        if len(self.best_parameter) == 0:

            print("Belum ada hasil optimasi.")

            return

        print()

        print("=" * 60)

        print("OPTIMIZATION RESULT")

        print("=" * 60)

        print(f"Mass             : {self.best_parameter['mass']:.4f} kg")

        print(f"Cp               : {self.best_parameter['cp']:.4f} J/kg.K")

        print(f"Area             : {self.best_parameter['area']:.4f} m²")

        print(f"h0               : {self.best_parameter['h0']:.4f}")

        print(f"kh               : {self.best_parameter['kh']:.4f}")

        print(f"k_torque         : {self.best_parameter['k_torque']:.4f}")

        print("-" * 60)

        print(f"RMSE             : {self.best_parameter['RMSE']:.5f}")

        print(f"MAE              : {self.best_parameter['MAE']:.5f}")

        print(f"R²               : {self.best_parameter['R2']:.5f}")

        print("=" * 60)

    # ======================================================
    # SAVE PARAMETER
    # ======================================================

    def save(

            self,

            filename

    ):

        if len(self.best_parameter) == 0:

            raise Exception("Optimasi belum dijalankan.")

        os.makedirs(

            os.path.dirname(filename),

            exist_ok=True

        )

        pd.DataFrame(

            [self.best_parameter]

        ).to_csv(

            filename,

            index=False

        )

    # ======================================================
    # SAVE HISTORY
    # ======================================================

    def save_history(

            self,

            filename

    ):

        if len(self.history) == 0:

            return

        os.makedirs(

            os.path.dirname(filename),

            exist_ok=True

        )

        pd.DataFrame({

            "Iteration": np.arange(

                1,

                len(self.history)+1

            ),

            "RMSE": self.history

        }).to_csv(

            filename,

            index=False

        )

    # ======================================================
    # PLOT OPTIMIZATION HISTORY
    # ======================================================

    def plot(

            self,

            filename

    ):

        if len(self.history) == 0:

            return

        os.makedirs(

            os.path.dirname(filename),

            exist_ok=True

        )

        plt.figure(figsize=(8,5))

        plt.plot(

            self.history,

            linewidth=2

        )

        plt.xlabel("Iteration")

        plt.ylabel("RMSE")

        plt.title("Optimization History")

        plt.grid(True)

        plt.tight_layout()

        plt.savefig(

            filename,

            dpi=300

        )

        plt.close()
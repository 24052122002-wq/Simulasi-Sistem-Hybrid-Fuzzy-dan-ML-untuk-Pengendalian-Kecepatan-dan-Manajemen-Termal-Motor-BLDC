import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from scipy.optimize import curve_fit


class CoolingIdentification:

    def __init__(self):
        self.parameter = {}

    # -----------------------------------------

    def cooling_model(
        self,
        t,
        Ta,
        T0,
        k
    ):

        return Ta + (T0-Ta)*np.exp(-k*t)

    # -----------------------------------------

    def fit(
        self,
        df,
        time_column="Time_s",
        temp_column="Suhu"
    ):

        t = df[time_column].values

        T = df[temp_column].values

        Ta0 = np.min(T)

        T00 = T[0]

        k0 = 0.001

        popt, _ = curve_fit(

            self.cooling_model,

            t,

            T,

            p0=[Ta0, T00, k0],

            maxfev=20000

        )

        Ta, T0, k = popt

        tau = 1.0/k

        self.parameter = {

            "Ambient": Ta,

            "Initial": T0,

            "CoolingCoefficient": k,

            "TimeConstant": tau

        }

        return self.parameter

    # -----------------------------------------

    def predict(
        self,
        t
    ):

        return self.cooling_model(

            t,

            self.parameter["Ambient"],

            self.parameter["Initial"],

            self.parameter["CoolingCoefficient"]

        )

    # -----------------------------------------

    def plot(
        self,
        df,
        filename
    ):

        os.makedirs(

            os.path.dirname(filename),

            exist_ok=True

        )

        t = df["Time_s"].values

        T = df["Suhu"].values

        pred = self.predict(t)

        plt.figure(figsize=(8,5))

        plt.plot(
            t,
            T,
            label="Eksperimen"
        )

        plt.plot(
            t,
            pred,
            linewidth=2,
            label="Model"
        )

        plt.xlabel("Time (s)")

        plt.ylabel("Temperature (°C)")

        plt.grid(True)

        plt.legend()

        plt.tight_layout()

        plt.savefig(
            filename,
            dpi=300
        )

        plt.close()

    # -----------------------------------------

    def summary(self):

        print()

        print("========== COOLING IDENTIFICATION ==========")

        for k,v in self.parameter.items():

            print(f"{k:25s}: {v:.6f}")

        print("============================================")
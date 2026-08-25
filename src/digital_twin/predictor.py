import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from src.thermal_model import ThermalModel


class Predictor:

    """
    =====================================================

    Thermal Predictor

    Digunakan untuk memprediksi
    temperatur motor beberapa detik
    ke depan.

    =====================================================

    Input

    RPM

    Fan RPM

    Temperature

    =====================================================

    Output

    Future Temperature

    =====================================================
    """

    def __init__(self):

        self.model = ThermalModel()

        self.history = []

        self.forecast = None

    # =====================================================
    # Load Thermal Parameter
    # =====================================================

    def load_parameter(

            self,

            filename

    ):

        self.model.load_parameter(

            filename

        )

    # =====================================================
    # Predict One Step
    # =====================================================

    def predict_step(

            self,

            rpm,

            fan_rpm,

            temperature,

            dt=1

    ):

        next_temp, q_gen, q_cool = self.model.thermal_step(

            temperature=temperature,

            rpm=rpm,

            fan_rpm=fan_rpm,

            dt=dt

        )

        return {

            "Temperature": next_temp,

            "PowerLoss": q_gen,

            "CoolingPower": q_cool

        }

    # =====================================================
    # Predict Multi Step
    # =====================================================

    def predict_horizon(

            self,

            rpm,

            fan_rpm,

            temperature,

            horizon=60,

            dt=1

    ):

        self.history = []

        temp = float(temperature)

        for step in range(horizon):

            state = self.predict_step(

                rpm=rpm,

                fan_rpm=fan_rpm,

                temperature=temp,

                dt=dt

            )

            temp = state["Temperature"]

            self.history.append({

                "Time": (step + 1) * dt,

                "PredictedTemperature": temp,

                "PowerLoss": state["PowerLoss"],

                "CoolingPower": state["CoolingPower"]

            })

        self.forecast = pd.DataFrame(

            self.history

        )

        return self.forecast

    # =====================================================
    # Forecast From Current State
    # =====================================================

    def forecast_from_state(

            self,

            state,

            horizon=60,

            dt=1

    ):

        return self.predict_horizon(

            rpm=state["RPM"],

            fan_rpm=state["FanRPM"],

            temperature=state["Temperature"],

            horizon=horizon,

            dt=dt

        )

    # =====================================================
    # Forecast Entire DataFrame
    # =====================================================

    def forecast_dataframe(

            self,

            df,

            horizon=10,

            dt=1

    ):

        result = []

        for _, row in df.iterrows():

            future = self.predict_horizon(

                rpm=row["RPM"],

                fan_rpm=row["FanRPM"],

                temperature=row["Temperature"],

                horizon=horizon,

                dt=dt

            )

            last = future.iloc[-1]

            result.append({

                "Time": row["Time"],

                "RPM": row["RPM"],

                "FanRPM": row["FanRPM"],

                "Temperature": row["Temperature"],

                "FutureTemperature": last["PredictedTemperature"]

            })

        return pd.DataFrame(result)

    # =====================================================
    # Forecast Variable RPM
    # =====================================================

    def forecast_variable_rpm(

            self,

            rpm_series,

            fan_series,

            temperature,

            dt=1

    ):

        temp = float(temperature)

        history = []

        n = min(

            len(rpm_series),

            len(fan_series)

        )

        for i in range(n):

            state = self.predict_step(

                rpm=float(rpm_series[i]),

                fan_rpm=float(fan_series[i]),

                temperature=temp,

                dt=dt

            )

            temp = state["Temperature"]

            history.append({

                "Time": (i + 1) * dt,

                "RPM": rpm_series[i],

                "FanRPM": fan_series[i],

                "PredictedTemperature": temp,

                "PowerLoss": state["PowerLoss"],

                "CoolingPower": state["CoolingPower"]

            })

        self.forecast = pd.DataFrame(history)

        return self.forecast

    # =====================================================
    # Get Forecast
    # =====================================================

    def get_forecast(self):

        return self.forecast

    # =====================================================
    # Save Forecast
    # =====================================================

    def save(

            self,

            filename

    ):

        if self.forecast is None:

            raise Exception(

                "Belum ada hasil prediksi."

            )

        os.makedirs(

            os.path.dirname(filename),

            exist_ok=True

        )

        self.forecast.to_csv(

            filename,

            index=False

        )

    # =====================================================
    # Plot Forecast
    # =====================================================

    def plot(

            self,

            filename,

            title="Future Temperature Prediction"

    ):

        if self.forecast is None:

            raise Exception(

                "Belum ada hasil prediksi."

            )

        os.makedirs(

            os.path.dirname(filename),

            exist_ok=True

        )

        plt.figure(figsize=(10,5))

        plt.plot(

            self.forecast["Time"],

            self.forecast["PredictedTemperature"],

            linewidth=2,

            label="Predicted"

        )

        plt.xlabel("Time (s)")

        plt.ylabel("Temperature (°C)")

        plt.title(title)

        plt.grid(True)

        plt.legend()

        plt.tight_layout()

        plt.savefig(

            filename,

            dpi=300

        )

        plt.close()

    # =====================================================
    # Reset
    # =====================================================

    def reset(self):

        self.history = []

        self.forecast = None

    # =====================================================
    # Summary
    # =====================================================

    def summary(self):

        print()

        print("="*60)

        print("THERMAL PREDICTOR")

        print("="*60)

        if self.forecast is None:

            print("Belum ada hasil prediksi.")

            print("="*60)

            return

        print(f"Jumlah Prediksi : {len(self.forecast)}")

        print()

        print("Temperatur Awal")

        print(

            f"{self.forecast.iloc[0]['PredictedTemperature']:.2f} °C"

        )

        print()

        print("Temperatur Akhir")

        print(

            f"{self.forecast.iloc[-1]['PredictedTemperature']:.2f} °C"

        )

        print("="*60)

    # =====================================================
    # String Representation
    # =====================================================

    def __str__(self):

        if self.forecast is None:

            return "Predictor(Not Initialized)"

        return (

            f"Predictor("

            f"Horizon={len(self.forecast)}, "

            f"FinalTemp="

            f"{self.forecast.iloc[-1]['PredictedTemperature']:.2f}°C)"

        )

    # =====================================================
    # Number of Forecast Samples
    # =====================================================

    def __len__(self):

        if self.forecast is None:

            return 0

        return len(

            self.forecast

        )
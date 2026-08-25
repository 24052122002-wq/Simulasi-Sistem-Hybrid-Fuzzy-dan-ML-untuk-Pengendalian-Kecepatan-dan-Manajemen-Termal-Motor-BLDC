import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


class HealthMonitor:

    """
    =====================================================

    Digital Twin Health Monitor

    Menghitung kondisi kesehatan motor
    berdasarkan temperatur, prediksi,
    dan kapasitas termal.

    =====================================================
    """

    def __init__(

            self,

            warning_temp=60,

            critical_temp=80,

            shutdown_temp=100

    ):

        self.warning_temp = warning_temp

        self.critical_temp = critical_temp

        self.shutdown_temp = shutdown_temp

        self.state = {}

        self.history = []

    # =====================================================
    # Health Index
    # =====================================================

    def health_index(

            self,

            temperature

    ):

        """
        Health Index (%)

        100 %  = suhu ambient

        0 %    = shutdown temperature
        """

        health = (

            1 -

            (

                (temperature - 25)

                /

                (self.shutdown_temp - 25)

            )

        ) * 100

        health = np.clip(

            health,

            0,

            100

        )

        return float(health)

    # =====================================================
    # Risk Level
    # =====================================================

    def risk_level(

            self,

            temperature

    ):

        if temperature < self.warning_temp:

            return "NORMAL"

        elif temperature < self.critical_temp:

            return "WARNING"

        elif temperature < self.shutdown_temp:

            return "CRITICAL"

        else:

            return "SHUTDOWN"

    # =====================================================
    # Warning Status
    # =====================================================

    def warning_status(

            self,

            temperature

    ):

        level = self.risk_level(

            temperature

        )

        if level == "NORMAL":

            return False

        return True

    # =====================================================
    # Remaining Thermal Capacity
    # =====================================================

    def remaining_capacity(

            self,

            temperature

    ):

        """
        Remaining Thermal Capacity (%)

        100% = Ambient

        0% = Shutdown Temperature
        """

        capacity = (

            self.shutdown_temp - temperature

        ) / (

            self.shutdown_temp - 25

        )

        capacity *= 100

        capacity = np.clip(

            capacity,

            0,

            100

        )

        return float(capacity)

    # =====================================================
    # Time To Warning
    # =====================================================

    def time_to_warning(

            self,

            forecast

    ):

        for _, row in forecast.iterrows():

            if row["PredictedTemperature"] >= self.warning_temp:

                return row["Time"]

        return np.inf

    # =====================================================
    # Time To Critical
    # =====================================================

    def time_to_critical(

            self,

            forecast

    ):

        for _, row in forecast.iterrows():

            if row["PredictedTemperature"] >= self.critical_temp:

                return row["Time"]

        return np.inf

    # =====================================================
    # Time To Shutdown
    # =====================================================

    def time_to_shutdown(

            self,

            forecast

    ):

        for _, row in forecast.iterrows():

            if row["PredictedTemperature"] >= self.shutdown_temp:

                return row["Time"]

        return np.inf

    # =====================================================
    # Evaluate Health
    # =====================================================

    def evaluate(

            self,

            temperature,

            forecast=None

    ):

        health = self.health_index(

            temperature

        )

        capacity = self.remaining_capacity(

            temperature

        )

        level = self.risk_level(

            temperature

        )

        warning = self.warning_status(

            temperature

        )

        result = {

            "Temperature": temperature,

            "HealthIndex": health,

            "RemainingCapacity": capacity,

            "RiskLevel": level,

            "Warning": warning

        }

        if forecast is not None:

            result["TimeToWarning"] = self.time_to_warning(

                forecast

            )

            result["TimeToCritical"] = self.time_to_critical(

                forecast

            )

            result["TimeToShutdown"] = self.time_to_shutdown(

                forecast

            )

        self.state = result

        self.history.append(result)

        return result

    # =====================================================
    # Save History
    # =====================================================

    def save(

            self,

            filename

    ):

        os.makedirs(

            os.path.dirname(filename),

            exist_ok=True

        )

        pd.DataFrame(

            self.history

        ).to_csv(

            filename,

            index=False

        )

    # =====================================================
    # Plot Health Index
    # =====================================================

    def plot_health(

            self,

            filename

    ):

        if len(self.history) == 0:

            raise Exception(

                "Belum ada data health."

            )

        os.makedirs(

            os.path.dirname(filename),

            exist_ok=True

        )

        df = pd.DataFrame(

            self.history

        )

        plt.figure(figsize=(10,5))

        plt.plot(

            df.index,

            df["HealthIndex"],

            linewidth=2,

            label="Health Index"

        )

        plt.xlabel("Sample")

        plt.ylabel("Health (%)")

        plt.grid(True)

        plt.legend()

        plt.tight_layout()

        plt.savefig(

            filename,

            dpi=300

        )

        plt.close()

    # =====================================================
    # Summary
    # =====================================================

    def summary(self):

        if len(self.history) == 0:

            print("\nHealth Monitor belum memiliki data.")

            return

        last = self.history[-1]

        print()

        print("="*60)

        print("HEALTH MONITOR")

        print("="*60)

        print(f"Temperature         : {last['Temperature']:.2f} °C")

        print(f"Health Index        : {last['HealthIndex']:.2f} %")

        print(f"Remaining Capacity  : {last['RemainingCapacity']:.2f} %")

        print(f"Risk Level          : {last['RiskLevel']}")

        print(f"Warning             : {last['Warning']}")

        if "TimeToWarning" in last:

            print(f"Time To Warning     : {last['TimeToWarning']} s")

            print(f"Time To Critical    : {last['TimeToCritical']} s")

            print(f"Time To Shutdown    : {last['TimeToShutdown']} s")

        print("="*60)

    # =====================================================
    # Reset
    # =====================================================

    def reset(self):

        self.state = {}

        self.history = []
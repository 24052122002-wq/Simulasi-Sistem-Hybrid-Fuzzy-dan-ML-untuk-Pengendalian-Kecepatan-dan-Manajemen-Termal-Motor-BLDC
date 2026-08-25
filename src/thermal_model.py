import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.metrics import (
    mean_squared_error,
    mean_absolute_error,
    r2_score
)


class ThermalModel:

    """
    ============================================================
    Thermal Model
    Golden Motor HPM10KA
    48V 10kW
    ============================================================

    Persamaan Dasar

    m cp dT/dt = Qgen - Qcool

    dimana

    Qgen  = panas yang dihasilkan motor

    Qcool = h A (T-Ta)

    h = h0 + kh(FanRPM/FanRPMmax)

    ============================================================
    """

    def __init__(

            self,

            mass=17.0,

            cp=600.0,

            area=0.38,

            ambient_temp=25.0,

            h0=8.0,

            kh=40.0,

            k_torque=0.45

    ):

        self.mass = mass

        self.cp = cp

        self.area = area

        self.ambient = ambient_temp

        self.h0 = h0

        self.kh = kh

        self.k_torque = k_torque

        self.result = None

    # =====================================================
    # LOAD PARAMETER HASIL OPTIMASI
    # =====================================================

    def load_parameter(

            self,

            filename

    ):

        df = pd.read_csv(filename)

        self.mass = float(df["mass"].iloc[0])

        self.cp = float(df["cp"].iloc[0])

        self.area = float(df["area"].iloc[0])

        self.h0 = float(df["h0"].iloc[0])

        self.kh = float(df["kh"].iloc[0])

        self.k_torque = float(df["k_torque"].iloc[0])

    # =====================================================
    # Angular Velocity
    # =====================================================

    @staticmethod
    def omega(rpm):

        return 2*np.pi*rpm/60

    # =====================================================
    # Estimasi Torsi
    # =====================================================

    def estimate_torque(

            self,

            rpm

    ):

        """
        Diasumsikan torsi menurun
        terhadap kenaikan RPM

        Peak Torque = 85 Nm

        Rated Torque = 26 Nm

        """

        rpm = max(rpm, 0)

        if rpm <= 500:

            return 85

        if rpm >= 3700:

            return 26

        torque = 85 - (59*rpm/3700)

        return torque

    # =====================================================
    # Mechanical Power
    # =====================================================

    def mechanical_power(

            self,

            rpm

    ):

        torque = self.estimate_torque(rpm)

        return torque*self.omega(rpm)

    # =====================================================
    # Estimasi Electrical Power
    # =====================================================

    def electrical_power(

            self,

            rpm

    ):

        """
        Karena dataset tidak memiliki
        Bus Voltage dan Current

        maka digunakan pendekatan

        Pin = Pout / eff

        """

        eff = 0.90

        return self.mechanical_power(rpm)/eff

    # =====================================================
    # Heat Generation
    # =====================================================

    def power_loss(

            self,

            rpm

    ):

        pin = self.electrical_power(rpm)

        pout = self.mechanical_power(rpm)

        return pin-pout

    # =====================================================
    # Heat Transfer Coefficient
    # =====================================================

    def heat_transfer(

            self,

            fan_rpm

    ):

        fan_rpm = max(fan_rpm,0)

        return self.h0 + self.kh*(fan_rpm/4500)

    # =====================================================
    # Cooling Power
    # =====================================================

    def cooling_power(

            self,

            temperature,

            fan_rpm

    ):

        h = self.heat_transfer(

            fan_rpm

        )

        return h * self.area * (

            temperature - self.ambient

        )

    # =====================================================
    # Thermal Differential Equation
    # =====================================================

    def thermal_step(

            self,

            temperature,

            rpm,

            fan_rpm,

            dt

    ):

        # panas yang dihasilkan motor
        q_gen = self.power_loss(

            rpm

        )

        # panas yang dilepas
        q_cool = self.cooling_power(

            temperature,

            fan_rpm

        )

        # persamaan energi
        dT = (

            q_gen - q_cool

        ) / (

            self.mass * self.cp

        )

        temperature = temperature + dT * dt

        return (

            temperature,

            q_gen,

            q_cool

        )

    # =====================================================
    # Thermal Simulation
    # =====================================================

    def simulate(

            self,

            motor_df,

            cooling_df,

            dt=1

    ):

        n = min(

            len(motor_df),

            len(cooling_df)

        )

        # ------------------------------

        temperature = []

        torque_all = []

        electrical = []

        mechanical = []

        power_loss = []

        cooling_power = []

        heat_transfer = []

        # ------------------------------

        temp = float(

            motor_df["Temperatur"].iloc[0]

        )

        # ------------------------------

        for i in range(n):

            motor = motor_df.iloc[i]

            cool = cooling_df.iloc[i]

            rpm = float(

                motor["RPM"]

            )

            fan_rpm = float(

                cool["RPM"]

            )

            torque = self.estimate_torque(

                rpm

            )

            pin = self.electrical_power(

                rpm

            )

            pout = self.mechanical_power(

                rpm

            )

            temp, qgen, qcool = self.thermal_step(

                temp,

                rpm,

                fan_rpm,

                dt

            )

            h = self.heat_transfer(

                fan_rpm

            )

            temperature.append(

                temp

            )

            torque_all.append(

                torque

            )

            electrical.append(

                pin

            )

            mechanical.append(

                pout

            )

            power_loss.append(

                qgen

            )

            cooling_power.append(

                qcool

            )

            heat_transfer.append(

                h

            )

        # ------------------------------

        result = motor_df.iloc[:n].copy()

        result["FanRPM"] = cooling_df["RPM"].iloc[:n].values

        result["Torque"] = torque_all

        result["ElectricalPower"] = electrical

        result["MechanicalPower"] = mechanical

        result["PowerLoss"] = power_loss

        result["CoolingPower"] = cooling_power

        result["HeatTransferCoefficient"] = heat_transfer

        result["PredictedTemperature"] = temperature

        self.result = result

        return result

    # =====================================================
    # Evaluation Metrics
    # =====================================================

    def metrics(self):

        if self.result is None:

            raise Exception("Simulation belum dijalankan.")

        actual = self.result["Temperatur"].values

        pred = self.result["PredictedTemperature"].values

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

    # =====================================================
    # Plot Temperature
    # =====================================================

    def plot(

            self,

            filename

    ):

        if self.result is None:

            raise Exception("Simulation belum dijalankan.")

        os.makedirs(

            os.path.dirname(filename),

            exist_ok=True

        )

        plt.figure(figsize=(10,5))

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

            label="Predicted"

        )

        plt.xlabel("Time (s)")

        plt.ylabel("Temperature (°C)")

        plt.title("Motor Thermal Response")

        plt.grid(True)

        plt.legend()

        plt.tight_layout()

        plt.savefig(

            filename,

            dpi=300

        )

        plt.close()

    # =====================================================
    # Plot Power
    # =====================================================

    def plot_power(

            self,

            filename

    ):

        if self.result is None:

            raise Exception("Simulation belum dijalankan.")

        os.makedirs(

            os.path.dirname(filename),

            exist_ok=True

        )

        plt.figure(figsize=(10,5))

        plt.plot(

            self.result["Time_s"],

            self.result["PowerLoss"],

            label="Power Loss"

        )

        plt.plot(

            self.result["Time_s"],

            self.result["CoolingPower"],

            label="Cooling Power"

        )

        plt.xlabel("Time (s)")

        plt.ylabel("Power (W)")

        plt.grid(True)

        plt.legend()

        plt.tight_layout()

        plt.savefig(

            filename,

            dpi=300

        )

        plt.close()

    # =====================================================
    # Save Simulation Result
    # =====================================================

    def save(

            self,

            filename

    ):

        if self.result is None:

            raise Exception("Simulation belum dijalankan.")

        os.makedirs(

            os.path.dirname(filename),

            exist_ok=True

        )

        self.result.to_csv(

            filename,

            index=False

        )

    # =====================================================
    # Save Metrics
    # =====================================================

    def save_metrics(

            self,

            filename

    ):

        metric = self.metrics()

        os.makedirs(

            os.path.dirname(filename),

            exist_ok=True

        )

        pd.DataFrame(

            [metric]

        ).to_csv(

            filename,

            index=False

        )

    # =====================================================
    # Summary
    # =====================================================

    def summary(self):

        print()

        print("="*60)

        print("THERMAL MODEL")

        print("="*60)

        print(f"Mass             : {self.mass:.3f} kg")

        print(f"Cp               : {self.cp:.3f} J/kg.K")

        print(f"Area             : {self.area:.4f} m²")

        print(f"Ambient          : {self.ambient:.3f} °C")

        print(f"h0               : {self.h0:.3f}")

        print(f"kh               : {self.kh:.3f}")

        print(f"k_torque         : {self.k_torque:.3f}")

        if self.result is not None:

            metric = self.metrics()

            print("-"*60)

            print(f"RMSE             : {metric['RMSE']:.5f}")

            print(f"MAE              : {metric['MAE']:.5f}")

            print(f"R²               : {metric['R2']:.5f}")

        print("="*60)
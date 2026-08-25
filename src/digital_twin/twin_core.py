import os
import pandas as pd

from src.digital_twin.state_estimator import StateEstimator
from src.digital_twin.predictor import Predictor
from src.digital_twin.health_monitor import HealthMonitor

from src.thermal_model import ThermalModel


class TwinCore:

    """
    ===========================================================
                    DIGITAL TWIN CORE

    Mengintegrasikan seluruh modul Digital Twin

        • Virtual Motor
        • Thermal Model
        • State Estimator
        • Predictor
        • Health Monitor

    ===========================================================
    """

    # =====================================================
    # Constructor
    # =====================================================

    def __init__(self):

        self.estimator = StateEstimator()

        self.thermal = ThermalModel()

        self.predictor = Predictor()

        self.health = HealthMonitor()

        self.current_state = {}

        self.forecast = None

        self.health_state = None

        self.history = []

    # =====================================================
    # Load Thermal Parameter
    # =====================================================

    def load_parameter(

            self,

            filename

    ):

        self.thermal.load_parameter(

            filename

        )

        self.predictor.load_parameter(

            filename

        )

        print()

        print("Parameter thermal berhasil dimuat.")

    # =====================================================
    # Initialize Digital Twin
    # =====================================================

    def initialize(

            self,

            temperature,

            rpm,

            fan_rpm

    ):

        self.current_state = {

            "Temperature": temperature,

            "RPM": rpm,

            "FanRPM": fan_rpm

        }

        print()

        print("="*60)

        print("DIGITAL TWIN INITIALIZED")

        print("="*60)

        print(f"Temperature : {temperature:.2f} °C")

        print(f"RPM         : {rpm:.0f}")

        print(f"Fan RPM     : {fan_rpm:.0f}")

        print("="*60)

    # =====================================================
    # Update Digital Twin
    # =====================================================

    def update(

            self,

            temperature,

            rpm,

            fan_rpm,

            dt=1,

            forecast_horizon=60

    ):

        # --------------------------------------------
        # Hitung Heat Transfer Coefficient
        # --------------------------------------------

        heat_transfer = self.thermal.heat_transfer(

            float(fan_rpm)

        )

        # --------------------------------------------
        # State Estimation
        # --------------------------------------------

        estimated = self.estimator.estimate(

            rpm=float(rpm),

            temperature=float(temperature),

            fan_rpm=float(fan_rpm),

            heat_transfer=heat_transfer

        )

        # --------------------------------------------
        # Future Prediction
        # --------------------------------------------

        self.forecast = self.predictor.predict_horizon(

            rpm=float(rpm),

            fan_rpm=float(fan_rpm),

            temperature=float(temperature),

            horizon=forecast_horizon,

            dt=dt

        )

        # --------------------------------------------
        # Health Evaluation
        # --------------------------------------------

        self.health_state = self.health.evaluate(

            temperature=float(temperature),

            forecast=self.forecast

        )

        # --------------------------------------------
        # Current State
        # --------------------------------------------

        self.current_state = {

            "Temperature": float(temperature),

            "RPM": float(rpm),

            "FanRPM": float(fan_rpm),

            "HeatTransferCoefficient": heat_transfer,

            # ------------------------------------
            # Estimated State (diratakan)
            # ------------------------------------

            "Torque": estimated["Torque"],

            "MechanicalPower": estimated["MechanicalPower"],

            "ElectricalPower": estimated["ElectricalPower"],

            "PowerLoss": estimated["PowerLoss"],

            "HeatGeneration": estimated["HeatGeneration"],

            "CoolingPower": estimated["CoolingPower"],

            "ThermalEnergy": estimated["ThermalEnergy"],

            "Efficiency": estimated["Efficiency"],

            # ------------------------------------
            # Health State (diratakan)
            # ------------------------------------

            "HealthIndex": self.health_state["HealthIndex"],

            "RemainingCapacity": self.health_state["RemainingCapacity"],

            "RiskLevel": self.health_state["RiskLevel"],

            "Warning": self.health_state["Warning"],

            "TimeToWarning": self.health_state.get("TimeToWarning"),

            "TimeToCritical": self.health_state.get("TimeToCritical"),

            "TimeToShutdown": self.health_state.get("TimeToShutdown")

        }

        self.history.append(

            self.current_state.copy()

        )

        return self.current_state

    # =====================================================
    # Get Current State
    # =====================================================

    def get_state(

            self

    ):

        return self.current_state

    # =====================================================
    # Get Forecast
    # =====================================================

    def get_forecast(

            self

    ):

        return self.forecast

    # =====================================================
    # Get Health State
    # =====================================================

    def get_health(

            self

    ):

        return self.health_state

    # =====================================================
    # Predict Future Temperature
    # =====================================================

    def predict(

            self,

            horizon=60,

            dt=1

    ):

        if len(self.current_state) == 0:

            raise Exception(

                "Twin belum diinisialisasi."

            )

        temperature = self.current_state["Temperature"]

        rpm = self.current_state["RPM"]

        fan_rpm = self.current_state["FanRPM"]

        self.forecast = self.predictor.predict_horizon(

            rpm=rpm,

            fan_rpm=fan_rpm,

            temperature=temperature,

            horizon=horizon,

            dt=dt

        )

        return self.forecast

    # =====================================================
    # Evaluate Health
    # =====================================================

    def evaluate_health(

            self

    ):

        if len(self.current_state) == 0:

            raise Exception(

                "Twin belum diinisialisasi."

            )

        self.health_state = self.health.evaluate(

            temperature=self.current_state["Temperature"],

            forecast=self.forecast

        )

        return self.health_state

    # =====================================================
    # Run One Digital Twin Cycle
    # =====================================================

    def run(

            self,

            temperature,

            rpm,

            fan_rpm,

            dt=1,

            forecast_horizon=60

    ):

        self.update(

            temperature=temperature,

            rpm=rpm,

            fan_rpm=fan_rpm,

            dt=dt,

            forecast_horizon=forecast_horizon

        )

        self.predict(

            horizon=forecast_horizon,

            dt=dt

        )

        self.evaluate_health()

        return {

            "State": self.current_state,

            "Forecast": self.forecast,

            "Health": self.health_state

        }

    # =====================================================
    # Save Twin History
    # =====================================================

    def save(

            self,

            filename

    ):

        if len(self.history) == 0:

            raise Exception(

                "Belum ada data Twin."

            )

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
    # Summary
    # =====================================================

    def summary(

            self

    ):

        if len(self.current_state) == 0:

            print()

            print("Twin belum dijalankan.")

            return

        print()

        print("="*65)

        print("DIGITAL TWIN")

        print("="*65)

        print(

            f"Temperature : "

            f"{self.current_state['Temperature']:.2f} °C"

        )

        print(

            f"RPM         : "

            f"{self.current_state['RPM']:.0f}"

        )

        print(

            f"Fan RPM     : "

            f"{self.current_state['FanRPM']:.0f}"

        )

        if self.health_state is not None:

            print("-"*65)

            print(

                f"Health Index : "

                f"{self.health_state['HealthIndex']:.2f} %"

            )

            print(

                f"Risk Level   : "

                f"{self.health_state['RiskLevel']}"

            )

            print(

                f"Capacity     : "

                f"{self.health_state['RemainingCapacity']:.2f} %"

            )

        print("="*65)

    # =====================================================
    # Reset
    # =====================================================

    def reset(

            self

    ):

        self.current_state = {}

        self.forecast = None

        self.health_state = None

        self.history = []

        self.virtual_motor.reset()

        self.estimator.reset()

        self.predictor.reset()

        self.health.reset()

    # =====================================================
    # String Representation
    # =====================================================

    def __str__(

            self

    ):

        if len(self.current_state) == 0:

            return "TwinCore(Not Initialized)"

        return (

            f"TwinCore("

            f"RPM={self.current_state['RPM']:.0f}, "

            f"T={self.current_state['Temperature']:.2f}°C)"

        )
    
    # =====================================================
    # Number of Samples
    # =====================================================

    def __len__(

            self

    ):

        return len(

            self.history

        )
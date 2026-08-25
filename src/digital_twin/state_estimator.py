import os
import numpy as np
import pandas as pd


class StateEstimator:

    """
    =====================================================

    Digital Twin State Estimator

    Estimasi seluruh variabel internal motor
    yang tidak dapat diukur langsung.

    =====================================================

    INPUT

    RPM

    Temperature

    Fan RPM

    =====================================================

    OUTPUT

    Torque

    Mechanical Power

    Electrical Power

    Power Loss

    Cooling Power

    Thermal Energy

    Heat Transfer

    Efficiency

    =====================================================
    """

    def __init__(self):

        self.state = {}

        self.history = []

        self.mass = 17.0

        self.cp = 600.0

        self.ambient = 25.0

        self.efficiency = 0.90

    # =====================================================
    # Angular Velocity
    # =====================================================

    @staticmethod
    def omega(

            rpm

    ):

        return 2 * np.pi * rpm / 60

    # =====================================================
    # Estimate Torque
    # =====================================================

    def estimate_torque(

            self,

            rpm

    ):

        """
        Estimasi torsi berdasarkan karakteristik
        Golden Motor HPM10KA.

        Peak Torque  : 85 Nm
        Rated Torque : 26 Nm
        Base Speed   : 3700 RPM
        """

        rpm = max(rpm, 0)

        if rpm <= 500:

            return 85.0

        if rpm >= 3700:

            return 26.0

        torque = 85.0 - (59.0 * rpm / 3700.0)

        return torque

    # =====================================================
    # Mechanical Power
    # =====================================================

    def mechanical_power(

            self,

            rpm

    ):

        torque = self.estimate_torque(

            rpm

        )

        return torque * self.omega(rpm)

    # =====================================================
    # Electrical Power
    # =====================================================

    def electrical_power(

            self,

            rpm

    ):

        return self.mechanical_power(

            rpm

        ) / self.efficiency

    # =====================================================
    # Power Loss
    # =====================================================

    def power_loss(

            self,

            rpm

    ):

        return (

            self.electrical_power(rpm)

            -

            self.mechanical_power(rpm)

        )

    # =====================================================
    # Heat Generation
    # =====================================================

    def heat_generation(

            self,

            rpm

    ):

        """
        Seluruh rugi-rugi listrik diasumsikan
        berubah menjadi panas.
        """

        return self.power_loss(

            rpm

        )

    # =====================================================
    # Cooling Power
    # =====================================================

    def cooling_power(

            self,

            temperature,

            heat_transfer,

            area=0.38

    ):

        return (

            heat_transfer

            *

            area

            *

            (

                temperature

                -

                self.ambient

            )

        )

    # =====================================================
    # Thermal Energy
    # =====================================================

    def thermal_energy(

            self,

            temperature

    ):

        """

        Q = m Cp ΔT

        """

        deltaT = (

            temperature

            -

            self.ambient

        )

        return (

            self.mass

            *

            self.cp

            *

            deltaT

        )

    # =====================================================
    # Heat Balance
    # =====================================================

    def heat_balance(

            self,

            rpm,

            temperature,

            heat_transfer

    ):

        q_gen = self.heat_generation(

            rpm

        )

        q_cool = self.cooling_power(

            temperature,

            heat_transfer

        )

        return (

            q_gen,

            q_cool,

            q_gen - q_cool

        )

    # =====================================================
    # Estimate All States
    # =====================================================

    def estimate(

            self,

            rpm,

            temperature,

            fan_rpm,

            heat_transfer

    ):

        torque = self.estimate_torque(

            rpm

        )

        mech = self.mechanical_power(

            rpm

        )

        elec = self.electrical_power(

            rpm

        )

        loss = self.power_loss(

            rpm

        )

        q_gen = self.heat_generation(

            rpm

        )

        q_cool = self.cooling_power(

            temperature,

            heat_transfer

        )

        energy = self.thermal_energy(

            temperature

        )

        self.state = {

            "RPM": rpm,

            "FanRPM": fan_rpm,

            "Temperature": temperature,

            "Torque": torque,

            "MechanicalPower": mech,

            "ElectricalPower": elec,

            "PowerLoss": loss,

            "HeatGeneration": q_gen,

            "CoolingPower": q_cool,

            "ThermalEnergy": energy,

            "HeatTransferCoefficient": heat_transfer,

            "Efficiency": self.efficiency

        }

        self.history.append(

            self.state.copy()

        )

        return self.state

    # =====================================================
    # Get Current State
    # =====================================================

    def get_state(self):

        return self.state.copy()

    # =====================================================
    # Get History
    # =====================================================

    def get_history(self):

        return pd.DataFrame(

            self.history

        )

    # =====================================================
    # Save History
    # =====================================================

    def save_history(

            self,

            filename

    ):

        os.makedirs(

            os.path.dirname(filename),

            exist_ok=True

        )

        history = self.get_history()

        history.to_csv(

            filename,

            index=False

        )

    # =====================================================
    # Save Current State
    # =====================================================

    def save_state(

            self,

            filename

    ):

        os.makedirs(

            os.path.dirname(filename),

            exist_ok=True

        )

        pd.DataFrame(

            [self.state]

        ).to_csv(

            filename,

            index=False

        )

    # =====================================================
    # Reset
    # =====================================================

    def reset(self):

        self.state = {}

        self.history = []

    # =====================================================
    # Summary
    # =====================================================

    def summary(self):

        if len(self.state) == 0:

            print()

            print("Belum ada state yang dihitung.")

            return

        print()

        print("="*65)

        print("STATE ESTIMATOR")

        print("="*65)

        for key, value in self.state.items():

            if isinstance(value, (float, int)):

                print(f"{key:28s}: {value:.4f}")

            else:

                print(f"{key:28s}: {value}")

        print("="*65)

    # =====================================================
    # String Representation
    # =====================================================

    def __str__(self):

        if len(self.state) == 0:

            return "StateEstimator(Not Initialized)"

        return (

            f"StateEstimator("

            f"RPM={self.state['RPM']:.0f}, "

            f"T={self.state['Temperature']:.2f}°C, "

            f"Torque={self.state['Torque']:.2f} Nm, "

            f"Loss={self.state['PowerLoss']:.2f} W)"

        )

    # =====================================================
    # Number of Samples
    # =====================================================

    def __len__(self):

        return len(

            self.history

        )


import os
import pandas as pd

from src.digital_twin.twin_core import TwinCore


class VirtualMotor:

    """
    =====================================================

    Virtual BLDC Motor

    Digital Representation of Physical Motor

    =====================================================

    Physical Motor

            ↓

    Sensor Data

            ↓

    Twin Core

            ↓

    Virtual Motor State

    =====================================================
    """

    def __init__(self):

        self.twin = TwinCore()

        self.initialized = False

        self.running = False

    # =====================================================
    # Load Optimized Parameter
    # =====================================================

    def load_parameter(

            self,

            filename

    ):

        self.twin.load_parameter(

            filename

        )

    # =====================================================
    # Start Virtual Motor
    # =====================================================

    def start(

            self,

            rpm,

            fan_rpm,

            temperature,

            time=0

    ):

        self.twin.initialize(

            rpm=rpm,

            fan_rpm=fan_rpm,

            temperature=temperature,

            time=time

        )

        self.initialized = True

        self.running = True

        print()

        print("Virtual Motor Started.")

    # =====================================================
    # Stop Virtual Motor
    # =====================================================

    def stop(self):

        self.running = False

        print()

        print("Virtual Motor Stopped.")

    # =====================================================
    # Reset Virtual Motor
    # =====================================================

    def reset(self):

        self.twin.reset()

        self.initialized = False

        self.running = False

        print()

        print("Virtual Motor Reset.")

    # =====================================================
    # Update Sensor Data
    # =====================================================

    def update_sensor(

            self,

            rpm,

            fan_rpm,

            temperature,

            dt=1

    ):

        if not self.initialized:

            raise Exception(

                "Virtual Motor belum diinisialisasi."

            )

        if not self.running:

            raise Exception(

                "Virtual Motor tidak sedang berjalan."

            )

        state = self.twin.update(

            rpm=rpm,

            fan_rpm=fan_rpm,

            temperature=temperature,

            dt=dt

        )

        return state

    # =====================================================
    # Update dari Dictionary
    # =====================================================

    def update_from_dict(

            self,

            sensor,

            dt=1

    ):

        return self.update_sensor(

            rpm=sensor["RPM"],

            fan_rpm=sensor["FanRPM"],

            temperature=sensor["Temperature"],

            dt=dt

        )

    # =====================================================
    # Update dari DataFrame (1 Baris)
    # =====================================================

    def update_from_dataframe(

            self,

            row,

            dt=1

    ):

        return self.update_sensor(

            rpm=float(row["RPM"]),

            fan_rpm=float(row["FanRPM"]),

            temperature=float(row["Temperature"]),

            dt=dt

        )

    # =====================================================
    # Get Current State
    # =====================================================

    def get_state(self):

        return self.twin.get_state()

    # =====================================================
    # Get History
    # =====================================================

    def get_history(self):

        return self.twin.get_history()

    # =====================================================
    # Save History
    # =====================================================

    def save_history(

            self,

            filename

    ):

        self.twin.save_history(

            filename

        )

    # =====================================================
    # Summary
    # =====================================================

    def summary(self):

        print()

        print("="*60)

        print("VIRTUAL MOTOR")

        print("="*60)

        print(f"Initialized : {self.initialized}")

        print(f"Running     : {self.running}")

        print("="*60)

        if self.initialized:

            self.twin.summary()

    # =====================================================
    # Number of Samples
    # =====================================================

    def __len__(self):

        return len(

            self.twin.history

        )

    # =====================================================
    # String Representation
    # =====================================================

    def __str__(self):

        if not self.initialized:

            return "VirtualMotor(Not Initialized)"

        s = self.get_state()

        return (

            f"VirtualMotor("

            f"RPM={s['RPM']:.0f}, "

            f"T={s['Temperature']:.2f}°C, "

            f"Pred={s['PredictedTemperature']:.2f}°C, "

            f"Health={s['HealthIndex']:.1f}%, "

            f"Status={s['Status']})"

        )
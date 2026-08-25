import time
import pandas as pd

from src.digital_twin.virtual_motor import VirtualMotor


class RealtimeInterface:

    """
    =====================================================

    Realtime Interface

    Menghubungkan sumber data
    dengan Digital Twin.

    Sumber data dapat berupa

    • CSV Replay
    • Serial Arduino
    • CAN Bus
    • MQTT
    • Firebase
    • OPC-UA

    =====================================================
    """

    def __init__(self):

        self.motor = VirtualMotor()

        self.data = None

        self.current_index = 0

        self.running = False

    # =====================================================
    # Load Optimized Parameter
    # =====================================================

    def load_parameter(

            self,

            filename

    ):

        self.motor.load_parameter(

            filename

        )

    # =====================================================
    # Load CSV Replay
    # =====================================================

    def load_csv(

            self,

            filename

    ):

        self.data = pd.read_csv(

            filename

        )

        self.current_index = 0

        print()

        print("Realtime dataset loaded.")

        print(filename)

        print(f"Jumlah data : {len(self.data)}")

    # =====================================================
    # Initialize Virtual Motor
    # =====================================================

    def initialize(self):

        if self.data is None:

            raise Exception(

                "Dataset belum dimuat."

            )

        row = self.data.iloc[0]

        self.motor.start(

            rpm=float(row["RPM"]),

            fan_rpm=float(row["FanRPM"]),

            temperature=float(row["Temperature"]),

            time=float(row["Time"])

        )

        self.current_index = 1

        self.running = True

        print()

        print("Realtime Digital Twin Initialized.")

    # =====================================================
    # Execute One Step
    # =====================================================

    def step(

            self,

            dt=1

    ):

        if not self.running:

            raise Exception(

                "Realtime Interface belum dijalankan."

            )

        if self.current_index >= len(self.data):

            self.running = False

            print()

            print("Replay selesai.")

            return None

        row = self.data.iloc[

            self.current_index

        ]

        state = self.motor.update_sensor(

            rpm=float(row["RPM"]),

            fan_rpm=float(row["FanRPM"]),

            temperature=float(row["Temperature"]),

            dt=dt

        )

        self.current_index += 1

        return state

    # =====================================================
    # Run Realtime Replay
    # =====================================================

    def run(

            self,

            interval=1.0,

            show_state=True

    ):

        if self.data is None:

            raise Exception(

                "Dataset belum dimuat."

            )

        if not self.running:

            self.initialize()

        print()

        print("Realtime replay dimulai...")

        while self.running:

            state = self.step()

            if state is None:

                break

            if show_state:

                print(

                    f"[{state['Time']:6.1f}s] "

                    f"RPM={state['RPM']:.0f} | "

                    f"Fan={state['FanRPM']:.0f} | "

                    f"T={state['Temperature']:.2f}°C | "

                    f"Pred={state['PredictedTemperature']:.2f}°C | "

                    f"Health={state['HealthIndex']:.1f}% | "

                    f"{state['Status']}"

                )

            time.sleep(interval)

        print()

        print("Realtime replay selesai.")

    # =====================================================
    # Get Current State
    # =====================================================

    def get_state(self):

        return self.motor.get_state()

    # =====================================================
    # Get History
    # =====================================================

    def get_history(self):

        return self.motor.get_history()

    # =====================================================
    # Save History
    # =====================================================

    def save_history(

            self,

            filename

    ):

        self.motor.save_history(

            filename

        )

        print()

        print("History berhasil disimpan.")

    # =====================================================
    # Summary
    # =====================================================

    def summary(self):

        print()

        print("="*60)

        print("REALTIME INTERFACE")

        print("="*60)

        print(f"Running       : {self.running}")

        print(f"Current Index : {self.current_index}")

        if self.data is not None:

            print(f"Total Sample  : {len(self.data)}")

        else:

            print("Dataset       : Belum dimuat")

        print("="*60)

        if self.motor.initialized:

            self.motor.summary()

    # =====================================================
    # Export Current State
    # =====================================================

    def export_state(

            self,

            filename

    ):

        state = self.get_state()

        df = pd.DataFrame(

            [state]

        )

        df.to_csv(

            filename,

            index=False

        )

        print()

        print("Current state berhasil disimpan.")
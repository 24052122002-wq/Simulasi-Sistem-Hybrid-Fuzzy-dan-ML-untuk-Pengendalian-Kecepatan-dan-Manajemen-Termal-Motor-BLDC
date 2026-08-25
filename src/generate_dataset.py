import os
import numpy as np
import pandas as pd

from src.fuzzy_controller import FuzzyController


class DatasetGenerator:

    """
    =====================================================

    Dataset Generator

    Menghasilkan dataset training
    menggunakan keputusan dari
    Fuzzy Controller.

    =====================================================
    """

    def __init__(self):

        self.fuzzy = FuzzyController()

        self.dataset = None
    # =====================================================
    # Generate Input Combination
    # =====================================================

    def generate_input(

            self,

            n_sample=5000,

            random_state=42

    ):

        np.random.seed(random_state)

        data = pd.DataFrame({

            "RPM":

                np.random.uniform(

                    500,

                    5000,

                    n_sample

                ),

            "Temperature":

                np.random.uniform(

                    25,

                    80,

                    n_sample

                ),

            "FanRPM":

                np.random.uniform(

                    800,

                    4500,

                    n_sample

                ),

            "RPMError":

                np.random.uniform(

                    -2500,

                    2500,

                    n_sample

                ),

            "DeltaRPM":

                np.random.uniform(

                    -500,

                    500,

                    n_sample

                ),

            "TemperatureError":

                np.random.uniform(

                    -20,

                    20,

                    n_sample

                ),

            "DeltaTemperature":

                np.random.uniform(

                    -5,

                    5,

                    n_sample

                )

        })

        return data
    # =====================================================
    # Generate Dataset
    # =====================================================

    def generate_dataset(

            self,

            n_sample=5000,

            random_state=42

    ):

        data = self.generate_input(

            n_sample=n_sample,

            random_state=random_state

        )

        motor_pwm = []

        fan_pwm = []

        print()

        print("=" * 60)

        print("GENERATING DATASET")

        print("=" * 60)

        for index, row in data.iterrows():

            output = self.fuzzy.control(

                rpm_error=row["RPMError"],

                delta_rpm=row["DeltaRPM"],

                temperature_error=row["TemperatureError"],

                delta_temperature=row["DeltaTemperature"]

            )

            motor_pwm.append(

                output["MotorPWM"]

            )

            fan_pwm.append(

                output["FanPWM"]

            )

            if (index + 1) % 500 == 0:

                print(

                    f"{index + 1} / {n_sample} sample selesai..."

                )

        data["MotorPWM"] = motor_pwm

        data["FanPWM"] = fan_pwm

        self.dataset = data

        print()

        print("=" * 60)

        print("DATASET BERHASIL DIBUAT")

        print(f"Jumlah Sampel : {len(self.dataset)}")

        print("=" * 60)

        return self.dataset
    # =====================================================
    # Save Dataset
    # =====================================================

    def save_dataset(

            self,

            filename="output/dataset/dataset.csv"

    ):

        if self.dataset is None:

            raise Exception(

                "Dataset belum dibuat."

            )

        os.makedirs(

            os.path.dirname(filename),

            exist_ok=True

        )

        self.dataset.to_csv(

            filename,

            index=False

        )

        print()

        print("=" * 60)

        print("DATASET BERHASIL DISIMPAN")

        print("=" * 60)

        print(f"Lokasi : {filename}")

        print(f"Jumlah Data : {len(self.dataset)}")

        print("=" * 60)
    # =====================================================
    # Summary
    # =====================================================

    def summary(self):

        print()

        print("=" * 60)

        print("DATASET GENERATOR SUMMARY")

        print("=" * 60)

        if self.dataset is None:

            print("Belum ada dataset.")

            print("=" * 60)

            return

        print(f"Jumlah Sampel : {len(self.dataset)}")

        print(f"Jumlah Kolom  : {len(self.dataset.columns)}")

        print()

        print("Kolom Dataset")

        print("-" * 60)

        for col in self.dataset.columns:

            print(col)

        print()

        print("5 Data Pertama")

        print("-" * 60)

        print(

            self.dataset.head()

        )

        print("=" * 60)
    # =====================================================
    # Number of Samples
    # =====================================================

    def __len__(self):

        if self.dataset is None:

            return 0

        return len(

            self.dataset

        )
    # =====================================================
    # String Representation
    # =====================================================

    def __str__(self):

        if self.dataset is None:

            return "DatasetGenerator(Not Initialized)"

        return (

            f"DatasetGenerator("

            f"Samples={len(self.dataset)}, "

            f"Features={len(self.dataset.columns)})"

        )

import numpy as np

from src.fuzzy_controller import FuzzyController
from src.machine_learning import MachineLearning


class HybridController:

    """
    =====================================================

    Hybrid Intelligent Controller
    (Fuzzy Logic Controller + Machine Learning
    sebagai Residual Corrector)

    Fuzzy Logic Controller tetap menjadi PENGENDALI UTAMA.
    Machine Learning TIDAK menggantikan keluaran Fuzzy,
    melainkan memprediksi koreksi (residual) yang
    ditambahkan ke keluaran Fuzzy tersebut :

        Output = Fuzzy(state) + w * Koreksi_ML(state)

    dengan w adalah bobot kepercayaan (confidence weight)
    berdasarkan tingkat keraguan (standar deviasi antar
    pohon Random Forest) dari prediksi ML :

        w = clip(1 - STD / confidence_threshold, 0, 1)

    Jika ML sangat yakin (STD kecil) -> koreksi diterapkan
    penuh (w mendekati 1). Jika ML ragu (STD besar) ->
    koreksi diredam mendekati 0, sehingga sistem kembali
    murni mengandalkan Fuzzy Logic Controller sebagai
    pengendali utama yang aman (fail-safe).

    =====================================================
    """

    def __init__(

            self,

            confidence_threshold=10.0

    ):

        self.fuzzy = FuzzyController()

        self.ml = MachineLearning()

        self.confidence_threshold = confidence_threshold

        self.last_method = None

        self.last_output = None

        self.history = []

        self.control_count = 0
    # =====================================================
    # Load Machine Learning Models
    # =====================================================

    def load_models(

            self,

            output_dir="output/models"

    ):

        self.ml.load_model(

            output_dir=output_dir

        )

        print()

        print("=" * 60)

        print("HYBRID CONTROLLER")

        print("=" * 60)

        print("Machine Learning Model Loaded")

        print("=" * 60)
    # =====================================================
    # Hybrid Control
    # =====================================================

    def control(

            self,

            rpm_error,

            delta_rpm,

            temperature_error,

            delta_temperature,

            rpm,

            fan_rpm,

            temperature

    ):

        # ------------------------------------------
        # Fuzzy Controller
        # ------------------------------------------

        fuzzy_output = self.fuzzy.control(

            rpm_error,

            delta_rpm,

            temperature_error,

            delta_temperature

        )

        # ------------------------------------------
        # Machine Learning Residual Corrector
        # ------------------------------------------

        ml_output = self.ml.predict(

            rpm=rpm,

            fan_rpm=fan_rpm,

            temperature=temperature,

            rpm_error=rpm_error,

            delta_rpm=delta_rpm,

            temperature_error=temperature_error,

            delta_temperature=delta_temperature

        )

        # ------------------------------------------
        # Bobot Kepercayaan (Confidence Weight)
        # w = 1 saat ML yakin (STD kecil)
        # w -> 0 saat ML ragu (STD >= threshold)
        # ------------------------------------------

        motor_weight = float(
            np.clip(
                1.0 - ml_output["MotorSTD"] / self.confidence_threshold,
                0.0,
                1.0
            )
        )

        fan_weight = float(
            np.clip(
                1.0 - ml_output["FanSTD"] / self.confidence_threshold,
                0.0,
                1.0
            )
        )

        # ------------------------------------------
        # Motor PWM = Fuzzy + (w * Koreksi ML)
        # ------------------------------------------

        motor_pwm = fuzzy_output["MotorPWM"] + (
            motor_weight * ml_output["MotorResidual"]
        )

        motor_pwm = float(
            np.clip(motor_pwm, *self.fuzzy.motor_pwm_range)
        )

        # ------------------------------------------
        # Fan PWM = Fuzzy + (w * Koreksi ML)
        # ------------------------------------------

        fan_pwm = fuzzy_output["FanPWM"] + (
            fan_weight * ml_output["FanResidual"]
        )

        fan_pwm = float(
            np.clip(fan_pwm, *self.fuzzy.fan_pwm_range)
        )

        motor_method = "Hybrid (Fuzzy+ML)" if motor_weight > 0 else "Fuzzy"

        fan_method = "Hybrid (Fuzzy+ML)" if fan_weight > 0 else "Fuzzy"

        self.last_method = {

            "Motor": motor_method,

            "Fan": fan_method

        }

        self.last_output = {

            "MotorPWM": motor_pwm,

            "FanPWM": fan_pwm

        }
        self.history.append({

            "MotorPWM": motor_pwm,

            "FanPWM": fan_pwm,

            "FuzzyMotorPWM": fuzzy_output["MotorPWM"],

            "FuzzyFanPWM": fuzzy_output["FanPWM"],

            "MotorCorrection": motor_weight * ml_output["MotorResidual"],

            "FanCorrection": fan_weight * ml_output["FanResidual"],

            "MotorMethod": motor_method,

            "FanMethod": fan_method,

            "MotorWeight": motor_weight,

            "FanWeight": fan_weight,

            "MotorSTD": ml_output["MotorSTD"],

            "FanSTD": ml_output["FanSTD"]

        })

        self.control_count += 1
        return {

            "MotorPWM": motor_pwm,

            "FanPWM": fan_pwm,

            "FuzzyMotorPWM": fuzzy_output["MotorPWM"],

            "FuzzyFanPWM": fuzzy_output["FanPWM"],

            "MotorCorrection": motor_weight * ml_output["MotorResidual"],

            "FanCorrection": fan_weight * ml_output["FanResidual"],

            "MotorMethod": motor_method,

            "FanMethod": fan_method,

            "MotorWeight": motor_weight,

            "FanWeight": fan_weight,

            "MotorSTD": ml_output["MotorSTD"],

            "FanSTD": ml_output["FanSTD"]

        }
    # =====================================================
    # Summary
    # =====================================================

    def summary(self):

        print()

        print("=" * 70)

        print("HYBRID CONTROLLER SUMMARY")

        print("=" * 70)

        if self.last_output is None:

            print("Belum ada proses kontrol.")

            print("=" * 70)

            return

        print(f"Motor PWM      : {self.last_output['MotorPWM']:.2f}")

        print(f"Fan PWM        : {self.last_output['FanPWM']:.2f}")

        print()

        print(f"Motor Method   : {self.last_method['Motor']}")

        print(f"Fan Method     : {self.last_method['Fan']}")

        last = self.history[-1]

        print()

        print(f"Motor STD      : {last['MotorSTD']:.4f}")

        print(f"Fan STD        : {last['FanSTD']:.4f}")

        print()

        print(f"Control Count  : {self.control_count}")

        print("=" * 70)
    # =====================================================
    # String Representation
    # =====================================================

    def __str__(self):

        if self.last_output is None:

            return "HybridController(Not Initialized)"

        return (

            f"HybridController("

            f"Motor={self.last_method['Motor']}, "

            f"Fan={self.last_method['Fan']})"

        )
    # =====================================================
    # Number of Control Cycle
    # =====================================================

    def __len__(self):

        return self.control_count
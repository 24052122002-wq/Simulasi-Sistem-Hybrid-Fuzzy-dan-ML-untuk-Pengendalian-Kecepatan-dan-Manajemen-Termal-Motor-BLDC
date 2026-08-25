import os

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

from src.fuzzy_controller import FuzzyController
from src.machine_learning import MachineLearning
from src.thermal_model import ThermalModel
from src.config import FanConfig


class Evaluation:

    """
    ===========================================================
                    CONTROLLER EVALUATION

    Membandingkan tiga strategi kontrol:

        • Fuzzy Logic
        • Machine Learning
        • Hybrid (Fuzzy + Machine Learning)

    Dua jenis metrik dihitung:

        1. STATIC ACCURACY
           MAE, RMSE, R² dari Output PWM (Motor & Fan)
           terhadap Fuzzy sebagai ground truth
           (karena dataset ML dilabeli oleh Fuzzy Controller).

        2. DYNAMIC RESPONSE
           Rise Time, Settling Time, Overshoot
           dari uji step-response suhu motor
           (closed-loop, menggunakan Fan PWM sebagai aktuator).

    ===========================================================
    CATATAN PENTING - ASUMSI AKTUATOR FAN

    Data hasil pengukuran (pendinginan.xlsx) hanya merekam Duty
    PWM pada rentang sangat sempit (~18-19%) dengan korelasi ke
    RPM fan yang nyaris nol (r ≈ 0.016). Artinya regresi
    "Duty PWM -> Fan RPM" pada STEP 5 (model_pwm_rpm.pkl) TIDAK
    layak dipakai untuk mensimulasikan respons dinamis, karena
    variasi PWM yang sesungguhnya belum pernah diuji di data
    aslinya.

    Sebagai gantinya, modul ini memakai ASUMSI AKTUATOR IDEAL:

        FanRPM = (FanPWM / 255) * FanConfig.MAX_RPM

    yaitu pemetaan linear PWM (0-255) ke RPM (0-FanConfig.MAX_RPM),
    sesuai skala yang sama dipakai saat generate_dataset.py
    membuat data training Fuzzy/ML. Ini adalah asumsi desain
    (bukan hasil regresi data), dan sebaiknya disebutkan sebagai
    limitasi/asumsi pada laporan penelitian. Ganti method
    `fan_pwm_to_rpm()` di bawah kalau nanti tersedia data
    karakterisasi aktuator fan yang lebih baik.
    ===========================================================
    """

    def __init__(
            self,
            confidence_threshold=10.0
    ):

        self.confidence_threshold = confidence_threshold

        self.fuzzy = FuzzyController()

        self.ml = MachineLearning()

        self.thermal = ThermalModel()

        self.static_result = None

        self.static_metric = None

        self.dynamic_result = {}

        self.dynamic_metric = None

    # =====================================================
    # Load Machine Learning Model
    # =====================================================

    def load_models(
            self,
            output_dir="output/models"
    ):

        self.ml.load_model(
            output_dir=output_dir
        )

    # =====================================================
    # Load Thermal Parameter
    # =====================================================

    def load_thermal_parameter(
            self,
            filename="output/optimization/best_parameter.csv"
    ):

        self.thermal.load_parameter(filename)

    # =====================================================
    # Hybrid Decision
    # (logika switching sama persis dengan HybridController,
    #  ditulis ulang di sini supaya Fuzzy & ML tidak perlu
    #  dihitung dua kali per sample)
    # =====================================================

    def _hybrid_decision(
            self,
            fuzzy_output,
            ml_output
    ):

        # ------------------------------------------
        # Bobot Kepercayaan (Confidence Weight)
        # w = 1 saat ML yakin (STD kecil)
        # w -> 0 saat ML ragu (STD >= threshold)
        # (logika identik dengan HybridController.control)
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

        motor_pwm = fuzzy_output["MotorPWM"] + (
            motor_weight * ml_output["MotorResidual"]
        )

        motor_pwm = float(
            np.clip(motor_pwm, *self.fuzzy.motor_pwm_range)
        )

        fan_pwm = fuzzy_output["FanPWM"] + (
            fan_weight * ml_output["FanResidual"]
        )

        fan_pwm = float(
            np.clip(fan_pwm, *self.fuzzy.fan_pwm_range)
        )

        motor_method = "Hybrid (Fuzzy+ML)" if motor_weight > 0 else "Fuzzy"
        fan_method = "Hybrid (Fuzzy+ML)" if fan_weight > 0 else "Fuzzy"

        return {
            "MotorPWM": motor_pwm,
            "FanPWM": fan_pwm,
            "MotorMethod": motor_method,
            "FanMethod": fan_method,
            "MotorWeight": motor_weight,
            "FanWeight": fan_weight
        }

    # =====================================================
    # STATIC ACCURACY EVALUATION
    # =====================================================

    def static_accuracy(
            self,
            dataset_path="output/dataset/dataset.csv",
            n_sample=300
    ):

        print()
        print("=" * 70)
        print("STATIC ACCURACY EVALUATION")
        print("=" * 70)
        print("Ground truth : Output Fuzzy Controller (label dataset)")
        print(f"Jumlah Sample : {n_sample}")
        print()

        dataset = pd.read_csv(dataset_path)

        sample = dataset.iloc[:n_sample].reset_index(drop=True)

        records = []

        for i in range(len(sample)):

            row = sample.iloc[i]

            fuzzy_output = self.fuzzy.control(
                rpm_error=float(row["RPMError"]),
                delta_rpm=float(row["DeltaRPM"]),
                temperature_error=float(row["TemperatureError"]),
                delta_temperature=float(row["DeltaTemperature"])
            )

            ml_output = self.ml.predict(
                rpm=float(row["RPM"]),
                fan_rpm=float(row["FanRPM"]),
                temperature=float(row["Temperature"]),
                rpm_error=float(row["RPMError"]),
                delta_rpm=float(row["DeltaRPM"]),
                temperature_error=float(row["TemperatureError"]),
                delta_temperature=float(row["DeltaTemperature"])
            )

            hybrid_output = self._hybrid_decision(
                fuzzy_output,
                ml_output
            )

            # Prediksi ML murni (koreksi residual diterapkan penuh,
            # tanpa peredaman confidence weight) : Fuzzy + Residual_ML
            ml_motor_pwm = float(
                np.clip(
                    fuzzy_output["MotorPWM"] + ml_output["MotorResidual"],
                    *self.fuzzy.motor_pwm_range
                )
            )

            ml_fan_pwm = float(
                np.clip(
                    fuzzy_output["FanPWM"] + ml_output["FanResidual"],
                    *self.fuzzy.fan_pwm_range
                )
            )

            records.append({
                "FuzzyMotorPWM": row["MotorPWM"],
                "FuzzyFanPWM": row["FanPWM"],
                "MLMotorPWM": ml_motor_pwm,
                "MLFanPWM": ml_fan_pwm,
                "HybridMotorPWM": hybrid_output["MotorPWM"],
                "HybridFanPWM": hybrid_output["FanPWM"],
                "HybridMotorMethod": hybrid_output["MotorMethod"],
                "HybridFanMethod": hybrid_output["FanMethod"]
            })

            if (i + 1) % 50 == 0:
                print(f"{i + 1} / {len(sample)} sample selesai...")

        self.static_result = pd.DataFrame(records)

        self.static_metric = self._compute_static_metric(
            self.static_result
        )

        self._print_static_metric()

        return self.static_metric

    # =====================================================
    # Hitung MAE, RMSE, R2 (ML & Hybrid terhadap Fuzzy)
    # =====================================================

    def _compute_static_metric(
            self,
            df
    ):

        metric = {}

        pairs = {
            "Machine Learning": ("MLMotorPWM", "MLFanPWM"),
            "Hybrid": ("HybridMotorPWM", "HybridFanPWM")
        }

        for method, (motor_col, fan_col) in pairs.items():

            metric[method] = {

                "Motor": self._metric_pair(
                    df["FuzzyMotorPWM"],
                    df[motor_col]
                ),

                "Fan": self._metric_pair(
                    df["FuzzyFanPWM"],
                    df[fan_col]
                )

            }

        return metric

    @staticmethod
    def _metric_pair(
            y_true,
            y_pred
    ):

        mae = mean_absolute_error(y_true, y_pred)

        rmse = np.sqrt(mean_squared_error(y_true, y_pred))

        r2 = r2_score(y_true, y_pred)

        return {
            "MAE": mae,
            "RMSE": rmse,
            "R2": r2
        }

    def _print_static_metric(self):

        print()
        print("=" * 70)
        print("STATIC ACCURACY RESULT")
        print("(dibandingkan terhadap Fuzzy Controller sebagai ground truth)")
        print("=" * 70)

        for method, result in self.static_metric.items():

            print()
            print(method)
            print("-" * 40)

            for output, m in result.items():
                print(
                    f"{output:6s} "
                    f"MAE={m['MAE']:.4f}  "
                    f"RMSE={m['RMSE']:.4f}  "
                    f"R2={m['R2']:.4f}"
                )

        print("=" * 70)

    # =====================================================
    # Simpan & Plot Hasil Statis
    # =====================================================

    def save_static(
            self,
            result_filename="output/evaluation/static_result.csv",
            metric_filename="output/evaluation/static_metric.csv"
    ):

        os.makedirs(
            os.path.dirname(result_filename),
            exist_ok=True
        )

        self.static_result.to_csv(
            result_filename,
            index=False
        )

        rows = []

        for method, result in self.static_metric.items():
            for output, m in result.items():
                rows.append({
                    "Method": method,
                    "Output": output,
                    "MAE": m["MAE"],
                    "RMSE": m["RMSE"],
                    "R2": m["R2"]
                })

        pd.DataFrame(rows).to_csv(
            metric_filename,
            index=False
        )

    def plot_static(
            self,
            filename="output/evaluation/static_metric.png"
    ):

        os.makedirs(
            os.path.dirname(filename),
            exist_ok=True
        )

        methods = list(self.static_metric.keys())

        outputs = ["Motor", "Fan"]

        fig, axes = plt.subplots(1, 2, figsize=(12, 5))

        for ax, metric_name in zip(axes, ["MAE", "RMSE"]):

            width = 0.35

            x = np.arange(len(outputs))

            for i, method in enumerate(methods):

                values = [
                    self.static_metric[method][o][metric_name]
                    for o in outputs
                ]

                ax.bar(
                    x + i * width,
                    values,
                    width,
                    label=method
                )

            ax.set_xticks(x + width / 2)
            ax.set_xticklabels(outputs)
            ax.set_ylabel(metric_name)
            ax.set_title(f"{metric_name} terhadap Fuzzy (Ground Truth)")
            ax.legend()
            ax.grid(True, axis="y")

        plt.tight_layout()
        plt.savefig(filename, dpi=300)
        plt.close()

    # =====================================================
    # Simulasi Replay Data Riil (Closed Loop)
    # =====================================================
    #
    # Mereplay trayektori RPM RIIL dari motor_test (data yang
    # sama dipakai memvalidasi model termal, R²=0.77), dengan
    # Fan RPM historis DIGANTI oleh keputusan tiap controller.
    #
    # Setelah data riil habis, RPM dilanjutkan memakai nilai
    # TERAKHIR yang benar-benar tercatat (pada data ini motor
    # memang berhenti, RPM -> 0) selama `phase2_duration` detik
    # tambahan, dengan langkah waktu lebih besar (`phase2_dt`)
    # supaya efisien dihitung. Karena RPM=0 -> heat generation=0,
    # kelanjutan ini AMAN (tidak ekstrapolasi RPM tinggi yang
    # tidak realistis) dan cukup untuk mengamati proses
    # pendinginan alami sampai mendekati steady-state.

    def simulate_replay(
            self,
            method,
            motor_df,
            temp_setpoint,
            phase2_duration=15000,
            phase2_dt=50
    ):

        temperature = float(motor_df.iloc[0]["Temperatur"])

        temperature_error_prev = temperature - temp_setpoint

        fan_rpm_prev = 0.0

        records = []

        time = 0.0

        # ---- Phase 1 : replay RPM riil (dt = 1, sesuai data) ----

        for i in range(len(motor_df)):

            rpm = float(motor_df.iloc[i]["RPM"])

            temperature_error = temperature - temp_setpoint

            delta_temperature = temperature_error - temperature_error_prev

            motor_pwm, fan_pwm = self._controller_step(
                method=method,
                rpm_target=rpm,
                temperature=temperature,
                temperature_error=temperature_error,
                delta_temperature=delta_temperature,
                fan_rpm_prev=fan_rpm_prev
            )

            fan_rpm = self.fan_pwm_to_rpm(fan_pwm)

            records.append({
                "Time": time,
                "Phase": "Replay",
                "RPM": rpm,
                "Temperature": temperature,
                "TemperatureError": temperature_error,
                "MotorPWM": motor_pwm,
                "FanPWM": fan_pwm,
                "FanRPM": fan_rpm
            })

            next_temperature, _, _ = self.thermal.thermal_step(
                temperature=temperature,
                rpm=rpm,
                fan_rpm=fan_rpm,
                dt=1
            )

            temperature_error_prev = temperature_error
            fan_rpm_prev = fan_rpm
            temperature = next_temperature
            time += 1

        # ---- Phase 2 : RPM dipertahankan di nilai terakhir ----
        # (pada motor_test RPM terakhir = 0, motor benar-benar
        #  berhenti, sehingga kelanjutan ini aman/tidak dipaksakan)

        rpm_final = float(motor_df.iloc[-1]["RPM"])

        n_step_phase2 = int(phase2_duration / phase2_dt)

        for step in range(n_step_phase2):

            temperature_error = temperature - temp_setpoint

            delta_temperature = temperature_error - temperature_error_prev

            motor_pwm, fan_pwm = self._controller_step(
                method=method,
                rpm_target=rpm_final,
                temperature=temperature,
                temperature_error=temperature_error,
                delta_temperature=delta_temperature,
                fan_rpm_prev=fan_rpm_prev
            )

            fan_rpm = self.fan_pwm_to_rpm(fan_pwm)

            records.append({
                "Time": time,
                "Phase": "Cooldown",
                "RPM": rpm_final,
                "Temperature": temperature,
                "TemperatureError": temperature_error,
                "MotorPWM": motor_pwm,
                "FanPWM": fan_pwm,
                "FanRPM": fan_rpm
            })

            next_temperature, _, _ = self.thermal.thermal_step(
                temperature=temperature,
                rpm=rpm_final,
                fan_rpm=fan_rpm,
                dt=phase2_dt
            )

            temperature_error_prev = temperature_error
            fan_rpm_prev = fan_rpm
            temperature = next_temperature
            time += phase2_dt

        result = pd.DataFrame(records)

        self.dynamic_result[method] = result

        return result

    def _controller_step(
            self,
            method,
            rpm_target,
            temperature,
            temperature_error,
            delta_temperature,
            fan_rpm_prev
    ):

        fuzzy_output = self.fuzzy.control(
            rpm_error=0.0,
            delta_rpm=0.0,
            temperature_error=temperature_error,
            delta_temperature=delta_temperature
        )

        if method == "Fuzzy":

            return fuzzy_output["MotorPWM"], fuzzy_output["FanPWM"]

        ml_output = self.ml.predict(
            rpm=rpm_target,
            fan_rpm=fan_rpm_prev,
            temperature=temperature,
            rpm_error=0.0,
            delta_rpm=0.0,
            temperature_error=temperature_error,
            delta_temperature=delta_temperature
        )

        if method == "Machine Learning":

            # Prediksi ML murni : Fuzzy + Residual_ML (tanpa
            # peredaman confidence weight), konsisten dengan
            # definisi "MLMotorPWM"/"MLFanPWM" pada static_accuracy
            motor_pwm = float(
                np.clip(
                    fuzzy_output["MotorPWM"] + ml_output["MotorResidual"],
                    *self.fuzzy.motor_pwm_range
                )
            )

            fan_pwm = float(
                np.clip(
                    fuzzy_output["FanPWM"] + ml_output["FanResidual"],
                    *self.fuzzy.fan_pwm_range
                )
            )

            return motor_pwm, fan_pwm

        # method == "Hybrid"

        hybrid_output = self._hybrid_decision(
            fuzzy_output,
            ml_output
        )

        return hybrid_output["MotorPWM"], hybrid_output["FanPWM"]

    # =====================================================
    # Konversi Fan PWM (0-255) -> Fan RPM
    # (ASUMSI AKTUATOR IDEAL - lihat catatan di docstring class)
    # =====================================================

    def fan_pwm_to_rpm(
            self,
            fan_pwm
    ):

        fan_pwm = np.clip(fan_pwm, 0, 255)

        fan_rpm = (fan_pwm / 255.0) * FanConfig.MAX_RPM

        return float(fan_rpm)

    # =====================================================
    # Hitung Rise Time, Settling Time, Overshoot
    # =====================================================

    @staticmethod
    def response_metrics(
            time,
            temperature,
            setpoint,
            tolerance=0.02
    ):

        time = np.array(time)

        temperature = np.array(temperature)

        t0 = temperature[0]

        t_final = temperature[-1]

        delta = t_final - t0

        if abs(delta) < 1e-6:

            return {
                "RiseTime": np.nan,
                "SettlingTime": np.nan,
                "Overshoot": 0.0,
                "SteadyStateError": t_final - setpoint
            }

        low = t0 + 0.1 * delta

        high = t0 + 0.9 * delta

        if delta > 0:
            idx_low = int(np.argmax(temperature >= low))
            idx_high = int(np.argmax(temperature >= high))
        else:
            idx_low = int(np.argmax(temperature <= low))
            idx_high = int(np.argmax(temperature <= high))

        if idx_high > idx_low:
            rise_time = time[idx_high] - time[idx_low]
        else:
            rise_time = np.nan

        band = tolerance * abs(delta)

        within_band = np.abs(temperature - t_final) <= band

        settling_time = np.nan

        for i in range(len(within_band)):

            if within_band[i:].all():
                settling_time = time[i]
                break

        if delta > 0:
            overshoot = max(
                0.0,
                (temperature.max() - t_final) / abs(delta) * 100
            )
        else:
            overshoot = max(
                0.0,
                (t_final - temperature.min()) / abs(delta) * 100
            )

        return {
            "RiseTime": rise_time,
            "SettlingTime": settling_time,
            "Overshoot": overshoot,
            "SteadyStateError": t_final - setpoint
        }

    # =====================================================
    # Bandingkan Dynamic Response (Fuzzy vs ML vs Hybrid)
    # =====================================================

    def compare_dynamic(
            self,
            motor_df,
            temp_setpoint=35.0,
            phase2_duration=15000,
            phase2_dt=50
    ):

        print()
        print("=" * 70)
        print("DYNAMIC RESPONSE EVALUATION")
        print("=" * 70)
        print("Skema uji : Replay RPM riil (motor_test) + Fan PWM dari")
        print("            tiap controller, dilanjutkan fase Cooldown")
        print("            (RPM dipertahankan di nilai terakhir data riil)")
        print(f"Jumlah Data Riil : {len(motor_df)} s")
        print(f"Temp Setpoint    : {temp_setpoint:.1f} °C")
        print(f"Durasi Cooldown  : {phase2_duration} s "
              f"(langkah {phase2_dt} s)")
        print("=" * 70)

        rows = []

        for method in ["Fuzzy", "Machine Learning", "Hybrid"]:

            print()
            print(f"Menjalankan simulasi : {method} ...")

            result = self.simulate_replay(
                method=method,
                motor_df=motor_df,
                temp_setpoint=temp_setpoint,
                phase2_duration=phase2_duration,
                phase2_dt=phase2_dt
            )

            cooldown = result[result["Phase"] == "Cooldown"]

            metric = self.response_metrics(
                time=cooldown["Time"],
                temperature=cooldown["Temperature"],
                setpoint=temp_setpoint
            )

            metric["Method"] = method

            rows.append(metric)

        self.dynamic_metric = pd.DataFrame(rows)[

            ["Method", "RiseTime", "SettlingTime",
             "Overshoot", "SteadyStateError"]

        ]

        self._print_dynamic_metric()

        return self.dynamic_metric

    def _print_dynamic_metric(self):

        print()
        print("=" * 70)
        print("DYNAMIC RESPONSE RESULT")
        print("=" * 70)

        for _, row in self.dynamic_metric.iterrows():

            print()
            print(row["Method"])
            print("-" * 40)
            print(f"Rise Time          : {row['RiseTime']:.2f} s")
            print(f"Settling Time      : {row['SettlingTime']:.2f} s")
            print(f"Overshoot          : {row['Overshoot']:.2f} %")
            print(f"Steady State Error : {row['SteadyStateError']:.3f} °C")

        print("=" * 70)

    # =====================================================
    # Simpan & Plot Hasil Dinamis
    # =====================================================

    def save_dynamic(
            self,
            output_dir="output/evaluation"
    ):

        os.makedirs(
            output_dir,
            exist_ok=True
        )

        for method, result in self.dynamic_result.items():

            safe_name = method.lower().replace(" ", "_")

            result.to_csv(
                os.path.join(
                    output_dir,
                    f"step_response_{safe_name}.csv"
                ),
                index=False
            )

        self.dynamic_metric.to_csv(
            os.path.join(output_dir, "dynamic_metric.csv"),
            index=False
        )

    def plot_dynamic(
            self,
            filename="output/evaluation/step_response.png",
            setpoint=35.0
    ):

        os.makedirs(
            os.path.dirname(filename),
            exist_ok=True
        )

        plt.figure(figsize=(10, 5))

        for method, result in self.dynamic_result.items():

            plt.plot(
                result["Time"],
                result["Temperature"],
                linewidth=2,
                label=method
            )

        first_result = next(iter(self.dynamic_result.values()))

        cooldown_start = first_result[
            first_result["Phase"] == "Cooldown"
        ]["Time"].min()

        plt.axvline(
            cooldown_start,
            color="gray",
            linestyle=":",
            linewidth=1,
            label="Motor Berhenti (Cooldown Mulai)"
        )

        plt.axhline(
            setpoint,
            color="black",
            linestyle="--",
            linewidth=1,
            label="Setpoint"
        )

        plt.xlabel("Time (s)")
        plt.ylabel("Temperature (°C)")
        plt.title(
            "Replay RPM Riil + Cooldown - "
            "Fuzzy vs Machine Learning vs Hybrid"
        )
        plt.grid(True)
        plt.legend()
        plt.tight_layout()
        plt.savefig(filename, dpi=300)
        plt.close()

    # =====================================================
    # Simpan Laporan Ringkasan (Static + Dynamic)
    # =====================================================

    def save_report(
            self,
            filename="output/evaluation/evaluation_summary.txt"
    ):

        os.makedirs(
            os.path.dirname(filename),
            exist_ok=True
        )

        with open(filename, "w") as f:

            f.write("=" * 70 + "\n")
            f.write("EVALUATION SUMMARY\n")
            f.write("FUZZY vs MACHINE LEARNING vs HYBRID\n")
            f.write("=" * 70 + "\n\n")

            f.write("1. STATIC ACCURACY (terhadap Fuzzy sebagai ground truth)\n")
            f.write("-" * 70 + "\n")

            if self.static_metric is not None:

                for method, result in self.static_metric.items():

                    f.write(f"\n{method}\n")

                    for output, m in result.items():
                        f.write(
                            f"  {output:6s} "
                            f"MAE={m['MAE']:.4f}  "
                            f"RMSE={m['RMSE']:.4f}  "
                            f"R2={m['R2']:.4f}\n"
                        )

            f.write("\n\n2. DYNAMIC RESPONSE (replay RPM riil + cooldown)\n")
            f.write("-" * 70 + "\n")
            f.write(
                "Metrik dihitung dari fase Cooldown (setelah RPM data riil\n"
                "berakhir di 0, motor benar-benar berhenti), sehingga aman\n"
                "dari ekstrapolasi RPM tinggi yang tidak realistis.\n"
            )

            if self.dynamic_metric is not None:

                for _, row in self.dynamic_metric.iterrows():

                    f.write(f"\n{row['Method']}\n")
                    f.write(f"  Rise Time          : {row['RiseTime']:.2f} s\n")
                    f.write(f"  Settling Time      : {row['SettlingTime']:.2f} s\n")
                    f.write(f"  Overshoot          : {row['Overshoot']:.2f} %\n")
                    f.write(
                        f"  Steady State Error : "
                        f"{row['SteadyStateError']:.3f} °C\n"
                    )

            f.write("\n" + "=" * 70 + "\n")
            f.write(
                "CATATAN:\n"
                "1. Fan PWM->RPM memakai asumsi aktuator linear ideal\n"
                "   (0-255 -> 0-FanConfig.MAX_RPM), bukan hasil regresi\n"
                "   data pendinginan.xlsx (variasi PWM data asli terlalu\n"
                "   sempit untuk regresi yang valid).\n"
                "2. Fase Replay memakai RPM riil dari motor_test (data\n"
                "   yang sama untuk validasi model termal, R2=0.77).\n"
                "   Fase Cooldown melanjutkan RPM=0 sesuai kondisi nyata\n"
                "   di akhir data (motor berhenti), bukan asumsi baru.\n"
            )

    # =====================================================
    # String Representation
    # =====================================================

    def __str__(self):

        return (
            f"Evaluation("
            f"Static={'OK' if self.static_metric else 'Belum'}, "
            f"Dynamic={'OK' if self.dynamic_metric is not None else 'Belum'})"
        )
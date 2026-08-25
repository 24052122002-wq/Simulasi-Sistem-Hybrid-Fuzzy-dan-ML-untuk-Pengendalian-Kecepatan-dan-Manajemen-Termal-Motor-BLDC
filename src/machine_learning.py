import os
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

from sklearn.ensemble import RandomForestRegressor

from src.fuzzy_controller import FuzzyController


class MachineLearning:

    """
    ==========================================================
                    MACHINE LEARNING MODULE
                    (RESIDUAL CORRECTOR)
    ==========================================================

    Modul ini TIDAK menggantikan Fuzzy Logic Controller.
    Machine Learning (Random Forest Regressor) di sini berperan
    sebagai *residual corrector* : mempelajari SELISIH (residual)
    antara keluaran Fuzzy Controller (berbasis rule-base) dengan
    kondisi operasi NYATA (data hasil pengujian motor & kipas),
    lalu memprediksi koreksi adaptif yang ditambahkan ke keluaran
    Fuzzy pada saat runtime :

        Output_akhir = Output_Fuzzy + Koreksi_ML(state)

    Dataset residual dibangun dari data operasi nyata hasil
    sinkronisasi (output/synchronized_data.csv), BUKAN dataset
    sintetis, supaya koreksi yang dipelajari benar-benar
    merepresentasikan penyimpangan Fuzzy terhadap perilaku motor
    dan kipas yang sesungguhnya (lihat build_dataset()).

    Input (fitur, sama seperti Fuzzy Controller) :
        1. RPM
        2. Temperature
        3. FanRPM
        4. RPMError
        5. DeltaRPM
        6. TemperatureError
        7. DeltaTemperature

    Output (residual / koreksi, BUKAN PWM absolut) :
        1. MotorResidual  (koreksi untuk Motor PWM)
        2. FanResidual    (koreksi untuk Fan PWM)

    ==========================================================
    """

    def __init__(self):

        # ==================================================
        # Dataset
        # ==================================================

        self.dataset = None

        # ==================================================
        # Feature & Target
        # ==================================================

        self.feature_name = [

            "RPM",

            "Temperature",

            "FanRPM",

            "RPMError",

            "DeltaRPM",

            "TemperatureError",

            "DeltaTemperature"

        ]

        self.X = None

        self.y_motor = None

        self.y_fan = None

        # ==================================================
        # Training & Testing Data
        # ==================================================

        self.X_train = None

        self.X_test = None

        self.y_motor_train = None

        self.y_motor_test = None

        self.y_fan_train = None

        self.y_fan_test = None

        # ==================================================
        # Random Forest Model
        # ==================================================

        # Kedalaman pohon dikurangi (12 -> 6) dan minimum sampel
        # per leaf dinaikkan dibanding versi sebelumnya, karena
        # dataset residual sekarang berasal dari data operasi
        # nyata yang jumlahnya jauh lebih kecil (ratusan baris)
        # dibanding dataset sintetis sebelumnya (5000 baris),
        # sehingga lebih rawan overfitting.

        self.motor_model = RandomForestRegressor(

            n_estimators=200,

            max_depth=6,

            min_samples_split=4,

            min_samples_leaf=3,

            random_state=42

        )

        self.fan_model = RandomForestRegressor(

            n_estimators=200,

            max_depth=6,

            min_samples_split=4,

            min_samples_leaf=3,

            random_state=42

        )

        # ==================================================
        # Prediction
        # ==================================================

        self.motor_prediction = None

        self.fan_prediction = None

        # ==================================================
        # Evaluation Result
        # ==================================================

        self.result = {}

        # ==================================================
        # Feature Importance
        # ==================================================

        self.motor_importance = None

        self.fan_importance = None

        # ==================================================
        # Status
        # ==================================================

        self.is_trained = False
    # =====================================================
    # Load Dataset
    # =====================================================

    def load_dataset(

            self,

            filename

    ):

        if not os.path.exists(filename):

            raise FileNotFoundError(

                f"Dataset tidak ditemukan:\n{filename}"

            )

        self.dataset = pd.read_csv(

            filename

        )

        print()

        print("=" * 60)

        print("DATASET BERHASIL DIMUAT")

        print("=" * 60)

        print(f"Jumlah Data   : {len(self.dataset)}")

        print(f"Jumlah Kolom  : {len(self.dataset.columns)}")

        print("=" * 60)

        return self.dataset

    # =====================================================
    # Build Residual Dataset dari Data Operasi Nyata
    # =====================================================
    #
    # Membangun dataset training untuk ML sebagai residual
    # corrector, berdasarkan data hasil sinkronisasi motor
    # (operasi_motor.xlsx) dan kipas pendingin (pendinginan.xlsx)
    # yang sudah digabung pada satu basis waktu (Time_s) oleh
    # Synchronizer -> output/synchronized_data.csv.
    #
    # Karena rig pengujian tidak merekam PWM aktual pengendali
    # motor (hanya SpeedLevel 1-5), MotorPWM_aktual didekati
    # secara linear dari SpeedLevel (proxy), sedangkan FanPWM
    # aktual memakai Duty_PWM_Persen yang memang terekam langsung
    # (bukan proxy). Asumsi ini dicatat sebagai limitasi
    # penelitian.
    #
    #   MotorPWM_aktual (proxy) = (SpeedLevel / 5) * 255
    #   FanPWM_aktual           = (Duty_PWM_Persen / 100) * 255
    #
    # Residual (target ML) = Aktual - Fuzzy(state yang sama)
    # =====================================================

    def build_dataset(
            self,
            sync_path="output/synchronized_data.csv",
            target_temperature=35.0
    ):

        if not os.path.exists(sync_path):

            raise FileNotFoundError(
                f"Data sinkronisasi tidak ditemukan:\n{sync_path}"
            )

        raw = pd.read_csv(sync_path).sort_values(
            "Time_s"
        ).reset_index(drop=True)

        fuzzy = FuzzyController()

        # -----------------------------------------------
        # Fitur (state) dari data operasi nyata
        # -----------------------------------------------

        data = pd.DataFrame()

        data["RPM"] = raw["RPM"]
        data["Temperature"] = raw["Temperatur"]
        data["FanRPM"] = raw["FanRPM"]

        data["RPMError"] = raw["RPM_Target"] - raw["RPM"]
        data["DeltaRPM"] = raw["RPM"].diff().fillna(0.0)

        data["TemperatureError"] = raw["Temperatur"] - target_temperature
        data["DeltaTemperature"] = raw["Temperatur"].diff().fillna(0.0)

        # -----------------------------------------------
        # Output Fuzzy pada state yang sama (baseline)
        # -----------------------------------------------

        fuzzy_motor = []
        fuzzy_fan = []

        for _, row in data.iterrows():

            output = fuzzy.control(
                rpm_error=float(row["RPMError"]),
                delta_rpm=float(row["DeltaRPM"]),
                temperature_error=float(row["TemperatureError"]),
                delta_temperature=float(row["DeltaTemperature"])
            )

            fuzzy_motor.append(output["MotorPWM"])
            fuzzy_fan.append(output["FanPWM"])

        data["FuzzyMotorPWM"] = fuzzy_motor
        data["FuzzyFanPWM"] = fuzzy_fan

        # -----------------------------------------------
        # PWM aktual (ground truth data operasi nyata)
        # -----------------------------------------------

        actual_motor_pwm = (raw["SpeedLevel"] / 5.0) * 255.0
        actual_fan_pwm = (raw["Duty_PWM_Persen"] / 100.0) * 255.0

        # -----------------------------------------------
        # Residual = Aktual - Fuzzy  (target training ML)
        # -----------------------------------------------

        data["MotorResidual"] = actual_motor_pwm - data["FuzzyMotorPWM"]
        data["FanResidual"] = actual_fan_pwm - data["FuzzyFanPWM"]

        self.dataset = data

        print()
        print("=" * 60)
        print("RESIDUAL DATASET BERHASIL DIBANGUN (DATA OPERASI NYATA)")
        print("=" * 60)
        print(f"Sumber        : {sync_path}")
        print(f"Jumlah Data   : {len(self.dataset)}")
        print(
            f"Motor Residual (mean/std) : "
            f"{data['MotorResidual'].mean():.3f} / "
            f"{data['MotorResidual'].std():.3f}"
        )
        print(
            f"Fan Residual   (mean/std) : "
            f"{data['FanResidual'].mean():.3f} / "
            f"{data['FanResidual'].std():.3f}"
        )
        print("=" * 60)

        return self.dataset

    # =====================================================
    # Data Preprocessing
    # =====================================================

    def preprocessing(

            self

    ):

        if self.dataset is None:

            raise Exception(

                "Dataset belum dimuat."

            )

        # -----------------------------
        # Input Feature
        # -----------------------------

        self.X = self.dataset[

            self.feature_name

        ]

        # -----------------------------
        # Output Target (RESIDUAL, bukan PWM absolut)
        # -----------------------------

        self.y_motor = self.dataset[

            "MotorResidual"

        ]

        self.y_fan = self.dataset[

            "FanResidual"

        ]

        print()

        print("=" * 60)

        print("PREPROCESSING")

        print("=" * 60)

        print()

        print("Input Feature")

        print(self.feature_name)

        print()

        print(f"Jumlah Sampel : {len(self.X)}")

        print("=" * 60)

        return (

            self.X,

            self.y_motor,

            self.y_fan

        )


    # =====================================================
    # Split Dataset
    # =====================================================

    def split_dataset(

            self,

            test_size=0.2,

            random_state=42,

            shuffle=True

    ):

        if self.X is None:

            raise Exception(

                "Dataset belum diproses."

            )

        (

            self.X_train,

            self.X_test,

            self.y_motor_train,

            self.y_motor_test,

            self.y_fan_train,

            self.y_fan_test

        ) = train_test_split(

            self.X,

            self.y_motor,

            self.y_fan,

            test_size=test_size,

            random_state=random_state,

            shuffle=shuffle

        )

        print()

        print("=" * 60)

        print("DATASET SPLITTING")

        print("=" * 60)

        print(f"Training Data : {len(self.X_train)}")

        print(f"Testing Data  : {len(self.X_test)}")

        print("=" * 60)

        return (

            self.X_train,

            self.X_test,

            self.y_motor_train,

            self.y_motor_test,

            self.y_fan_train,

            self.y_fan_test

        )
    # =====================================================
    # Train Motor PWM Model
    # =====================================================

    def train_motor_model(

            self

    ):

        if self.X_train is None:

            raise Exception(

                "Dataset belum di-split."

            )

        print()

        print("=" * 60)

        print("TRAIN MOTOR MODEL")

        print("=" * 60)

        self.motor_model.fit(

            self.X_train,

            self.y_motor_train

        )

        self.motor_prediction = self.motor_model.predict(

            self.X_test

        )

        mae = mean_absolute_error(

            self.y_motor_test,

            self.motor_prediction

        )

        rmse = np.sqrt(

            mean_squared_error(

                self.y_motor_test,

                self.motor_prediction

            )

        )

        r2 = r2_score(

            self.y_motor_test,

            self.motor_prediction

        )

        self.result["Motor"] = {

            "Prediction": self.motor_prediction,

            "MAE": mae,

            "RMSE": rmse,

            "R2": r2

        }

        print("Motor Model Training Selesai")

        print(f"MAE  : {mae:.4f}")

        print(f"RMSE : {rmse:.4f}")

        print(f"R²   : {r2:.4f}")

        print("=" * 60)

        return self.result["Motor"]


    # =====================================================
    # Train Fan PWM Model
    # =====================================================

    def train_fan_model(

            self

    ):

        if self.X_train is None:

            raise Exception(

                "Dataset belum di-split."

            )

        print()

        print("=" * 60)

        print("TRAIN FAN MODEL")

        print("=" * 60)

        self.fan_model.fit(

            self.X_train,

            self.y_fan_train

        )

        self.fan_prediction = self.fan_model.predict(

            self.X_test

        )

        mae = mean_absolute_error(

            self.y_fan_test,

            self.fan_prediction

        )

        rmse = np.sqrt(

            mean_squared_error(

                self.y_fan_test,

                self.fan_prediction

            )

        )

        r2 = r2_score(

            self.y_fan_test,

            self.fan_prediction

        )

        self.result["Fan"] = {

            "Prediction": self.fan_prediction,

            "MAE": mae,

            "RMSE": rmse,

            "R2": r2

        }

        print("Fan Model Training Selesai")

        print(f"MAE  : {mae:.4f}")

        print(f"RMSE : {rmse:.4f}")

        print(f"R²   : {r2:.4f}")

        print("=" * 60)

        return self.result["Fan"]


    # =====================================================
    # Train All Model
    # =====================================================

    def train(

            self

    ):

        print()

        print("=" * 70)

        print("TRAINING MACHINE LEARNING")

        print("=" * 70)

        self.train_motor_model()

        self.train_fan_model()

        self.is_trained = True

        print()

        print("=" * 70)

        print("SEMUA MODEL BERHASIL DILATIH")

        print("=" * 70)

        return self.result
    # =====================================================
    # Predict Residual Koreksi (Motor & Fan)
    # =====================================================

    def predict(

            self,

            rpm,

            temperature,

            fan_rpm,

            rpm_error,

            delta_rpm,

            temperature_error,

            delta_temperature

    ):

        if self.is_trained is False:

            raise Exception(

                "Model belum dilatih atau belum dimuat."

            )

        # ---------------------------------------------
        # Input Feature
        # ---------------------------------------------

        feature = pd.DataFrame({

            "RPM": [rpm],

            "Temperature": [temperature],

            "FanRPM": [fan_rpm],

            "RPMError": [rpm_error],

            "DeltaRPM": [delta_rpm],

            "TemperatureError": [temperature_error],

            "DeltaTemperature": [delta_temperature]

        })

        # ---------------------------------------------
        # Prediction (RESIDUAL / koreksi, bukan PWM absolut)
        # ---------------------------------------------

        motor_residual = self.motor_model.predict(

            feature

        )[0]

        fan_residual = self.fan_model.predict(

            feature

        )[0]

        # ---------------------------------------------
        # Confidence
        # ---------------------------------------------

        confidence = self.confidence(

            feature

        )

        return {

            "MotorResidual": float(motor_residual),

            "FanResidual": float(fan_residual),

            "MotorSTD": confidence["MotorSTD"],

            "FanSTD": confidence["FanSTD"]

        }


    # =====================================================
    # Prediction Confidence
    # =====================================================

    def confidence(

            self,

            feature

    ):

        motor_prediction = []

        fan_prediction = []

        # ---------------------------------------------
        # Konversi ke numpy array (sekali saja)
        # Menghindari overhead validasi pandas per-pohon
        # dan warning "X has feature names, but ... was
        # fitted without feature names", karena setiap
        # pohon individual di estimators_ memang dilatih
        # tanpa nama fitur.
        # ---------------------------------------------

        feature_array = feature.to_numpy()

        # ---------------------------------------------
        # Semua pohon Motor
        # ---------------------------------------------

        for tree in self.motor_model.estimators_:

            motor_prediction.append(

                tree.predict(feature_array)[0]

            )

        # ---------------------------------------------
        # Semua pohon Fan
        # ---------------------------------------------

        for tree in self.fan_model.estimators_:

            fan_prediction.append(

                tree.predict(feature_array)[0]

            )

        motor_std = np.std(

            motor_prediction

        )

        fan_std = np.std(

            fan_prediction

        )

        return {

            "MotorSTD": float(motor_std),

            "FanSTD": float(fan_std)

        }
    # =====================================================
    # Evaluate Model
    # =====================================================

    def evaluate(

            self

    ):

        if len(self.result) == 0:

            raise Exception(

                "Model belum dilatih."

            )

        print()

        print("=" * 70)

        print("MACHINE LEARNING EVALUATION")

        print("=" * 70)

        for name in self.result:

            print()

            print(name)

            print("-" * 40)

            print(

                f"MAE  : {self.result[name]['MAE']:.4f}"

            )

            print(

                f"RMSE : {self.result[name]['RMSE']:.4f}"

            )

            print(

                f"R²   : {self.result[name]['R2']:.4f}"

            )

        print("=" * 70)

        return self.result


    # =====================================================
    # Feature Importance
    # =====================================================

    def feature_importance(

            self,

            show=True

    ):

        if self.is_trained is False:

            raise Exception(

                "Model belum dilatih."

            )

        self.motor_importance = pd.DataFrame({

            "Feature": self.feature_name,

            "Importance": self.motor_model.feature_importances_

        }).sort_values(

            by="Importance",

            ascending=False

        )

        self.fan_importance = pd.DataFrame({

            "Feature": self.feature_name,

            "Importance": self.fan_model.feature_importances_

        }).sort_values(

            by="Importance",

            ascending=False

        )

        if show:

            print()

            print("=" * 70)

            print("FEATURE IMPORTANCE")

            print("=" * 70)

            print()

            print("Motor PWM")

            print(self.motor_importance)

            print()

            print("Fan PWM")

            print(self.fan_importance)

            print("=" * 70)

        return {

            "Motor": self.motor_importance,

            "Fan": self.fan_importance

        }


    # =====================================================
    # Plot Feature Importance
    # =====================================================

    def plot_feature_importance(

            self,

            output_dir="output"

    ):

        importance = self.feature_importance(

            show=False

        )

        os.makedirs(

            output_dir,

            exist_ok=True

        )

        # ==========================================
        # Motor
        # ==========================================

        plt.figure(

            figsize=(8,5)

        )

        plt.bar(

            importance["Motor"]["Feature"],

            importance["Motor"]["Importance"]

        )

        plt.title(

            "Motor PWM Feature Importance"

        )

        plt.ylabel(

            "Importance"

        )

        plt.xticks(

            rotation=45

        )

        plt.tight_layout()

        plt.savefig(

            os.path.join(

                output_dir,

                "motor_feature_importance.png"

            ),

            dpi=300

        )

        plt.close()

        # ==========================================
        # Fan
        # ==========================================

        plt.figure(

            figsize=(8,5)

        )

        plt.bar(

            importance["Fan"]["Feature"],

            importance["Fan"]["Importance"]

        )

        plt.title(

            "Fan PWM Feature Importance"

        )

        plt.ylabel(

            "Importance"

        )

        plt.xticks(

            rotation=45

        )

        plt.tight_layout()

        plt.savefig(

            os.path.join(

                output_dir,

                "fan_feature_importance.png"

            ),

            dpi=300

        )

        plt.close()

        print()

        print("=" * 70)

        print("FEATURE IMPORTANCE BERHASIL DISIMPAN")

        print("=" * 70)

        print(

            os.path.join(

                output_dir,

                "motor_feature_importance.png"

            )

        )

        print(

            os.path.join(

                output_dir,

                "fan_feature_importance.png"

            )

        )

        print("=" * 70)
    # =====================================================
    # Evaluate Model
    # =====================================================

    def evaluate(

            self

    ):

        if len(self.result) == 0:

            raise Exception(

                "Model belum dilatih."

            )

        print()

        print("=" * 70)

        print("MACHINE LEARNING EVALUATION")

        print("=" * 70)

        for name in self.result:

            print()

            print(name)

            print("-" * 40)

            print(

                f"MAE  : {self.result[name]['MAE']:.4f}"

            )

            print(

                f"RMSE : {self.result[name]['RMSE']:.4f}"

            )

            print(

                f"R²   : {self.result[name]['R2']:.4f}"

            )

        print("=" * 70)

        return self.result


    # =====================================================
    # Feature Importance
    # =====================================================

    def feature_importance(

            self,

            show=True

    ):

        if self.is_trained is False:

            raise Exception(

                "Model belum dilatih."

            )

        self.motor_importance = pd.DataFrame({

            "Feature": self.feature_name,

            "Importance": self.motor_model.feature_importances_

        }).sort_values(

            by="Importance",

            ascending=False

        )

        self.fan_importance = pd.DataFrame({

            "Feature": self.feature_name,

            "Importance": self.fan_model.feature_importances_

        }).sort_values(

            by="Importance",

            ascending=False

        )

        if show:

            print()

            print("=" * 70)

            print("FEATURE IMPORTANCE")

            print("=" * 70)

            print()

            print("Motor PWM")

            print(self.motor_importance)

            print()

            print("Fan PWM")

            print(self.fan_importance)

            print("=" * 70)

        return {

            "Motor": self.motor_importance,

            "Fan": self.fan_importance

        }


    # =====================================================
    # Plot Feature Importance
    # =====================================================

    def plot_feature_importance(

            self,

            output_dir="output"

    ):

        importance = self.feature_importance(

            show=False

        )

        os.makedirs(

            output_dir,

            exist_ok=True

        )

        # ==========================================
        # Motor
        # ==========================================

        plt.figure(

            figsize=(8,5)

        )

        plt.bar(

            importance["Motor"]["Feature"],

            importance["Motor"]["Importance"]

        )

        plt.title(

            "Motor PWM Feature Importance"

        )

        plt.ylabel(

            "Importance"

        )

        plt.xticks(

            rotation=45

        )

        plt.tight_layout()

        plt.savefig(

            os.path.join(

                output_dir,

                "motor_feature_importance.png"

            ),

            dpi=300

        )

        plt.close()

        # ==========================================
        # Fan
        # ==========================================

        plt.figure(

            figsize=(8,5)

        )

        plt.bar(

            importance["Fan"]["Feature"],

            importance["Fan"]["Importance"]

        )

        plt.title(

            "Fan PWM Feature Importance"

        )

        plt.ylabel(

            "Importance"

        )

        plt.xticks(

            rotation=45

        )

        plt.tight_layout()

        plt.savefig(

            os.path.join(

                output_dir,

                "fan_feature_importance.png"

            ),

            dpi=300

        )

        plt.close()

        print()

        print("=" * 70)

        print("FEATURE IMPORTANCE BERHASIL DISIMPAN")

        print("=" * 70)

        print(

            os.path.join(

                output_dir,

                "motor_feature_importance.png"

            )

        )

        print(

            os.path.join(

                output_dir,

                "fan_feature_importance.png"

            )

        )

        print("=" * 70)


    # =====================================================
    # Save Model
    # =====================================================

    def save_model(

            self,

            output_dir="output/models"

    ):

        if self.is_trained is False:

            raise Exception(

                "Model belum dilatih."

            )

        os.makedirs(

            output_dir,

            exist_ok=True

        )

        motor_path = os.path.join(

            output_dir,

            "motor_model.pkl"

        )

        fan_path = os.path.join(

            output_dir,

            "fan_model.pkl"

        )

        joblib.dump(

            self.motor_model,

            motor_path

        )

        joblib.dump(

            self.fan_model,

            fan_path

        )

        print()

        print("=" * 70)

        print("MODEL BERHASIL DISIMPAN")

        print("=" * 70)

        print(motor_path)

        print(fan_path)

        print("=" * 70)

        return {

            "Motor": motor_path,

            "Fan": fan_path

        }


    # =====================================================
    # Load Model
    # =====================================================

    def load_model(

            self,

            output_dir="output/models"

    ):

        motor_path = os.path.join(

            output_dir,

            "motor_model.pkl"

        )

        fan_path = os.path.join(

            output_dir,

            "fan_model.pkl"

        )

        if not os.path.exists(motor_path) or not os.path.exists(fan_path):

            raise FileNotFoundError(

                f"Model tidak ditemukan di:\n{output_dir}"

            )

        self.motor_model = joblib.load(

            motor_path

        )

        self.fan_model = joblib.load(

            fan_path

        )

        self.is_trained = True

        print()

        print("=" * 70)

        print("MODEL BERHASIL DIMUAT")

        print("=" * 70)

        print(motor_path)

        print(fan_path)

        print("=" * 70)

        return {

            "Motor": self.motor_model,

            "Fan": self.fan_model

        }


    # =====================================================
    # Summary
    # =====================================================

    def summary(self):

        print()

        print("=" * 70)
        print("MACHINE LEARNING SUMMARY")
        print("=" * 70)

        if self.dataset is not None:
            print(f"Jumlah Dataset : {len(self.dataset)}")
        else:
            print("Jumlah Dataset : Belum dimuat")

        print()

        print(f"Model Trained : {self.is_trained}")

        print()

        if self.is_trained:

            print("Motor Model : Random Forest Regressor")
            print("Fan Model   : Random Forest Regressor")

        else:

            print("Motor Model : Belum dilatih")
            print("Fan Model   : Belum dilatih")

        print()

        if len(self.result) != 0:

            print("Evaluation")
            print("-" * 70)

            for key in self.result:

                print(
                    f"{key:10s}"
                    f" MAE={self.result[key]['MAE']:.4f}"
                    f" RMSE={self.result[key]['RMSE']:.4f}"
                    f" R2={self.result[key]['R2']:.4f}"
                )

        print("=" * 70)


    # =====================================================
    # String Representation
    # =====================================================

    def __str__(self):

        if self.is_trained:

            return (
                "MachineLearning("
                "MotorModel=RandomForest, "
                "FanModel=RandomForest)"
            )

        return "MachineLearning(Not Trained)"


    # =====================================================
    # Number of Samples
    # =====================================================

    def __len__(self):

        if self.dataset is None:

            return 0

        return len(self.dataset)
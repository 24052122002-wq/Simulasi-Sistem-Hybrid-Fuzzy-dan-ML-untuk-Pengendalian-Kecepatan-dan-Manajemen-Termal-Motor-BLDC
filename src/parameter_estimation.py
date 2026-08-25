import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.linear_model import LinearRegression
from sklearn.metrics import (
    r2_score,
    mean_squared_error,
    mean_absolute_error
)


class ParameterEstimation:

    def __init__(self):

        self.loss_model = None

        self.result = {}

    # =====================================================
    # Estimasi Power Loss dari RPM
    # =====================================================

    def estimate_power_loss(
            self,
            motor_df
    ):

        """
        Diasumsikan rugi-rugi sebanding
        dengan kenaikan temperatur.

        Loss ≈ RPM × ΔT
        """

        temp = motor_df["Temperatur"]

        rpm = motor_df["RPM"]

        ambient = temp.min()

        deltaT = temp - ambient

        pseudo_loss = rpm * deltaT

        X = rpm.values.reshape(-1,1)

        Y = pseudo_loss.values

        model = LinearRegression()

        model.fit(X,Y)

        pred = model.predict(X)

        self.loss_model = model

        self.result["Loss_Coefficient"] = model.coef_[0]

        self.result["Loss_Intercept"] = model.intercept_

        self.result["R2"] = r2_score(Y,pred)

        self.result["RMSE"] = np.sqrt(
            mean_squared_error(
                Y,
                pred
            )
        )

        self.result["MAE"] = mean_absolute_error(
            Y,
            pred
        )

        return pred

    # =====================================================
    # Prediksi Power Loss
    # =====================================================

    def predict_loss(
            self,
            rpm
    ):

        rpm=np.array(rpm).reshape(-1,1)

        return self.loss_model.predict(rpm)

    # =====================================================
    # Hitung Efisiensi
    # =====================================================

    def estimate_efficiency(
            self,
            rated_power=10000
    ):

        coef=self.result["Loss_Coefficient"]

        loss=coef*5000+self.result["Loss_Intercept"]

        eff=(rated_power-loss)/rated_power

        self.result["Estimated_Efficiency"]=eff

        return eff

    # =====================================================
    # Plot
    # =====================================================

    def plot(
            self,
            motor_df,
            pred,
            filename
    ):

        os.makedirs(
            os.path.dirname(filename),
            exist_ok=True
        )

        rpm=motor_df["RPM"]

        temp=motor_df["Temperatur"]

        ambient=temp.min()

        deltaT=temp-ambient

        pseudo=rpm*deltaT

        plt.figure(figsize=(8,5))

        plt.scatter(
            rpm,
            pseudo,
            label="Data"
        )

        plt.plot(
            rpm,
            pred,
            linewidth=2,
            label="Regression"
        )

        plt.xlabel("RPM")

        plt.ylabel("Estimated Power Loss")

        plt.grid(True)

        plt.legend()

        plt.tight_layout()

        plt.savefig(
            filename,
            dpi=300
        )

        plt.close()

    # =====================================================
    # Simpan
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
            [self.result]
        ).to_csv(
            filename,
            index=False
        )

    # =====================================================
    # Ringkasan
    # =====================================================

    def summary(self):

        print()

        print("========== PARAMETER ESTIMATION ==========")

        for k,v in self.result.items():

            print(f"{k:25s}: {v}")

        print("==========================================")
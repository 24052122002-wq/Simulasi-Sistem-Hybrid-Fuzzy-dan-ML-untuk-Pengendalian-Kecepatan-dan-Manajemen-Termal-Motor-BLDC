import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


class Statistics:

    def __init__(self):

        pass

    # ====================================

    def describe(self, df):

        numeric = df.select_dtypes(include=np.number)

        hasil = pd.DataFrame({

            "Mean": numeric.mean(),

            "Median": numeric.median(),

            "Std": numeric.std(),

            "Variance": numeric.var(),

            "Minimum": numeric.min(),

            "Maximum": numeric.max(),

            "Q1": numeric.quantile(0.25),

            "Q3": numeric.quantile(0.75),

            "Skewness": numeric.skew(),

            "Kurtosis": numeric.kurt()

        })

        return hasil

    # ====================================

    def correlation(self, df, save_path):

        numeric = df.select_dtypes(include=np.number)

        corr = numeric.corr(method="pearson")

        plt.figure(figsize=(8,6))

        plt.imshow(corr)

        plt.colorbar()

        plt.xticks(
            range(len(corr.columns)),
            corr.columns,
            rotation=90
        )

        plt.yticks(
            range(len(corr.columns)),
            corr.columns
        )

        plt.title("Correlation Matrix")

        plt.tight_layout()

        os.makedirs(
            os.path.dirname(save_path),
            exist_ok=True
        )

        plt.savefig(
            save_path,
            dpi=300
        )

        plt.close()

        return corr

    # ====================================

    def histogram(self, df, folder):

        os.makedirs(folder, exist_ok=True)

        numeric = df.select_dtypes(include=np.number)

        for col in numeric.columns:

            plt.figure(figsize=(6,4))

            plt.hist(
                numeric[col],
                bins=20
            )

            plt.title(col)

            plt.xlabel(col)

            plt.ylabel("Frequency")

            plt.tight_layout()

            plt.savefig(

                os.path.join(
                    folder,
                    col + ".png"
                ),

                dpi=300

            )

            plt.close()

    # ====================================

    def save_excel(

            self,

            motor,

            cooling,

            filename

    ):

        os.makedirs(
            os.path.dirname(filename),
            exist_ok=True
        )

        with pd.ExcelWriter(filename) as writer:

            motor.to_excel(

                writer,

                sheet_name="Motor"

            )

            cooling.to_excel(

                writer,

                sheet_name="Cooling"

            )
import os
import shutil
import pandas as pd


class ReportGenerator:

    """
    ==========================================================
    FINAL REPORT GENERATOR
    ==========================================================

    Menggabungkan seluruh hasil penelitian menjadi
    satu laporan otomatis.

    Hasil yang digabung:

    - Parameter Optimization
    - Thermal Model
    - Validation
    - Sensitivity Analysis

    ==========================================================
    """

    def __init__(self):

        self.parameter = None

        self.thermal = None

        self.validation = None

        self.sensitivity = None

        self.summary_text = ""

    # ==========================================================
    # Load Parameter Optimization
    # ==========================================================

    def load_parameter(

            self,

            filename

    ):

        self.parameter = pd.read_csv(

            filename

        )

    # ==========================================================
    # Load Thermal Metric
    # ==========================================================

    def load_thermal(

            self,

            filename

    ):

        self.thermal = pd.read_csv(

            filename

        )

    # ==========================================================
    # Load Validation Metric
    # ==========================================================

    def load_validation(

            self,

            filename

    ):

        self.validation = pd.read_csv(

            filename

        )

    # ==========================================================
    # Load Sensitivity Result
    # ==========================================================

    def load_sensitivity(

            self,

            filename

    ):

        self.sensitivity = pd.read_csv(

            filename

        )

    # ==========================================================
    # Create Summary
    # ==========================================================

    def create_summary(self):

        text = []

        text.append("=" * 60)
        text.append("THERMAL MODEL IDENTIFICATION REPORT")
        text.append("=" * 60)
        text.append("")

        # ------------------------------------------------------
        # Parameter Optimum
        # ------------------------------------------------------

        if self.parameter is not None:

            text.append("PARAMETER OPTIMUM")
            text.append("-" * 60)

            for col in self.parameter.columns:

                value = self.parameter.iloc[0][col]

                text.append(f"{col:20s} : {value}")

            text.append("")

        # ------------------------------------------------------
        # Thermal Model
        # ------------------------------------------------------

        if self.thermal is not None:

            text.append("THERMAL MODEL")
            text.append("-" * 60)

            for col in self.thermal.columns:

                value = self.thermal.iloc[0][col]

                text.append(f"{col:20s} : {value}")

            text.append("")

        # ------------------------------------------------------
        # Validation
        # ------------------------------------------------------

        if self.validation is not None:

            text.append("MODEL VALIDATION")
            text.append("-" * 60)

            if "Metric" in self.validation.columns:

                for _, row in self.validation.iterrows():

                    text.append(

                        f"{row['Metric']:20s} : {row['Value']}"

                    )

            else:

                for col in self.validation.columns:

                    value = self.validation.iloc[0][col]

                    text.append(

                        f"{col:20s} : {value}"

                    )

            text.append("")

        # ------------------------------------------------------
        # Sensitivity
        # ------------------------------------------------------

        if self.sensitivity is not None:

            text.append("SENSITIVITY ANALYSIS")
            text.append("-" * 60)

            rmse = self.sensitivity.groupby(

                "Parameter"

            )["RMSE"].mean()

            most = rmse.idxmax()

            least = rmse.idxmin()

            text.append(

                f"Most Sensitive Parameter  : {most}"

            )

            text.append(

                f"Least Sensitive Parameter : {least}"

            )

            text.append("")

        self.summary_text = "\n".join(text)

    # ==========================================================
    # Export Excel
    # ==========================================================

    def export_excel(

            self,

            filename

    ):

        os.makedirs(

            os.path.dirname(filename),

            exist_ok=True

        )

        with pd.ExcelWriter(filename) as writer:

            if self.parameter is not None:

                self.parameter.to_excel(

                    writer,

                    sheet_name="Parameter",

                    index=False

                )

            if self.thermal is not None:

                self.thermal.to_excel(

                    writer,

                    sheet_name="Thermal",

                    index=False

                )

            if self.validation is not None:

                self.validation.to_excel(

                    writer,

                    sheet_name="Validation",

                    index=False

                )

            if self.sensitivity is not None:

                self.sensitivity.to_excel(

                    writer,

                    sheet_name="Sensitivity",

                    index=False

                )

    # ==========================================================
    # Save Summary
    # ==========================================================

    def save_summary(

            self,

            filename

    ):

        os.makedirs(

            os.path.dirname(filename),

            exist_ok=True

        )

        with open(

            filename,

            "w",

            encoding="utf-8"

        ) as f:

            f.write(

                self.summary_text

            )

    # ==========================================================
    # Copy Figures
    # ==========================================================

    def copy_figures(

            self,

            destination

    ):

        os.makedirs(

            destination,

            exist_ok=True

        )

        source_folders = [

            "output/regression",

            "output/cooling",

            "output/optimization",

            "output/thermal",

            "output/validation",

            "output/sensitivity"

        ]

        for folder in source_folders:

            if not os.path.exists(folder):

                continue

            for file in os.listdir(folder):

                if file.lower().endswith(

                    (

                        ".png",

                        ".jpg",

                        ".jpeg"

                    )

                ):

                    src = os.path.join(

                        folder,

                        file

                    )

                    dst = os.path.join(

                        destination,

                        file

                    )

                    shutil.copy2(

                        src,

                        dst

                    )

    # ==========================================================
    # Generate Report
    # ==========================================================

    def generate(

            self,

            report_folder="output/report"

    ):

        os.makedirs(

            report_folder,

            exist_ok=True

        )

        print()

        print("="*60)

        print("GENERATING FINAL REPORT")

        print("="*60)

        # ---------------------------------------

        self.create_summary()

        # ---------------------------------------

        self.save_summary(

            os.path.join(

                report_folder,

                "summary.txt"

            )

        )

        # ---------------------------------------

        self.export_excel(

            os.path.join(

                report_folder,

                "final_report.xlsx"

            )

        )

        # ---------------------------------------

        self.copy_figures(

            os.path.join(

                report_folder,

                "figures"

            )

        )

        print()

        print("Final report berhasil dibuat.")

        print()

        print("Folder :")

        print(report_folder)

    # ==========================================================
    # Summary
    # ==========================================================

    def summary(self):

        print()

        print("="*60)

        print("FINAL REPORT")

        print("="*60)

        print(self.summary_text)

        print("="*60)
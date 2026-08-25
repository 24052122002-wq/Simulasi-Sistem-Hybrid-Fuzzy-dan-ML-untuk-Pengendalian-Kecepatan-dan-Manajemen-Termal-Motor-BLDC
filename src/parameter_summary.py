import os
import pandas as pd


class ParameterSummary:

    """
    ==========================================================
    FINAL PARAMETER IDENTIFICATION SUMMARY
    ==========================================================
    """

    def __init__(self):

        self.parameter = None
        self.cooling = None
        self.validation = None
        self.thermal = None
        self.summary = None

    # =======================================================
    # Load Best Parameter
    # =======================================================

    def load_parameter(self, filename):

        self.parameter = pd.read_csv(filename)

    # =======================================================
    # Load Cooling Identification
    # =======================================================

    def load_cooling(self, filename):

        self.cooling = pd.read_csv(filename)

    # =======================================================
    # Load Validation
    # =======================================================

    def load_validation(self, filename):

        self.validation = pd.read_csv(filename)

    # =======================================================
    # Load Thermal Metric
    # =======================================================

    def load_thermal(self, filename):

        self.thermal = pd.read_csv(filename)

    # =======================================================
    # Create Summary Table
    # =======================================================

    def create(self):

        data = []

        # ---------------------------------------------------
        # Parameter hasil optimasi
        # ---------------------------------------------------

        if self.parameter is not None:

            row = self.parameter.iloc[0]

            data.extend([

                {
                    "Parameter": "Mass",
                    "Value": row["mass"],
                    "Unit": "kg",
                    "Description": "Motor Mass"
                },

                {
                    "Parameter": "Specific Heat",
                    "Value": row["cp"],
                    "Unit": "J/kg.K",
                    "Description": "Specific Heat Capacity"
                },

                {
                    "Parameter": "Surface Area",
                    "Value": row["area"],
                    "Unit": "m²",
                    "Description": "Heat Transfer Area"
                },

                {
                    "Parameter": "Natural Convection (h0)",
                    "Value": row["h0"],
                    "Unit": "W/m².K",
                    "Description": "Natural Convection Coefficient"
                },

                {
                    "Parameter": "Forced Convection (kh)",
                    "Value": row["kh"],
                    "Unit": "W/m².K",
                    "Description": "Fan Cooling Coefficient"
                },

                {
                    "Parameter": "Torque Coefficient",
                    "Value": row["k_torque"],
                    "Unit": "-",
                    "Description": "Torque Model Constant"
                }

            ])

        # ---------------------------------------------------
        # Cooling Identification
        # ---------------------------------------------------

        if self.cooling is not None:

            row = self.cooling.iloc[0]

            for col in self.cooling.columns:

                unit = "-"

                if "TimeConstant" in col:

                    unit = "s"

                elif "CoolingCoefficient" in col:

                    unit = "1/s"

                elif "Ambient" in col or "Initial" in col:

                    unit = "°C"

                data.append({

                    "Parameter": col,

                    "Value": row[col],

                    "Unit": unit,

                    "Description": "Cooling Identification"

                })

        # ---------------------------------------------------
        # Thermal Model
        # ---------------------------------------------------

        if self.thermal is not None:

            row = self.thermal.iloc[0]

            for col in self.thermal.columns:

                unit = "-"

                if col in ["RMSE", "MAE"]:

                    unit = "°C"

                elif col == "R2":

                    unit = "-"

                data.append({

                    "Parameter": col,

                    "Value": row[col],

                    "Unit": unit,

                    "Description": "Thermal Model"

                })

        # ---------------------------------------------------
        # Validation
        # ---------------------------------------------------

        if self.validation is not None:

            if "Metric" in self.validation.columns:

                for _, row in self.validation.iterrows():

                    unit = "-"

                    if row["Metric"] in ["RMSE", "MAE"]:

                        unit = "°C"

                    elif row["Metric"] == "MAPE":

                        unit = "%"

                    elif row["Metric"] == "R2":

                        unit = "-"

                    data.append({

                        "Parameter": row["Metric"],

                        "Value": row["Value"],

                        "Unit": unit,

                        "Description": "Validation"

                    })

            else:

                row = self.validation.iloc[0]

                for col in self.validation.columns:

                    unit = "-"

                    if col in ["RMSE", "MAE"]:

                        unit = "°C"

                    elif col == "MAPE":

                        unit = "%"

                    data.append({

                        "Parameter": col,

                        "Value": row[col],

                        "Unit": unit,

                        "Description": "Validation"

                    })

        self.summary = pd.DataFrame(data)

        return self.summary

    # =======================================================
    # Save CSV
    # =======================================================

    def save_csv(

            self,

            filename

    ):

        if self.summary is None:

            raise Exception(

                "Summary belum dibuat."

            )

        os.makedirs(

            os.path.dirname(filename),

            exist_ok=True

        )

        self.summary.to_csv(

            filename,

            index=False

        )

    # =======================================================
    # Save Excel
    # =======================================================

    def save_excel(

            self,

            filename

    ):

        if self.summary is None:

            raise Exception(

                "Summary belum dibuat."

            )

        os.makedirs(

            os.path.dirname(filename),

            exist_ok=True

        )

        self.summary.to_excel(

            filename,

            index=False

        )

    # =======================================================
    # Save TXT
    # =======================================================

    def save_txt(

            self,

            filename

    ):

        if self.summary is None:

            raise Exception(

                "Summary belum dibuat."

            )

        os.makedirs(

            os.path.dirname(filename),

            exist_ok=True

        )

        with open(

            filename,

            "w",

            encoding="utf-8"

        ) as f:

            f.write("=" * 70 + "\n")

            f.write("FINAL PARAMETER IDENTIFICATION\n")

            f.write("=" * 70 + "\n\n")

            for _, row in self.summary.iterrows():

                f.write(

                    f"{row['Parameter']:30s}"

                    f"{str(row['Value']):15s}"

                    f"{row['Unit']:10s}"

                    f"{row['Description']}\n"

                )

    # =======================================================
    # Summary
    # =======================================================

    def summary_report(self):

        if self.summary is None:

            raise Exception(

                "Summary belum dibuat."

            )

        print()

        print("=" * 70)

        print("FINAL PARAMETER IDENTIFICATION")

        print("=" * 70)

        print(self.summary)

        print("=" * 70)
        
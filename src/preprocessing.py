import pandas as pd
import numpy as np


class Preprocessor:

    def __init__(self):
        pass

    # =====================================================
    # Membersihkan nama kolom
    # =====================================================
    def clean_columns(self, df):

        df = df.copy()

        df.columns = (
            df.columns
            .str.strip()
            .str.replace(" ", "_", regex=False)
            .str.replace("(", "", regex=False)
            .str.replace(")", "", regex=False)
            .str.replace("%", "_Persen", regex=False)
            .str.replace("/", "_", regex=False)
        )

        return df

    # =====================================================
    # Mengubah seluruh kolom numerik
    # =====================================================
    def convert_numeric(self, df):

        df = df.copy()

        for col in df.columns:

            if col != "Waktu":

                df[col] = pd.to_numeric(
                    df[col],
                    errors="coerce"
                )

        return df

    # =====================================================
    # Menghapus data duplikat
    # =====================================================
    def remove_duplicate(self, df):

        return df.drop_duplicates().reset_index(drop=True)

    # =====================================================
    # Mengisi missing value
    # =====================================================
    def fill_missing(self, df):

        df = df.copy()

        numeric_cols = df.select_dtypes(include=np.number).columns

        df[numeric_cols] = (
            df[numeric_cols]
            .interpolate(
                method="linear",
                limit_direction="both"
            )
        )

        return df

    # =====================================================
    # Membuat kolom waktu dalam detik
    # =====================================================
    def create_time_seconds(self, df):

        df = df.copy()

        if "Waktu" not in df.columns:

            df["Time_s"] = np.arange(len(df))

            return df

        waktu = df["Waktu"]

        # ---------------------------------------------
        # Jika numerik
        # ---------------------------------------------

        if pd.api.types.is_numeric_dtype(waktu):

            df["Time_s"] = waktu - waktu.iloc[0]

            return df

        # ---------------------------------------------
        # Format HH:MM:SS
        # ---------------------------------------------

        try:

            td = pd.to_timedelta(waktu)

            df["Time_s"] = (
                td - td.iloc[0]
            ).dt.total_seconds()

            return df

        except Exception:

            pass

        # ---------------------------------------------
        # Format datetime
        # ---------------------------------------------

        try:

            dt = pd.to_datetime(
                waktu,
                errors="coerce"
            )

            if dt.notna().sum() > 0:

                df["Time_s"] = (
                    dt - dt.iloc[0]
                ).dt.total_seconds()

                return df

        except Exception:

            pass

        # ---------------------------------------------
        # Fallback
        # ---------------------------------------------

        df["Time_s"] = np.arange(len(df))

        return df

    # =====================================================
    # Menghapus Outlier
    # =====================================================
    def remove_outlier(self, df, columns):

        data = df.copy()

        for col in columns:

            if col not in data.columns:
                continue

            q1 = data[col].quantile(0.25)

            q3 = data[col].quantile(0.75)

            iqr = q3 - q1

            lower = q1 - 1.5 * iqr

            upper = q3 + 1.5 * iqr

            data = data[
                (data[col] >= lower)
                &
                (data[col] <= upper)
            ]

        return data.reset_index(drop=True)

    # =====================================================
    # Normalisasi Min-Max
    # =====================================================
    def normalize(self, df, columns):

        data = df.copy()

        for col in columns:

            if col not in data.columns:
                continue

            minimum = data[col].min()

            maksimum = data[col].max()

            if maksimum == minimum:
                continue

            data[col] = (
                data[col] - minimum
            ) / (maksimum - minimum)

        return data

    # =====================================================
    # Ringkasan Dataset
    # =====================================================
    def summary(self, df):

        print("\n==========================================")

        print("Jumlah Data :", len(df))

        print("\nNama Kolom")

        print(df.columns.tolist())

        print("\nTipe Data")

        print(df.dtypes)

        print("\nMissing Value")

        print(df.isnull().sum())

        print("\n5 Data Pertama")

        print(df.head())

        print("==========================================")

    # =====================================================
    # Pipeline Preprocessing
    # =====================================================
    def preprocess(
        self,
        df,
        remove_outlier=False,
        outlier_columns=None,
        normalize=False,
        normalize_columns=None
    ):

        df = self.clean_columns(df)

        df = self.convert_numeric(df)

        df = self.remove_duplicate(df)

        df = self.fill_missing(df)

        df = self.create_time_seconds(df)

        if remove_outlier:

            if outlier_columns is not None:

                df = self.remove_outlier(
                    df,
                    outlier_columns
                )

        if normalize:

            if normalize_columns is not None:

                df = self.normalize(
                    df,
                    normalize_columns
                )

        return df
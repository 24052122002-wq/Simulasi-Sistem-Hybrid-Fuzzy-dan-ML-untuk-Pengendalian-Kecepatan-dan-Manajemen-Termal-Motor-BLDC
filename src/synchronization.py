import pandas as pd


class Synchronizer:

    """
    Sinkronisasi data motor dan pendinginan
    berdasarkan kolom Time_s.

    Output:
        motor_sync
        cooling_sync
    """

    def __init__(self):
        pass

    def synchronize(
            self,
            motor_df,
            cooling_df
    ):

        motor = motor_df.copy()

        cooling = cooling_df.copy()

        # ======================================================
        # Urutkan waktu
        # ======================================================

        motor = motor.sort_values(
            "Time_s"
        ).reset_index(drop=True)

        cooling = cooling.sort_values(
            "Time_s"
        ).reset_index(drop=True)

        # ======================================================
        # Samakan jumlah data
        # ======================================================

        n = min(
            len(motor),
            len(cooling)
        )

        motor = motor.iloc[:n].copy()

        cooling = cooling.iloc[:n].copy()

        # ======================================================
        # Reset index
        # ======================================================

        motor.reset_index(
            drop=True,
            inplace=True
        )

        cooling.reset_index(
            drop=True,
            inplace=True
        )

        return motor, cooling
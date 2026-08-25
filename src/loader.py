import pandas as pd

class DataLoader:

    def __init__(self,
                 motor_path,
                 cooling_path):

        self.motor_path=motor_path

        self.cooling_path=cooling_path

    def load_motor(self):

        return pd.read_excel(self.motor_path)

    def load_cooling(self):

        return pd.read_excel(self.cooling_path)
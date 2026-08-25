import pandas as pd

from sklearn.model_selection import train_test_split


class DataSplit:

    """
    =====================================
    Training Testing Split
    =====================================
    """

    def __init__(self):

        self.motor_train = None
        self.motor_test = None

        self.cool_train = None
        self.cool_test = None

    def split(

            self,

            motor,

            cooling,

            test_size=0.30,

            random_state=42

    ):

        n = min(

            len(motor),

            len(cooling)

        )

        motor = motor.iloc[:n].reset_index(drop=True)

        cooling = cooling.iloc[:n].reset_index(drop=True)

        index = range(n)

        train_index, test_index = train_test_split(

            index,

            test_size=test_size,

            shuffle=False

        )

        self.motor_train = motor.iloc[train_index]

        self.motor_test = motor.iloc[test_index]

        self.cool_train = cooling.iloc[train_index]

        self.cool_test = cooling.iloc[test_index]

        return (

            self.motor_train,

            self.motor_test,

            self.cool_train,

            self.cool_test

        )
    def summary(self):
    
        print()

        print("="*60)

        print("TRAIN TEST SPLIT")

        print("="*60)

        print("Motor Train :",len(self.motor_train))

        print("Motor Test  :",len(self.motor_test))

        print("Cooling Train :",len(self.cool_train))

        print("Cooling Test  :",len(self.cool_test))

    def save(

            self,

            folder="output/train_test"

    ):

        import os

        os.makedirs(

            folder,

            exist_ok=True

        )

        self.motor_train.to_csv(

            folder+"/motor_train.csv",

            index=False

        )

        self.motor_test.to_csv(

            folder+"/motor_test.csv",

            index=False

        )

        self.cool_train.to_csv(

            folder+"/cool_train.csv",

            index=False

        )

        self.cool_test.to_csv(

            folder+"/cool_test.csv",

            index=False

        )


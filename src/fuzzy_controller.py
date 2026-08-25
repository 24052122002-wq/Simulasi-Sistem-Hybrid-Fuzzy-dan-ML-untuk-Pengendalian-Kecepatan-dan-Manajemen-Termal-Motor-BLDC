import os
import json
import numpy as np
import pandas as pd


class FuzzyController:

    """
    =====================================================

    Hybrid Fuzzy Controller
    Motor BLDC Thermal Management

    INPUT

        1. RPM Error

        2. Delta RPM Error

        3. Temperature Error

        4. Delta Temperature Error

    OUTPUT

        1. Motor PWM

        2. Fan PWM

    =====================================================
    """

    def __init__(self):

        # ==============================================
        # Input Range
        # ==============================================

        self.rpm_error_range = (-5000.0, 5000.0)

        self.delta_rpm_range = (-1000.0, 1000.0)

        self.temp_error_range = (-40.0, 40.0)

        self.delta_temp_range = (-10.0, 10.0)

        # ==============================================
        # Output Range
        # ==============================================

        self.motor_pwm_range = (0.0, 255.0)

        self.fan_pwm_range = (0.0, 255.0)

        # ==============================================
        # Membership Label
        # ==============================================

        self.labels = [

            "Negative",

            "Zero",

            "Positive"

        ]

        # Rule Base

        self.rule_base = []

        # Last Result

        self.last_result = {}

        self.create_membership()

        self.generate_rule_base()
    # =====================================================
    # Triangular Membership Function
    # =====================================================

    @staticmethod
    def triangular(

            x,

            a,

            b,

            c

    ):

        if x <= a:

            return 0.0

        if x >= c:

            return 0.0

        if x == b:

            return 1.0

        if x < b:

            return (x - a) / (b - a)

        return (c - x) / (c - b)
    # =====================================================
    # Trapezoidal Membership Function
    # =====================================================

    @staticmethod
    def trapezoid(

            x,

            a,

            b,

            c,

            d

    ):

        if x <= a:

            return 0.0

        if x >= d:

            return 0.0

        if b <= x <= c:

            return 1.0

        if x < b:

            return (x - a) / (b - a)

        return (d - x) / (d - c)
    # =====================================================
    # Create Membership Function
    # =====================================================

    def create_membership(self):

        self.membership = {

            "RPMError":{

                "Negative":(-5000,-2500,0),

                "Zero":(-1000,0,1000),

                "Positive":(0,2500,5000)

            },

            "DeltaRPM":{

                "Negative":(-1000,-500,0),

                "Zero":(-250,0,250),

                "Positive":(0,500,1000)

            },

            "TemperatureError":{

                "Negative":(-40,-20,0),

                "Zero":(-5,0,5),

                "Positive":(0,20,40)

            },

            "DeltaTemperature":{

                "Negative":(-10,-5,0),

                "Zero":(-2,0,2),

                "Positive":(0,5,10)

            },

            "MotorPWM":{

                "Low":(0,0,127),

                "Medium":(64,127,190),

                "High":(127,255,255)

            },

            "FanPWM":{

                "Low":(0,0,127),

                "Medium":(64,127,190),

                "High":(127,255,255)

            }

        }
    # =====================================================
    # Membership Degree
    # =====================================================

    def membership_degree(

            self,

            value,

            parameter

    ):

        a, b, c = parameter

        return self.triangular(

            value,

            a,

            b,

            c

        )
    # =====================================================
    # Fuzzify One Variable
    # =====================================================

    def fuzzify_variable(

            self,

            variable,

            value

    ):

        result = {}

        for label, parameter in self.membership[variable].items():

            result[label] = self.membership_degree(

                value,

                parameter

            )

        return result
    # =====================================================
    # Fuzzification
    # =====================================================

    def fuzzify(

            self,

            rpm_error,

            delta_rpm,

            temperature_error,

            delta_temperature

    ):

        fuzzy = {

            "RPMError": self.fuzzify_variable(

                "RPMError",

                rpm_error

            ),

            "DeltaRPM": self.fuzzify_variable(

                "DeltaRPM",

                delta_rpm

            ),

            "TemperatureError": self.fuzzify_variable(

                "TemperatureError",

                temperature_error

            ),

            "DeltaTemperature": self.fuzzify_variable(

                "DeltaTemperature",

                delta_temperature

            )

        }

        self.last_result["FuzzyInput"] = fuzzy

        return fuzzy
    # =====================================================
    # Show Fuzzy Input
    # =====================================================

    def show_fuzzy(

            self,

            fuzzy

    ):

        print()

        print("="*60)

        print("FUZZIFICATION")

        print("="*60)

        for variable, membership in fuzzy.items():

            print()

            print(variable)

            for label, value in membership.items():

                print(

                    f"   {label:10s}: {value:.4f}"

                )

        print("="*60)
    # =====================================================
    # Generate Rule Base
    # =====================================================

    def generate_rule_base(self):

        self.rule_base = []

        rpm_labels = [

            "Negative",

            "Zero",

            "Positive"

        ]

        delta_labels = rpm_labels

        temp_labels = rpm_labels

        dtemp_labels = rpm_labels

        for rpm in rpm_labels:

            for drpm in delta_labels:

                for temp in temp_labels:

                    for dtemp in dtemp_labels:

                        motor = self.motor_output_rule(

                            rpm,

                            drpm,

                            temp,

                            dtemp

                        )

                        fan = self.fan_output_rule(

                            rpm,

                            drpm,

                            temp,

                            dtemp

                        )

                        self.rule_base.append(

                            {

                                "RPMError":rpm,

                                "DeltaRPM":drpm,

                                "TemperatureError":temp,

                                "DeltaTemperature":dtemp,

                                "MotorPWM":motor,

                                "FanPWM":fan

                            }

                        )

        return self.rule_base
    
    def motor_output_rule(

            self,

            rpm,

            drpm,

            temp,

            dtemp

    ):

        # RPM terlalu tinggi
        if rpm == "Negative":

            if drpm == "Negative":

                return "VeryLow"

            return "Low"

        # RPM mendekati target
        elif rpm == "Zero":

            if temp == "Positive":

                return "Low"

            elif temp == "Zero":

                return "Medium"

            return "High"

        # RPM masih jauh dari target
        elif rpm == "Positive":

            if temp == "Positive":

                if dtemp == "Positive":

                    return "High"

                return "VeryHigh"

            elif temp == "Zero":

                return "VeryHigh"

            else:

                return "VeryHigh"

        return "Medium"
    def fan_output_rule(

            self,

            rpm,

            drpm,

            temp,

            dtemp

    ):

        if temp == "Negative":

            return "VeryLow"

        elif temp == "Zero":

            if dtemp == "Negative":

                return "Low"

            elif dtemp == "Zero":

                return "Medium"

            return "High"

        elif temp == "Positive":

            if dtemp == "Negative":

                return "High"

            return "VeryHigh"

        return "Medium"
    # =====================================================
    # Rule Summary
    # =====================================================

    def summary_rule(self):

        print()

        print("="*70)

        print("RULE BASE")

        print("="*70)

        print(

            f"Jumlah Rule : {len(self.rule_base)}"

        )

        print()

        for i, rule in enumerate(

            self.rule_base[:10]

        ):

            print(

                f"Rule {i+1}"

            )

            print(rule)

            print()

        print("...")

        print("="*70)

    # =====================================================
    # Save Rule
    # =====================================================

    def save_rule(

            self,

            filename

    ):

        os.makedirs(

            os.path.dirname(filename),

            exist_ok=True

        )

        with open(

                filename,

                "w"

        ) as f:

            json.dump(

                self.rule_base,

                f,

                indent=4

            )
    # =====================================================
    # Fire Strength
    # =====================================================

    def fire_strength(

            self,

            rule,

            fuzzy_input

    ):

        degree = [

            fuzzy_input["RPMError"][

                rule["RPMError"]

            ],

            fuzzy_input["DeltaRPM"][

                rule["DeltaRPM"]

            ],

            fuzzy_input["TemperatureError"][

                rule["TemperatureError"]

            ],

            fuzzy_input["DeltaTemperature"][

                rule["DeltaTemperature"]

            ]

        ]

        return min(degree)
    # =====================================================
    # Mamdani Inference
    # =====================================================

    def inference(

            self,

            fuzzy_input

    ):

        output = []

        for rule in self.rule_base:

            alpha = self.fire_strength(

                rule,

                fuzzy_input

            )

            output.append(

                {

                    "Alpha":alpha,

                    "MotorPWM":rule["MotorPWM"],

                    "FanPWM":rule["FanPWM"]

                }

            )

        self.last_result["Inference"] = output

        return output
    # =====================================================
    # Active Rule
    # =====================================================

    def active_rule(

            self,

            inference,

            threshold=0.01

    ):

        active = []

        for rule in inference:

            if rule["Alpha"] >= threshold:

                active.append(rule)

        return active
    # =====================================================
    # Summary Inference
    # =====================================================

    def summary_inference(

            self,

            inference

    ):

        active = self.active_rule(

            inference

        )

        print()

        print("="*70)

        print("MAMDANI INFERENCE")

        print("="*70)

        print(

            f"Total Rule : {len(inference)}"

        )

        print(

            f"Active Rule : {len(active)}"

        )

        print()

        for i, rule in enumerate(

            active[:15]

        ):

            print(

                f"Rule {i+1}"

            )

            print(

                f"Alpha = {rule['Alpha']:.4f}"

            )

            print(

                f"Motor PWM = {rule['MotorPWM']}"

            )

            print(

                f"Fan PWM = {rule['FanPWM']}"

            )

            print()

        print("="*70)
    # =====================================================
    # Output Membership Function
    # =====================================================

    def output_membership(

            self,

            x,

            label

    ):

        if label == "VeryLow":

            return self.triangular(

                x,

                0,

                0,

                64

            )

        elif label == "Low":

            return self.triangular(

                x,

                0,

                64,

                128

            )

        elif label == "Medium":

            return self.triangular(

                x,

                64,

                128,

                192

            )

        elif label == "High":

            return self.triangular(

                x,

                128,

                192,

                255

            )

        elif label == "VeryHigh":

            return self.triangular(

                x,

                192,

                255,

                255

            )

        return 0
    # =====================================================
    # Mamdani Centroid
    # =====================================================

    def defuzzification(

            self,

            inference,

            resolution=256

    ):

        pwm = np.linspace(

            0,

            255,

            resolution

        )

        motor_mu = np.zeros(

            resolution

        )

        fan_mu = np.zeros(

            resolution

        )

        # ---------------------------------------------
        # Aggregation
        # ---------------------------------------------

        for rule in inference:

            alpha = rule["Alpha"]

            for i, x in enumerate(pwm):

                motor_mu[i] = max(

                    motor_mu[i],

                    min(

                        alpha,

                        self.output_membership(

                            x,

                            rule["MotorPWM"]

                        )

                    )

                )

                fan_mu[i] = max(

                    fan_mu[i],

                    min(

                        alpha,

                        self.output_membership(

                            x,

                            rule["FanPWM"]

                        )

                    )

                )

        # ---------------------------------------------
        # Centroid
        # ---------------------------------------------

        if np.sum(

                motor_mu

        ) == 0:

            motor_pwm = 0

        else:

            motor_pwm = (

                np.sum(

                    pwm * motor_mu

                )

                /

                np.sum(

                    motor_mu

                )

            )

        if np.sum(

                fan_mu

        ) == 0:

            fan_pwm = 0

        else:

            fan_pwm = (

                np.sum(

                    pwm * fan_mu

                )

                /

                np.sum(

                    fan_mu

                )

            )

        result = {

            "MotorPWM":motor_pwm,

            "FanPWM":fan_pwm

        }

        self.last_result["Output"] = result

        return result
    # =====================================================
    # Output Summary
    # =====================================================

    def summary_output(

            self,

            output

    ):

        print()

        print("="*60)

        print("FUZZY OUTPUT")

        print("="*60)

        print(

            f"Motor PWM : {output['MotorPWM']:.2f}"

        )

        print(

            f"Fan PWM   : {output['FanPWM']:.2f}"

        )

        print("="*60)
    # =====================================================
    # Complete Controller
    # =====================================================

    def control(

            self,

            rpm_error,

            delta_rpm,

            temperature_error,

            delta_temperature

    ):

        fuzzy = self.fuzzify(

            rpm_error,

            delta_rpm,

            temperature_error,

            delta_temperature

        )

        inference = self.inference(

            fuzzy

        )

        output = self.defuzzification(

            inference

        )

        return output
    # =====================================================
    # Load Rule Base
    # =====================================================

    def load_rule(

            self,

            filename

    ):

        with open(

                filename,

                "r"

        ) as f:

            self.rule_base = json.load(f)

        return self.rule_base
    # =====================================================
    # Reset Controller
    # =====================================================

    def reset(self):

        self.last_result = {}
    # =====================================================
    # Summary
    # =====================================================

    def summary(self):

        print()

        print("="*65)

        print("FUZZY CONTROLLER")

        print("="*65)

        print(

            f"Membership Variable : {len(self.membership)}"

        )

        print(

            f"Rule Base           : {len(self.rule_base)}"

        )

        print()

        if len(self.last_result):

            print("Last Output")

            print(

                self.last_result

            )

        else:

            print(

                "Belum ada proses kontrol."

            )

        print("="*65)
    # =====================================================
    # String Representation
    # =====================================================

    def __str__(self):

        return (

            f"FuzzyController("

            f"Rule={len(self.rule_base)})"

        )
    # =====================================================
    # Number of Rules
    # =====================================================

    def __len__(self):

        return len(

            self.rule_base

        )
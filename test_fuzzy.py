from src.fuzzy_controller import FuzzyController


def main():

    print()

    print("="*70)

    print("TEST FUZZY CONTROLLER")

    print("="*70)

    controller = FuzzyController()

    # ===============================================
    # Generate Rule
    # ===============================================

    controller.generate_rule_base()

    controller.summary_rule()

    # ===============================================
    # Input
    # ===============================================

    rpm_error = 1200

    delta_rpm = -150

    temperature_error = 8

    delta_temperature = 1.5

    print()

    print("="*70)

    print("INPUT")

    print("="*70)

    print(f"RPM Error          : {rpm_error}")

    print(f"Delta RPM          : {delta_rpm}")

    print(f"Temperature Error  : {temperature_error}")

    print(f"Delta Temperature  : {delta_temperature}")

    # ===============================================
    # Fuzzification
    # ===============================================

    fuzzy = controller.fuzzify(

        rpm_error,

        delta_rpm,

        temperature_error,

        delta_temperature

    )

    controller.show_fuzzy(

        fuzzy

    )

    # ===============================================
    # Inference
    # ===============================================

    inference = controller.inference(

        fuzzy

    )

    controller.summary_inference(

        inference

    )

    # ===============================================
    # Defuzzification
    # ===============================================

    output = controller.defuzzification(

        inference

    )

    controller.summary_output(

        output

    )

    print()

    print("="*70)

    print("TEST SELESAI")

    print("="*70)


if __name__ == "__main__":

    main()
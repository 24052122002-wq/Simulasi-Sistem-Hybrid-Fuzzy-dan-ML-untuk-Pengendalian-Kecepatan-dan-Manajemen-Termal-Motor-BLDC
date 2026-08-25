from dataclasses import dataclass

@dataclass
class MotorConfig:

    # Golden Motor

    POWER=10000

    VOLTAGE=48

    EFFICIENCY=0.91

    MASS=17

    CP=650

    AREA=0.177

    AMBIENT=24

    MAX_RPM=4090


@dataclass
class FanConfig:

    MAX_RPM=4500

    DIAMETER=0.12

    PWM_MIN=45

    PWM_MAX=100


@dataclass
class Enclosure:

    LENGTH=0.35

    WIDTH=0.30

    HEIGHT=0.30
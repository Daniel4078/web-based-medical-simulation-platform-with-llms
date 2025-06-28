from pulse.engine.PulseEngine import PulseEngine
from pulse.cdm.engine import SEDataRequest, SEDataRequestManager
from pulse.cdm.patient import eSex, SEPatient, SEPatientConfiguration
from pulse.cdm.io.patient import serialize_patient_from_file
from pulse.cdm.scalars import ElectricPotentialUnit, FrequencyUnit, LengthUnit, MassUnit, MassPerVolumeUnit, \
                              PressureUnit, TemperatureUnit, TimeUnit, VolumeUnit, VolumePerTimeUnit
from pulse.cdm.patient_actions import SEAirwayObstruction

# Create our PatientConfiguration object
pc = SEPatientConfiguration()
# By default, pulse will look for data files in the working directory of your program "./"
# You can change that in your patient configuration
pc.set_data_root_dir("./")
# create own custom patient
p = pc.get_patient()
# list of patient initial baseline(not changed in simulaton) property used by PE that is customizable
"""Age   	SEScalarTim
AlveoliSurfaceArea   	SEScalarAre
BasalMetabolicRate   	SEScalarPower
BloodVolumeBaseline   	SEScalarVolume
BodyFatFraction   	SEScalar0To1
BodyMassIndex   	SEScalar
DiastolicArterialPressureBaseline   	SEScalarPressure
FunctionalResidualCapacity   	SEScalarVolume
HeartRateBaseline   	SEScalarFrequency
HeartRateMaximum   	SEScalarFrequency
HeartRateMinimum   	SEScalarFrequency
Height   	SEScalarLength
IdealBodyWeight   	SEScalarMass
MeanArterialPressureBaseline   	SEScalarPressure
PulsePressureBaseline   	SEScalarPressure
ResidualVolume   	SEScalarVolume
RespirationRateBaseline   	SEScalarFrequency
RightLungRatio   	SEScalar0To1
Sex   	Enum[Male or Female]
SkinSurfaceArea   	SEScalarArea
SystolicArterialPressureBaseline   	SEScalarPressure
TotalLungCapacity   	SEScalarVolume
Weight   	SEScalarMass
"""
# built engine bin folder includes json XML files of standard patient states
import sys

sys.path.insert(0, '/vol/bitbucket/jw2824/Pulse/engine/src/python')
sys.path.insert(0, '/vol/bitbucket/jw2824/Pulse/builds/Innerbuild/src/python')

from pulse.engine.PulseEngine import PulseEngine
from pulse.cdm.engine import SEDataRequest, SEDataRequestManager
from pulse.cdm.patient import eSex, SEPatient, SEPatientConfiguration
from pulse.cdm.io.patient import serialize_patient_from_file
from pulse.cdm.scalars import ElectricPotentialUnit, FrequencyUnit, LengthUnit, MassUnit, MassPerVolumeUnit, \
    PressureUnit, TemperatureUnit, TimeUnit, VolumeUnit, VolumePerTimeUnit
import pulse.cdm.patient_actions as actions
import pulse.cdm.patient_conditions as conditions
import inspect
import re
import xml.etree.ElementTree as ET
import simplejson as json

# Create our PatientConfiguration object
pc = SEPatientConfiguration()
# By default, pulse will look for data files in the working directory of your program "./"
# You can change that in your patient configuration
pc.set_data_root_dir("./")
# create own custom patient, object type SEPatient
p = pc.get_patient()
# list of patient initial baseline(not changed in simulaton) property used by PE that is customizable, set by SEPatient.get_XXX().set(XXX)
patient_properties = ["_name", "_sex", "_age", "_weight", "_height", "_body_density",
                      "_body_fat_fraction", "_body_mass_index", "_ideal_body_weight",
                      "_lean_body_mass", "_alveoli_surface_area", "_right_lung_ratio",
                      "_skin_surface_area", "_basal_metabolic_rate", "_blood_volume_baseline",
                      "_diastolic_arterial_pressure_baseline", "_heart_rate_baseline",
                      "_mean_arterial_pressure_baseline", "_pulse_pressure_baseline",
                      "_respiration_rate_baseline", "_systolic_arterial_pressure_baseline",
                      "_tidal_volume_baseline", "_heart_rate_maximum", "_heart_rate_minimum",
                      "_expiratory_reserve_volume", "_functional_residual_capacity",
                      "_inspiratory_capacity", "_inspiratory_reserve_volume",
                      "_residual_volume", "_total_lung_capacity", "_vital_capacity"]
editable_patient_properties = [
    "Age   	SEScalarTim",
    "AlveoliSurfaceArea   	SEScalarArea",
    "BasalMetabolicRate   	SEScalarPower",
    "BloodVolumeBaseline   	SEScalarVolume",
    "BodyFatFraction   	SEScalar0To1",
    "BodyMassIndex   	SEScalar",
    "DiastolicArterialPressureBaseline   	SEScalarPressure",
    "FunctionalResidualCapacity   	SEScalarVolume",
    "HeartRateBaseline   	SEScalarFrequency",
    "HeartRateMaximum   	SEScalarFrequency",
    "HeartRateMinimum   	SEScalarFrequency",
    "Height   	SEScalarLength",
    "IdealBodyWeight   	SEScalarMass",
    "MeanArterialPressureBaseline   	SEScalarPressure",
    "PulsePressureBaseline   	SEScalarPressure",
    "ResidualVolume   	SEScalarVolume",
    "RespirationRateBaseline   	SEScalarFrequency",
    "RightLungRatio   	SEScalar0To1",
    "Sex   	Enum[Male or Female]",
    "SkinSurfaceArea   	SEScalarArea",
    "SystolicArterialPressureBaseline   	SEScalarPressure",
    "TotalLungCapacity   	SEScalarVolume",
    "Weight   	SEScalarMass"]
# need to redesign the state used by LLM (with the prompt) according to the capability of Pulse. Email supervisor for advice!
# convert state to json patient format!
# example /vol/bitbucket/jw2824/Pulse/builds/install/bin/patients/Soldier.json
with open('/vol/bitbucket/jw2824/Pulse/builds/install/bin/patients/Soldier.json') as f:
    d = json.load(f)
    print(d)
# {
#   "Name": "Soldier",
#   "Age": {
#     "ScalarTime": {
#       "Value": 22.0,
#       "Unit": "yr"
#     }
#   },
#   "Weight": {
#     "ScalarMass": {
#       "Value": 170.0,
#       "Unit": "lb"
#     }
#   },
#   "Height": {
#     "ScalarLength": {
#       "Value": 71.0,
#       "Unit": "in"
#     }
#   },
#   "BodyFatFraction": {
#     "Scalar0To1": {
#       "Value": 0.18
#     }
#   },
#   "DiastolicArterialPressureBaseline": {
#     "ScalarPressure": {
#       "Value": 73.5,
#       "Unit": "mmHg"
#     }
#   },
#   "HeartRateBaseline": {
#     "ScalarFrequency": {
#       "Value": 84.0,
#       "Unit": "1/min"
#     }
#   },
#   "RespirationRateBaseline": {
#     "ScalarFrequency": {
#       "Value": 16.0,
#       "Unit": "1/min"
#     }
#   },
#   "SystolicArterialPressureBaseline": {
#     "ScalarPressure": {
#       "Value": 114.0,
#       "Unit": "mmHg"
#     }
#   }
# }

# get all available patient actions for limiting LLM
# list_of_actions = [c for c in dir(actions) if inspect.isclass(getattr(actions, c)) and c.startswith("SE")]
list_of_actions = ['AcuteRespiratoryDistressSyndromeExacerbation', 'AcuteStress', 'AirwayObstruction',
                   'Arrhythmia', 'AsthmaAttack', 'BrainInjury', 'Bronchoconstriction',
                   'CardiovascularMechanicsModification', 'CardiovascularMechanicsModifiers', 'ChestCompression',
                   'ChestCompressionAutomated', 'ChestCompressionInstantaneous', 'ChestOcclusiveDressing',
                   'ChronicObstructivePulmonaryDiseaseExacerbation', 'ConsciousRespiration', 'ConsumeNutrients',
                   'Dyspnea', 'Exercise', 'ForcedExhale', 'ForcedInhale', 'ForcedPause', 'Hemorrhage',
                   'Hemothorax', 'ImpairedAlveolarExchangeExacerbation', 'Intubation', 'MechanicalVentilation',
                   'NeedleDecompression', 'Nutrition', 'PericardialEffusion',
                   'PneumoniaExacerbation', 'PulmonaryShuntExacerbation', 'RespiratoryFatigue',
                   'RespiratoryMechanics', 'RespiratoryMechanicsConfiguration',
                   'RespiratoryMechanicsModification', 'RespiratoryMechanicsModifiers', 'SubstanceBolus',
                   'SubstanceCompoundInfusion', 'SubstanceInfusion', 'SupplementalOxygen',
                   'TensionPneumothorax', 'TubeThoracostomy', 'Urinate', 'UseInhaler']
# get all available patient conditions for limiting LLM
# list_of_conditions = [c for c in dir(conditions) if inspect.isclass(getattr(conditions, c)) and c.startswith("SE")]
list_of_conditions = ['AcuteRespiratoryDistressSyndrome', 'ChronicAnemia', 'ChronicHeartFailure',
                      'ChronicObstructivePulmonaryDisease', 'ChronicPericardialEffusion', 'ChronicRenalStenosis',
                      'ChronicVentricularSystolicDysfunction', 'Dehydration',
                      'ImpairedAlveolarExchange', 'Pneumonia', 'PulmonaryFibrosis',
                      'PulmonaryShunt', 'Sepsis']
# list of all condition types, in SEPatientConfiguration._condition_manager as type SEConditionManager
__slots__ = ["_ards", "_anemia", "_copd", "_cvsd", "_impaired_alveolar_exchange",
             "_dehydration", "_pericardial_effusion", "_pneumonia",
             "_pulmonary_fibrosis", "_pulmonary_shunt", "_renal_stenosis", "_sepsis",
             "_initial_environmental_conditions"]
# need to have a map between the words used in the scenarios and the words used by the engine.

# use regex to parse state from LLM output
test_state = """<state>
    <index>001</index>
    <time_elapsed_since_first_state format="Day/Hour/Minute">0/00/00</time_elapsed_since_first_state>
    <demographics>
        <age>45</age>
        <gender>Male</gender>
        <ethnicity>Caucasian</ethnicity>
    </demographics>
    <medical_diagnosis description="the core issue to be handled">Ventricular Fibrillation (VF) Cardiac Arrest</medical_diagnosis>
    <symptoms description="abnormalities felt or experienced by virtual patient">
        <entry>Loss of consciousness</entry>
        <entry>Palpitations</entry>
        <entry>Chest pain</entry>
    </symptoms>
    <medical_signs description="observable indications of medical conditions on virtual patient">
        <entry>Irregular heartbeats</entry>
        <entry>Pale skin</entry>
        <entry>Blue lips</entry>
    </medical_signs>
    <treatments description="list of applied medical interventions">
    </treatments>
    <medical_test_results description="results of medical tests conducted">
    </medical_test_results>
    <nursing_observations>
        <body_temperature unit="degree Celsius">37.0</body_temperature>
        <respiratory_rate unit="per minute">0</respiratory_rate>
        <heart_rate unit="per minute">0</heart_rate>
        <pain_score range="0 to 10">7</pain_score>
        <level_of_alertness range="alert/verbal_responsive/pain_responsive/unresponsive">unresponsive</level_of_alertness>
        <blood_oxygen_saturation unit="%">95</blood_oxygen_saturation>
        <blood_pressure unit="mmHg">0</blood_pressure>
    </nursing_observations>
</state>
"""


def getstate(reply):
    match = re.search(r'<state>\n +<index>(\d+)<\/index>\n +<time_elapsed_since_first_state format="Day\/Hour\/Minute">(\d+\/\d+\/\d+)<\/time_elapsed_since_first_state>\n +<demographics>\n +<age>(\d+)<\/age>\n +<gender>(\w+)<\/gender>\n +<ethnicity>([\S\s]+?)<\/ethnicity>\n +<\/demographics>\n +<medical_diagnosis description="the core issue to be handled">([\S\s]+?)<\/medical_diagnosis>\n +<symptoms description="abnormalities felt or experienced by virtual patient">([\S\s]+?)\n +<\/symptoms>\n +<medical_signs description="observable indications of medical conditions on virtual patient">([\S\s]+?)\n +<\/medical_signs>\n +<treatments description="list of applied medical interventions">([\S\s]*?)\n +<\/treatments>\n +<medical_test_results description="results of medical tests conducted">([\S\s]*?)\n +<\/medical_test_results>\n +<nursing_observations>\n +<body_temperature unit="degree Celsius">([\d.]+)<\/body_temperature>\n +<respiratory_rate unit="per minute">([\d.]+)<\/respiratory_rate>\n +<heart_rate unit="per minute">([\d.]+)<\/heart_rate>\n +<pain_score range="0 to 10" notice= "0 if unconscious">(\d+)<\/pain_score>\n +<level_of_alertness range="alert\/verbal_responsive\/pain_responsive\/unresponsive">(alert|verbal_responsive|pain_responsive|unresponsive)<\/level_of_alertness>\n +<blood_oxygen_saturation unit="%">([\d.]+)<\/blood_oxygen_saturation>\n +<blood_pressure unit="mmHg" notice="0 if heart_rate is 0">([\d.]+)<\/blood_pressure>\n +<\/nursing_observations>\n<\/state>',
        reply)
    if match is None:
        return None
    base = '<?xml version="1.0"?>\n'+reply
    root = ET.fromstring(base) # a recursive tree of Elements, example:
    # root.tag = "state"
    # root.attrib = {}
    # root.text = everthing between <state> and <\state>
    # for child in root: to access its child Elements
    return root

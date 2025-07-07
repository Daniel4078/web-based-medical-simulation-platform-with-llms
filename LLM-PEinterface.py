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
pulse = PulseEngine()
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
# the default monitored data
data_request_mgr = SEDataRequestManager()
data_request_mgr.set_data_requests([
    SEDataRequest.create_physiology_request("HeartRate", unit=FrequencyUnit.Per_min),
    SEDataRequest.create_physiology_request("ArterialPressure", unit=PressureUnit.mmHg),
    SEDataRequest.create_physiology_request("MeanArterialPressure", unit=PressureUnit.mmHg),
    SEDataRequest.create_physiology_request("SystolicArterialPressure", unit=PressureUnit.mmHg),
    SEDataRequest.create_physiology_request("DiastolicArterialPressure", unit=PressureUnit.mmHg),
    SEDataRequest.create_physiology_request("OxygenSaturation"),
    SEDataRequest.create_physiology_request("EndTidalCarbonDioxidePressure", unit=PressureUnit.mmHg),
    SEDataRequest.create_physiology_request("RespirationRate", unit=FrequencyUnit.Per_min),
    SEDataRequest.create_physiology_request("SkinTemperature", unit=TemperatureUnit.C),
    SEDataRequest.create_physiology_request("CardiacOutput", unit=VolumePerTimeUnit.L_Per_min),
    SEDataRequest.create_physiology_request("BloodVolume", unit=VolumeUnit.mL),
    SEDataRequest.create_ecg_request("Lead3ElectricPotential", unit=ElectricPotentialUnit.mV),
    # the engine only comes with Lead3 versions of ECG
    SEDataRequest.create_gas_compartment_substance_request("Carina", "CarbonDioxide", "PartialPressure",
                                                           unit=PressureUnit.mmHg)
])
# generate nursing observations as json from engine data
# The results array contains a value for each of the data requests made above
# The order of the array is in the same order as the data requests array is
# NOTE that the results array also contains the simulation time at results[0]
# So the length is Number of Data Requests + 1
# Think of this array as starting at index 1, and in the same order as above
results = pulse.pull_data()
ns_root = ET.Element('nursing_observations')
bt = ET.SubElement(ns_root, 'body_temperature', attrib={'unit': "degree Celsius"})
bt.text = results[9]  # should be skin or body temp?
rr = ET.SubElement(ns_root, 'respiratory_rate', attrib={'unit': "per minute"})
rr.text = results[8]
hr = ET.SubElement(ns_root, 'heart_rate', attrib={'unit': "per minute"})
hr.text = results[1]
ps = ET.SubElement(ns_root, 'pain_score', attrib={'range': "0 to 10", 'notice': "0 if unconscious"})
# the engine does not model patient feelings like pain at all
loa = ET.SubElement(ns_root, 'level_of_alertness',
                    attrib={'range': "alert/verbal_responsive/pain_responsive/unresponsive"})
# same as above
bos = ET.SubElement(ns_root, 'blood_oxygen_saturation', attrib={'unit': "%"})
bos.text = results[6]
bp = ET.SubElement(ns_root, 'mean_arterial_pressure', attrib={'unit': "mmHg", 'notice': "0 if heart_rate is 0"})
bp.text = results[2]  # or 3 or 4 + 5, use mean should be good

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
                      'ChronicVentricularSystolicDysfunction', 'Dehydration', 'ImpairedAlveolarExchange', 'Pneumonia',
                      'PulmonaryFibrosis', 'PulmonaryShunt', 'Sepsis']
# list of all condition types, in SEPatientConfiguration._condition_manager as type SEConditionManager
__slots__ = ["_ards", "_anemia", "_copd", "_cvsd", "_impaired_alveolar_exchange", "_dehydration",
             "_pericardial_effusion", "_pneumonia", "_pulmonary_fibrosis", "_pulmonary_shunt", "_renal_stenosis",
             "_sepsis", "_initial_environmental_conditions"]
# the list of all substances already available in builds/install/bin/substances.
substances = ["Acetoacetate", "Carboxyhemoglobin", "ForestFireParticulate", "Lorazepam", "Oxygen", "Sodium", "Albumin",
              "Chloride", "Furosemide", "Midazolam", "Oxyhemoglobin", "Succinylcholine", "Albuterol", "Blood",
              "PackedRBC", "Saline", "Sweat", "Globulin", "Morphine", "Phenylephrine", "Tristearin",
              "Bicarbonate", "Creatinine", "Glucose", "Naloxone", "Potassium", "Urea", "Calcium", "Desflurane",
              "Hemoglobin", "Nitrogen", "Pralidoxime", "Carbaminohemoglobin", "Epinephrine", "Insulin",
              "Norepinephrine", "Prednisone", "CarbonDioxide", "Etomidate", "Ketamine", "Oversedation", "Propofol",
              "CarbonMonoxide", "Fentanyl", "Lactate", "OxyCarbaminohemoglobin", "Rocuronium"]
# can add more customized substance by:
"""{
  "Name": "Calcium",
  "MolarMass": {
    "ScalarMassPerAmount": {
      "Value": 40.08,
      "Unit": "g/mol"
    }
  },
  "State": "Liquid",
  "Clearance": {
    "SystemicClearance": {
      "FractionExcretedInFeces": {
        "Scalar0To1": {
        }
      },
      "FractionUnboundInPlasma": {
        "Scalar0To1": {
          "Value": 1.0
        }
      },
      "IntrinsicClearance": {
        "ScalarVolumePerTimeMass": {
          "Unit": "mL/min kg"
        }
      },
      "RenalClearance": {
        "ScalarVolumePerTimeMass": {
          "Unit": "mL/min kg"
        }
      },
      "SystemicClearance": {
        "ScalarVolumePerTimeMass": {
          "Value": 0.018,
          "Unit": "mL/min kg"
        }
      }
    },
    "RenalClearance": {
      "Clearance": {
        "ScalarVolumePerTimeMass": {
          "Unit": "mL/min kg"
        }
      },
      "Regulation": {
        "ChargeInBlood": "Positive",
        "FractionUnboundInPlasma": {
          "Scalar0To1": {
            "Value": 1.0
          }
        },
        "ReabsorptionRatio": {
          "Value": 0.99
        },
        "TransportMaximum": {
          "ScalarMassPerTime": {
            "Value": "Infinity",
            "Unit": "mg/min"
          }
        }
      }
    }
  },
  "Valence": {
    "Value": 2.0
  }
}"""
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
        <entry>Unconsciousness</entry>
        <entry>Seizure activity</entry>
        <entry>Blue discoloration of the skin</entry>
    </symptoms>
    <medical_signs description="observable indications of medical conditions on virtual patient">
        <entry>Ventricular fibrillation on ECG</entry>
        <entry>Pale and cool skin</entry>
        <entry>Weak or absent pulses</entry>
    </medical_signs>
    <treatments description="list of applied medical interventions">
    </treatments>
    <medical_test_results description="results of medical tests conducted">
    </medical_test_results>
    <nursing_observations>
        <body_temperature unit="degree Celsius">35.5</body_temperature>
        <respiratory_rate unit="per minute">12</respiratory_rate>
        <heart_rate unit="per minute">0</heart_rate>
        <pain_score range="0 to 10" notice= "0 if unconscious">0</pain_score>
        <level_of_alertness range="alert/verbal_responsive/pain_responsive/unresponsive">unresponsive</level_of_alertness>
        <blood_oxygen_saturation unit="%">85</blood_oxygen_saturation>
        <blood_pressure unit="mmHg" notice="0 if heart_rate is 0">0</blood_pressure>
    </nursing_observations>
</state>"""


def getstate(reply):
    match = re.search(
        r'<state>\n +<index>(\d+)<\/index>\n +<time_elapsed_since_first_state format="Day\/Hour\/Minute">(\d+\/\d+\/\d+)<\/time_elapsed_since_first_state>\n +<demographics>\n +<age>(\d+)<\/age>\n +<gender>(\w+)<\/gender>\n +<ethnicity>([\S\s]+?)<\/ethnicity>\n +<\/demographics>\n +<medical_diagnosis description="the core issue to be handled">([\S\s]+?)<\/medical_diagnosis>\n +<symptoms description="abnormalities felt or experienced by virtual patient">([\S\s]+?)\n +<\/symptoms>\n +<medical_signs description="observable indications of medical conditions on virtual patient">([\S\s]+?)\n +<\/medical_signs>\n +<treatments description="list of applied medical interventions">([\S\s]*?)\n +<\/treatments>\n +<medical_test_results description="results of medical tests conducted">([\S\s]*?)\n +<\/medical_test_results>\n +<nursing_observations>\n +<body_temperature unit="degree Celsius">([\d.]+)<\/body_temperature>\n +<respiratory_rate unit="per minute">([\d.]+)<\/respiratory_rate>\n +<heart_rate unit="per minute">([\d.]+)<\/heart_rate>\n +<pain_score range="0 to 10" notice= "0 if unconscious">(\d+)<\/pain_score>\n +<level_of_alertness range="alert\/verbal_responsive\/pain_responsive\/unresponsive">(alert|verbal_responsive|pain_responsive|unresponsive)<\/level_of_alertness>\n +<blood_oxygen_saturation unit="%">([\d.]+)<\/blood_oxygen_saturation>\n +<blood_pressure unit="mmHg" notice="0 if heart_rate is 0">([\d.]+)<\/blood_pressure>\n +<\/nursing_observations>\n<\/state>',
        reply)
    if match is None:
        return None
    base = '<?xml version="1.0"?>\n' + reply
    root = ET.fromstring(base)  # a recursive tree of Elements, example:
    # root.tag = "state"
    # root.attrib = {}
    # root.text = everthing between <state> and <\state>
    # for child in root: to access its child Elements
    return root

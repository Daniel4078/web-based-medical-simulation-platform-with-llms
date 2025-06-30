import sys
sys.path.insert(0,'/vol/bitbucket/jw2824/Pulse/engine/src/python')
sys.path.insert(0,'/vol/bitbucket/jw2824/Pulse/builds/Innerbuild/src/python')

from pulse.engine.PulseEngine import PulseEngine
from pulse.cdm.engine import SEDataRequest, SEDataRequestManager
from pulse.cdm.patient import eSex, SEPatient, SEPatientConfiguration
from pulse.cdm.io.patient import serialize_patient_from_file
from pulse.cdm.scalars import ElectricPotentialUnit, FrequencyUnit, LengthUnit, MassUnit, MassPerVolumeUnit, \
    PressureUnit, TemperatureUnit, TimeUnit, VolumeUnit, VolumePerTimeUnit
import pulse.cdm.patient_actions as actions
import pulse.cdm.patient_conditions as conditions
import inspect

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
# built engine bin folder includes json XML files of standard patient states

# get all available patient actions for limiting LLM
# list_of_actions = [c for c in dir(actions) if inspect.isclass(getattr(actions, c)) and c.startswith("SE")]
list_of_actions = ['SEAction', 'SEAcuteRespiratoryDistressSyndromeExacerbation', 'SEAcuteStress', 'SEAirwayObstruction', 'SEArrhythmia', 'SEAsthmaAttack', 'SEBrainInjury', 'SEBronchoconstriction', 'SECardiovascularMechanicsModification', 'SECardiovascularMechanicsModifiers', 'SEChestCompression', 'SEChestCompressionAutomated', 'SEChestCompressionInstantaneous', 'SEChestOcclusiveDressing', 'SEChronicObstructivePulmonaryDiseaseExacerbation', 'SEConsciousRespiration', 'SEConsumeNutrients', 'SEDyspnea', 'SEExercise', 'SEForcedExhale', 'SEForcedInhale', 'SEForcedPause', 'SEHemorrhage', 'SEHemothorax', 'SEImpairedAlveolarExchangeExacerbation', 'SEIntubation', 'SEMechanicalVentilation', 'SENeedleDecompression', 'SENutrition', 'SEPatientAction', 'SEPericardialEffusion', 'SEPneumoniaExacerbation', 'SEPulmonaryShuntExacerbation', 'SERespiratoryFatigue', 'SERespiratoryMechanics', 'SERespiratoryMechanicsConfiguration', 'SERespiratoryMechanicsModification', 'SERespiratoryMechanicsModifiers', 'SEScalar0To1', 'SEScalarArea', 'SEScalarForce', 'SEScalarFrequency', 'SEScalarLength', 'SEScalarMassPerVolume', 'SEScalarPressure', 'SEScalarTime', 'SEScalarVolume', 'SEScalarVolumePerTime', 'SESubstanceBolus', 'SESubstanceCompoundInfusion', 'SESubstanceInfusion', 'SESupplementalOxygen', 'SETensionPneumothorax', 'SETubeThoracostomy', 'SEUrinate', 'SEUseInhaler']
# get all available patient conditions for limiting LLM
# list_of_conditions = [c for c in dir(conditions) if inspect.isclass(getattr(conditions, c)) and c.startswith("SE")]
list_of_conditions = ['SEAcuteRespiratoryDistressSyndrome', 'SEChronicAnemia', 'SEChronicHeartFailure', 'SEChronicObstructivePulmonaryDisease', 'SEChronicPericardialEffusion', 'SEChronicRenalStenosis', 'SEChronicVentricularSystolicDysfunction', 'SECondition', 'SEDehydration', 'SEImpairedAlveolarExchange', 'SEPatientCondition', 'SEPneumonia', 'SEPulmonaryFibrosis', 'SEPulmonaryShunt', 'SEScalar0To1', 'SEScalarArea', 'SEScalarVolume', 'SESepsis']
# list of all condition types, in SEPatientConfiguration._condition_manager as type SEConditionManager
__slots__ = ["_ards", "_anemia", "_copd", "_cvsd", "_impaired_alveolar_exchange",
             "_dehydration", "_pericardial_effusion", "_pneumonia",
             "_pulmonary_fibrosis", "_pulmonary_shunt", "_renal_stenosis", "_sepsis",
             "_initial_environmental_conditions"]
# need to have a map between the words used in the scenarios and the words used by the engine.
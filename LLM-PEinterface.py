import sys
from os.path import dirname, abspath

CompletePathToThisRepoParentFolder = dirname(dirname(abspath(__file__)))
sys.path.insert(0, CompletePathToThisRepoParentFolder+'/Pulse/engine/src/python')
sys.path.insert(0, CompletePathToThisRepoParentFolder+'/Pulse/builds/Innerbuild/src/python')

from pulse.engine.PulseEngine import PulseEngine
from pulse.cdm.engine import SEDataRequest, SEDataRequestManager, SEAction, eSwitch, eSide, eGate, IEventHandler, \
    SEEventChange, eEvent, eSerializationFormat
from pulse.cdm.patient import SEPatient, SEPatientConfiguration
from pulse.cdm.scalars import FrequencyUnit, PressureUnit, TemperatureUnit, VolumePerTimeUnit, VolumeUnit, ElectricPotentialUnit
import pulse.cdm.patient_actions as actions
import pulse.cdm.patient_conditions as conditions
from unsloth import FastLanguageModel
import torch
import torch.distributed as dist
import os
import time
import re
import pandas as pd
from transformers.utils import logging
import xml.etree.ElementTree as ET
import json

# LLM setting up
# logging.set_verbosity_error()  # only report errors. INFO 20 for reports error, warnings and basic information.
os.environ['HF_HOME'] = CompletePathToThisRepoParentFolder+'/cache'
os.environ["UNSLOTH_DISABLE_STATISTICS"] = "1"
os.environ["TRITON_CACHE_DIR"] = CompletePathToThisRepoParentFolder+'/cache'
model_id = CompletePathToThisRepoParentFolder+"/HuatuoSkywork"
model, tokenizer = FastLanguageModel.from_pretrained(
    model_name=model_id,
    max_seq_length=2048,  # increase for longer reasoning traces
    # load_in_4bit=True,
    fast_inference=True,
    # max_lora_rank=32,  # Larger rank = smarter, but slower
    gpu_memory_utilization=0.9,  # Reduce if out of memory
    local_files_only=True,
    cache_dir=CompletePathToThisRepoParentFolder+"/cache",
)
FastLanguageModel.for_inference(model)


def getreply(messages):
    reply = run_model(messages)
    return reply


def run_model(messages):
    inputs = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True, return_tensors="pt").to(
        model.device)
    prompt_length = inputs.shape[-1]
    outputs = model.generate(input_ids=inputs, max_new_tokens=3000)
    reply = tokenizer.decode(outputs[:, prompt_length:][0], skip_special_tokens=True, clean_up_tokenization_spaces=True)
    return None


# PE setting up
pulse = PulseEngine(data_root_dir=CompletePathToThisRepoParentFolder+"/Pulse/builds/install/bin")
pc = SEPatientConfiguration()
pc.set_data_root_dir(CompletePathToThisRepoParentFolder+"/Pulse/builds/install/bin")
pulse.set_log_filename("LLMPEinterface.log")
# set up data request
data_request_mgr = SEDataRequestManager()
data_request_mgr.set_data_requests([  # the default monitored data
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
data_request_mgr.set_samples_per_second(1)  # change result recording density
data_request_mgr.set_results_filename("LLM&PE.csv")  # auto log all results

p = pc.get_patient()  # create own custom patient, object type SEPatient
# list of patient initial baseline(not changed in simulation) property used by PE that is customizable, set by SEPatient.get_XXX().set(XXX)
# except SEPatient.set_name(name: str), SEPatient.invalidate_name(), SEPatient.set_sex(eSex)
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

# generate nursing observations as json from engine data
def capture_nursing_observations(results):
    ns_root = ET.Element('nursing_observations')
    bt = ET.SubElement(ns_root, 'core_temperature', attrib={'unit': "degree Celsius"})
    bt.text = results[9]
    rr = ET.SubElement(ns_root, 'respiratory_rate', attrib={'unit': "per minute"})
    rr.text = results[8]
    hr = ET.SubElement(ns_root, 'heart_rate', attrib={'unit': "per minute"})
    hr.text = results[1]
    ps = ET.SubElement(ns_root, 'pain_score', attrib={'range': "0 to 10", 'notice': "0 if unconscious"})
    # the engine does not model patient feelings like pain at all
    loa = ET.SubElement(ns_root, 'level_of_alertness', attrib={'range': "alert/verbal_responsive/pain_responsive/unresponsive"})
    # same as above
    bos = ET.SubElement(ns_root, 'blood_oxygen_saturation', attrib={'unit': "%"})
    bos.text = results[6]
    bp = ET.SubElement(ns_root, 'mean_arterial_pressure', attrib={'unit': "mmHg", 'notice': "0 if heart_rate is 0"})
    bp.text = results[2]  # or 3 or 4 + 5, use mean should be good
    return ns_root

# convert state to json patient format!


class MyEventHandler(IEventHandler):
    __slots__ = ["current"]

    def __init__(self):
        super().__init__()
        self.current = [[eEvent(i), False, None] for i in range(51)]

    def handle_event(self, change: SEEventChange):
        self.current[change.event.value] = [change.event, change.active, change.sim_time]

events = MyEventHandler()
pulse.set_event_handler(events)

# use regex to parse state from LLM output
def getstate(reply, index):
    match = re.search(
        r'<state>\n +<index>0?'+str(index)+'<\/index>\n +<time_elapsed_since_first_state unit="Minute">([\d.]+)<\/time_elapsed_since_first_state>\n +<demographics>\n +<age>(\d+)<\/age>\n +<gender range="Male\/Female">(\w+)<\/gender>\n +<ethnicity>([\S\s]+?)<\/ethnicity>\n +<\/demographics>\n +<medical_diagnosis description="the core issue to be handled">([\S\s]+?)<\/medical_diagnosis>\n +<symptoms description="abnormalities felt or experienced by virtual patient">([\S\s]+?)\n +<\/symptoms>\n +<medical_signs description="observable indications of medical conditions on virtual patient">([\S\s]+?)\n +<\/medical_signs>\n +<treatments description="list of applied medical interventions">([\S\s]*?)\n +<\/treatments>\n +<medical_tests description="list of medical tests conducted">([\S\s]*?)\n +<\/medical_tests>\n +<nursing_observations>\n +<core_temperature unit="degree Celsius">([\d.]+)<\/core_temperature>\n +<respiratory_rate unit="per minute">([\d.]+)<\/respiratory_rate>\n +<heart_rate unit="per minute">([\d.]+)<\/heart_rate>\n +<pain_score range="0 to 10" notice= "0 if unconscious">(\d+)<\/pain_score>\n +<level_of_alertness range="alert\/verbal_responsive\/pain_responsive\/unresponsive">(alert|verbal_responsive|pain_responsive|unresponsive)<\/level_of_alertness>\n +<blood_oxygen_saturation>([\d.]+)<\/blood_oxygen_saturation>\n +<mean_arterial_pressure unit="mmHg" notice="0 if heart_rate is 0">([\d.]+)<\/mean_arterial_pressure>\n +<\/nursing_observations>\n<\/state>',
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

# let user set up patient
pc.set_patient_file(CompletePathToThisRepoParentFolder+"/Pulse/builds/install/bin/patients/StandardMale.json")
pulse.initialize_engine(pc, data_request_mgr)
acts = [] # list of actions
# example of adding an action
vena_cava = actions.SEHemorrhage()
vena_cava.set_compartment(actions.eHemorrhage_Compartment.VenaCava.value)
vena_cava.get_severity().set_value(0.1)
pulse.process_action(vena_cava)
acts.append(vena_cava)

# new patient state need to include the list of currently active actions and conditions on patient, list of json strings for easy seriziation into engine
# LLM also need to translate user's interventions (and data queries) into instances in the list of patient actions and conditions (and datarequest properties)
# need to generate a string of all available patient conditions: src/schema/pulse/cdm/bind/PatientConditions.proto
# and all properties the data request can get: src/schema/pulse/cdm/bind/Physiology.proto

# main loop
while True:
    mode = input("request apply intervention (INT) or request medical examination (EXAM):") # get (formatted) user input, let user choose query type upfront
    if mode == "INT":
        wait = input("input the amount of time in minutes that passes between this and next state: ")
        entry = input("input the name of applied intervention, or enter 'None' to not do any intervention: ")
        if entry == 'None':
            query = """<time_passed unit="Minute">{}</time_passed>
<intervention>None</intervention>"""
        else:
            start_stamp = input("input when is the intervention applied, as in minutes since initial state: ")
            route = input("input the application route or method the intervention: ")
            dose = input("input the dose or amount of the intervention: ")
            frequency = input("input the application frequency or duration of the intervention: ")
            query = """<time_passed unit="Minute">{}</time_passed>
<intervention>
    <name>{}</name>
    <start_time_since_first_state unit="Minute">{}</start_time_since_first_state>
    <method_or_route>{}</method_or_route>
    <amount_or_dose>{}</amount_or_dose>
    <application_frequency_or_duration>{}</application_frequency_or_duration>
</intervention>""".format(wait, entry, start_stamp, route, dose, frequency)
    elif mode == "EXAM":
        entry = input("input the name of medical examination: ")
        start_stamp = input("input when is the intervention applied, as in minutes since initial state: ")
        ty = input("input the format of the examination's results: ")
        query = """<test>
    <name>{}</name>
    <start_time_since_first_state unit="Minute">{}</start_time_since_first_state>
    <result_type>{}</result_type>
    <result_content></result_content>
</test>""".format(entry, start_stamp, ty)

    # LLM interpret with current state, translate into commands for PE
    # tell LLM available
    # add new conditions with SEConditionManager, add
    # update PE monitoring data: extract current state as string (format in cdm.engine.eSerializationFormat),
    state = pulse.serialize_to_string(eSerializationFormat.JSON)
    requests = data_request_mgr.get_data_requests()
    # class eDataRequest_category(Enum):
    #     Patient = 0
    #     Physiology = 1
    #     Environment = 2
    #     Action = 3
    #     GasCompartment = 4
    #     LiquidCompartment = 5
    #     ThermalCompartment = 6
    #     TissueCompartment = 7
    #     Substance = 8
    #     AnesthesiaMachine = 9
    #     BagValveMask = 10
    #     ECG = 11
    #     ECMO = 12
    #     Inhaler = 13
    #     MechanicalVentilator = 14
    nr=SEDataRequest.create_physiology_request("CoreTemperature", unit=TemperatureUnit.C)# new request
    requests.append(nr)
    # update DRM
    data_request_mgr.set_data_requests(requests)
    pulse.serialize_from_string(state, data_request_mgr, eSerializationFormat.JSON)# reconfigure engine

    # update actions and conditions
    cons = pc.get_conditions()
    for ac in acts: # edit old actions severity
        pass
    # add new actions, example:
    leg = actions.SEHemorrhage()
    leg.set_compartment(actions.eHemorrhage_Compartment.RightLeg.value)
    leg.get_severity().set_value(0.9)
    pulse.process_action(leg)
    acts.append(leg)

    # pull data out to update current state
    results = pulse.pull_data()
    ns = capture_nursing_observations(results)
    active_event = pulse.pull_active_events()
    triggers = events.current()
    activated = ""
    for tri in triggers:
        if tri[1]:
            return_text = ("{} is {}").format(tri[0], "Active")
            if tri[2].is_valid():
                return_text += (" @ {};").format(tri[2])
            activated += return_text
    results.append(activated)
    # LLM takes results and new state, generate response for user

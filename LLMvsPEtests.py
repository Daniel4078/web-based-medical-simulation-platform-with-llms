import sys

sys.path.insert(0, '/vol/bitbucket/jw2824/Pulse/engine/src/python')
sys.path.insert(0, '/vol/bitbucket/jw2824/Pulse/builds/Innerbuild/src/python')

from pulse.engine.PulseEngine import PulseEngine
from pulse.cdm.engine import SEDataRequest, SEDataRequestManager
from pulse.cdm.patient import eSex, SEPatient, SEPatientConfiguration
from pulse.cdm.scalars import ElectricPotentialUnit, FrequencyUnit, LengthUnit, MassUnit, MassPerVolumeUnit, \
    PressureUnit, TemperatureUnit, TimeUnit, VolumeUnit, VolumePerTimeUnit, PressureTimePerVolumeUnit, VolumePerPressureUnit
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
# import simplejson as json

# logging.set_verbosity_error()  # only report errors. INFO 20 for reports error, warnings and basic information.
os.environ['HF_HOME'] = '/vol/bitbucket/jw2824/cache'
os.environ["UNSLOTH_DISABLE_STATISTICS"] = "1"
os.environ["TRITON_CACHE_DIR"] = '/vol/bitbucket/jw2824/cache'
model_id = "/vol/bitbucket/jw2824/individual/HuatuoSkywork"

model, tokenizer = FastLanguageModel.from_pretrained(
    model_name=model_id,
    max_seq_length=2048,  # increase for longer reasoning traces
    # load_in_4bit=True,
    fast_inference=True,
    # max_lora_rank=32,  # Larger rank = smarter, but slower
    gpu_memory_utilization=0.9,  # Reduce if out of memory
    local_files_only=True,
    cache_dir="/vol/bitbucket/jw2824/cache",
)
FastLanguageModel.for_inference(model)


def getreply(messages):
    inputs = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True, return_tensors="pt").to(
        model.device)
    prompt_length = inputs.shape[-1]
    outputs = model.generate(input_ids=inputs, max_new_tokens=3000)
    reply = tokenizer.decode(outputs[:, prompt_length:][0], skip_special_tokens=True, clean_up_tokenization_spaces=True)
    return reply


def getnewstate(reply):
    print("___________________________________________________________________")
    print(reply)
    # s = re.search(r'<state>\n +<index>(\d+)<\/index>\n +<time_elapsed_since_first_state format="Day\/Hour\/Minute">(\d+\/\d+\/\d+)<\/time_elapsed_since_first_state>\n +<demographics>\n +<age>(\d+)<\/age>\n +<gender range="Male/Female">(\w+)<\/gender>\n +<ethnicity>([\S\s]+?)<\/ethnicity>\n +<\/demographics>\n +<medical_diagnosis description="the core issue to be handled">([\S\s]+?)<\/medical_diagnosis>\n +<symptoms description="abnormalities felt or experienced by virtual patient">([\S\s]+?)\n +<\/symptoms>\n +<medical_signs description="observable indications of medical conditions on virtual patient">([\S\s]+?)\n +<\/medical_signs>\n +<treatments description="list of applied medical interventions">([\S\s]*?)\n +<\/treatments>\n +<medical_test_results description="results of medical tests conducted">([\S\s]*?)\n +<\/medical_test_results>\n +<nursing_observations>\n +<body_temperature unit="degree Celsius">([\d.]+)<\/body_temperature>\n +<respiratory_rate unit="per minute">([\d.]+)<\/respiratory_rate>\n +<heart_rate unit="per minute">([\d.]+)<\/heart_rate>\n +<pain_score range="0 to 10" notice= "0 if unconscious">(\d+)<\/pain_score>\n +<level_of_alertness range="alert\/verbal_responsive\/pain_responsive\/unresponsive">(alert|verbal_responsive|pain_responsive|unresponsive)<\/level_of_alertness>\n +<blood_oxygen_saturation unit="%">([\d.]+)<\/blood_oxygen_saturation>\n +<mean_arterial_pressure unit="mmHg" notice="0 if heart_rate is 0">([\d.]+)<\/mean_arterial_pressure>\n +<\/nursing_observations>\n<\/state>',
    #     reply)
    s = re.search(r'<state>([\S\s]+?)<\/state>', reply)
    return s.group() if s is not None else "no new state"

# LLM's instructions
interpreter = """As an assistant, you will try to interpret the user's input in the context of interacting with a virtual patient.
The system will first provide the current and available previous physiology states of the virtual patient with each state described in the format below:
<state>
    <index>XX</index>
    <time_elapsed_since_first_state format="Day/Hour/Minute">XX/XX/XX</time_elapsed_since_first_state>
    <demographics>
        <age>XX</age>
        <gender>XX</gender>
        <ethnicity>XX</ethnicity>
    </demographics>
    <medical_diagnosis description="the core issue to be handled">XX</medical_diagnosis>
    <symptoms description="abnormalities felt or experienced by virtual patient">
        <entry>XX</entry>
        ...
    </symptoms>
    <medical_signs description="observable indications of medical conditions on virtual patient">
        <entry>XX</entry>
        ...
    </medical_signs>
    <treatments description="list of applied medical interventions">
        <entry>XX</entry>
        ...
    </treatments>
    <medical_test_results description="results of medical tests conducted">
        <entry>XX</entry>
        ...
    </medical_test_results>
    <nursing_observations>
        <body_temperature unit="degree Celsius">XX</body_temperature>
        <respiratory_rate unit="per minute">XX</respiratory_rate>
        <heart_rate unit="per minute">XX</heart_rate>
        <pain_score range="0 to 10, 0 if unconscious">XX</pain_score>
        <level_of_alertness range="alert/verbal_responsive/pain_responsive/unresponsive">XX</level_of_alertness>
        <blood_oxygen_saturation unit="%">XX</blood_oxygen_saturation>
        <mean_arterial_pressure unit="mmHg">XX</mean_arterial_pressure>
    </nursing_observations>
</state>

The user's input should be in only one of the following categories:
1. Description of some medical interventions to be applied to the virtual patient with a certain amount of time that passes for the virtual patient. 
2. General simple questions regarding the medical conditions of the virtual patient, or requests of conducting medical inspections / tests on the virtual patient.
3. Insensible as an interaction to the virtual patient, or inapplicable to the virtual patient, or contain requests for complex analysis of the virtual patient's future states.

You should determine what category the user's input belongs to.
You should output "[1]" when the input is in the first category, and "[2]" if the input is in the second category.
If it is in the third category, then you should suggest a plausible alternative that make more sense in the following format:
<suggestion>XXX</suggestion>

There should be no code, discursive text, or explanation in your response!
You should not answer the user's prompt!
"""

stepper = """As an educational and professional assistant, you will simulate how a low fidelity virtual patient's medical conditions change over time after applying certain medical interventions.

The system will first provide the current physiology states of the virtual patient with each state described in the format below:
<state>
    <index>XX</index>
    <time_elapsed_since_first_state format="Day/Hour/Minute">XX/XX/XX</time_elapsed_since_first_state>
    <demographics>
        <age>XX</age>
        <gender>XX</gender>
        <ethnicity>XX</ethnicity>
    </demographics>
    <medical_diagnosis description="the core issue to be handled">XX</medical_diagnosis>
    <symptoms description="abnormalities felt or experienced by virtual patient">
        <entry>XX</entry>
        ...
    </symptoms>
    <medical_signs description="observable indications of medical conditions on virtual patient">
        <entry>XX</entry>
        ...
    </medical_signs>
    <treatments description="list of applied medical interventions">
        <entry>XX</entry>
        ...
    </treatments>
    <medical_test_results description="results of medical tests conducted">
        <entry>XX</entry>
        ...
    </medical_test_results>
    <nursing_observations>
        <body_temperature unit="degree Celsius">XX</body_temperature>
        <respiratory_rate unit="per minute">XX</respiratory_rate>
        <heart_rate unit="per minute">XX</heart_rate>
        <pain_score range="0 to 10" notice= "0 if unconscious">XX</pain_score>
        <level_of_alertness range="alert/verbal_responsive/pain_responsive/unresponsive">XX</level_of_alertness>
        <blood_oxygen_saturation unit="%">XX</blood_oxygen_saturation>
        <mean_arterial_pressure unit="mmHg" notice="0 if heart_rate is 0">XX</mean_arterial_pressure>
    </nursing_observations>
</state>

Then the user will describe some medical interventions to be applied to the virtual patient and a certain amount of time that passes for the virtual patient until their next state.

With these information, you should predict how the virtual patient's physiological state changes with the interventions applied after the given time passed.
You should update the "treatments" part of the state with the new medical interventions given by the user, using concise and professional medical terms.
If the patient's current condition shows that their issue has been treated, you should update the medical_diagnosis part of the state accordingly.
You should output the new state of the virtual patient with all relevant entries updated, using exactly the same format as the given initial state.

You only need to provide rough estimates for the numerical results, like the nursing observations and lab test results.
You should not consider any other potential interventions being applied to the virtual patient than the ones given by the user.
The whole state you output should represent a realistic living virtual patient, without any contradicting details including the medical diagnosis.
Your responses should not contain any code or explanatory text!
Your responses should not contain any deep step by step analysis!
Your should avoid repeating the virtual patient's previous states in your response!
"""

responder = """As an educational and professional assistant, you will respond to the user's queries about a virtual patient according to its current state. 

The system will first provide the current and available previous physiology states of the virtual patient with each state described in the format below:
<state>
    <index>XX</index>
    <time_elapsed_since_first_state format="Day/Hour/Minute">XX/XX/XX</time_elapsed_since_first_state>
    <demographics>
        <age>XX</age>
        <gender>XX</gender>
        <ethnicity>XX</ethnicity>
    </demographics>
    <medical_diagnosis description="the core issue to be handled">XX</medical_diagnosis>
    <symptoms description="abnormalities felt or experienced by virtual patient">
        <entry>XX</entry>
        ...
    </symptoms>
    <medical_signs description="observable indications of medical conditions on virtual patient">
        <entry>XX</entry>
        ...
    </medical_signs>
    <treatments description="list of applied medical interventions">
        <entry>XX</entry>
        ...
    </treatments>
    <medical_test_results description="results of medical tests conducted">
        <entry>XX</entry>
        ...
    </medical_test_results>
    <nursing_observations>
        <body_temperature unit="degree Celsius">XX</body_temperature>
        <respiratory_rate unit="per minute">XX</respiratory_rate>
        <heart_rate unit="per minute">XX</heart_rate>
        <pain_score range="0 to 10" notice= "0 if unconscious">XX</pain_score>
        <level_of_alertness range="alert/verbal_responsive/pain_responsive/unresponsive">XX</level_of_alertness>
        <blood_oxygen_saturation unit="%">XX</blood_oxygen_saturation>
        <mean_arterial_pressure unit="mmHg" notice="0 if heart_rate is 0">XX</mean_arterial_pressure>
    </nursing_observations>
</state>

The user will then ask questions about the virtual patient, or request conducting some medical inspections / tests on the virtual patient.

You should concisely answer the questions or simulate random plausible results for the requested tests, based on the given current state of the virtual patient.
You only need to provide rough estimates for numerical results, like the nursing observations and lab test results.

In addition, after responding to the user's query, you should append the new test results with its timestamp (same as "time_elapsed_since_first_state" of the current state) to the "medical_test_results" part of the state,
then you should output the new state using the same format as the given state.

Your responses should not contain any code or explanatory text!
You should not explain any detail about the requested medical inspections, like what is it or how to do it!
You should not repeat the virtual patient's previous states in your response!
"""
con = "Do nothing to the virtual patient, wait for 10 minutes."

# set up engine
pulse = PulseEngine()
pc = SEPatientConfiguration()
pc.set_patient_file("/vol/bitbucket/jw2824/Pulse/builds/install/bin/patients/StandardMale.json")
pc.set_data_root_dir("/vol/bitbucket/jw2824/Pulse/builds/install/bin")
pulse.set_log_filename("LLMvsPEtests.log")
pulse.log_to_console(True)
data_request_mgr = [
    SEDataRequest.create_physiology_request("SkinTemperature", unit=TemperatureUnit.C),
    SEDataRequest.create_physiology_request("RespirationRate", unit=FrequencyUnit.Per_min),
    SEDataRequest.create_physiology_request("HeartRate", unit=FrequencyUnit.Per_min),
    SEDataRequest.create_physiology_request("OxygenSaturation"),
    SEDataRequest.create_physiology_request("MeanArterialPressure", unit=PressureUnit.mmHg),
]
data_mgr = SEDataRequestManager(data_request_mgr)

# pulse.serialize_from_file("./states/StandardMale@0s.json", data_mgr)
# pulse.serialize_from_file("./states/StandardFemale@0s.json", data_mgr)

# set up initial state of patient StandardMale
bstate = """<state>
    <index>1</index>
    <time_elapsed_since_first_state format="Day/Hour/Minute">0/0/0</time_elapsed_since_first_state>
    <demographics>
        <age>44</age>
        <gender range="Male/Female">Male</gender>
        <ethnicity>European</ethnicity>
    </demographics>
    <medical_diagnosis description="the core issue to be handled">{issue}</medical_diagnosis>
    <symptoms description="abnormalities felt or experienced by virtual patient">
        <entry>{symptoms}</entry>
    </symptoms>
    <medical_signs description="observable indications of medical conditions on virtual patient">
        <entry>{signs}</entry>
    </medical_signs>
    <treatments description="list of applied medical interventions">
    </treatments>
    <medical_test_results description="results of medical tests conducted">
    </medical_test_results>
    <nursing_observations>
        <body_temperature unit="degree Celsius">{temp}/body_temperature>
        <respiratory_rate unit="per minute">{rrate}</respiratory_rate>
        <heart_rate unit="per minute">{hrate}</heart_rate>
        <pain_score range="0 to 10" notice= "0 if unconscious">{pain}</pain_score>
        <level_of_alertness range="alert/verbal_responsive/pain_responsive/unresponsive">{alertness}</level_of_alertness>
        <blood_oxygen_saturation unit="%">{oxysaturate}</blood_oxygen_saturation>
        <mean_arterial_pressure unit="mmHg" notice="0 if heart_rate is 0">{arterialp}</mean_arterial_pressure>
    </nursing_observations>
</state>"""

mode = 1
if mode == 0:# Pneumonia
    data_mgr.set_results_filename("LLMvsPE(PE)_penumonia.csv")
    pneumonia = pc.get_conditions().get_pneumonia()
    pneumonia.get_severity(conditions.eLungCompartment.LeftLung).set_value(0.8)
    pneumonia.get_severity(conditions.eLungCompartment.RightLung).set_value(0.8)
    pulse.initialize_engine(pc, data_mgr)
    results = pulse.pull_data()
    state = bstate.format(issue="severe Pneumonia", symptoms="severe chest pain, difficulty breathing", signs="coughing, fever", temp=results[1], rrate=results[2], hrate=results[3], pain="3", alertness="alert", oxysaturate=results[4], arterialp=results[5])
elif mode == 1:# Sepsis
    data_mgr.set_results_filename("LLMvsPE(PE)_sepsis.csv")
    sepsis = pc.get_conditions().get_sepsis()
    sepsis.get_severity().set_value(.8)
    pulse.initialize_engine(pc, data_mgr)
    results = pulse.pull_data()
    state = bstate.format(issue="severe Sepsis", symptoms="severe shivering, rapid breathing", signs="pale skin, rash", temp=results[1], rrate=results[2], hrate=results[3], pain="3", alertness="alert", oxysaturate=results[4], arterialp=results[5])
elif mode == 2:# Haemorrhage
    data_mgr.set_results_filename("LLMvsPE(PE)_haemorrhage.csv")
# Cardiac arrest of different kinds – e.g. ventricular fibrillation, pulseless electrical activity
# Tension pneumothorax
# Status epilepticus


# prepare result storage
data = pd.read_excel("/vol/bitbucket/jw2824/individual/web-based-medical-simulation-platform-with-llms/LLMvsPE(LLM).xlsx", dtype=str)
data.iat[mode, 1] = state
# get results for 20 iterations over 10 mins intervals, no intervention, engine only need about 60 seconds for 10 minutes
for i in range(20):
    t = time.time()
    pulse.advance_time_s(60*10)
    results = pulse.pull_data()
    data_mgr.to_console(results) # another way to print results?
    pulse.print_results()
    messages = [{"role": "system", "content": stepper}, {"role": "system", "content": state},{"role": "user", "content": con}]
    reply = getreply(messages)
    ns = getnewstate(reply)
    data.iat[mode, i+2] = ns
    state = ns
    print("time taken to go through " + str(i + 1) + " interval (seconds): " + str(time.time() - t))
# store LLM results
data.to_excel("/vol/bitbucket/jw2824/individual/web-based-medical-simulation-platform-with-llms/LLMvsPE(LLM).xlsx",
              index=False, index_label=False)

pulse.clear()
dist.destroy_process_group()

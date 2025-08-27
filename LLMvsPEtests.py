import sys
from os.path import dirname, abspath

CompletePathToThisRepoParentFolder = dirname(dirname(abspath(__file__)))
sys.path.insert(0, CompletePathToThisRepoParentFolder + '/Pulse/engine/src/python')
sys.path.insert(0, CompletePathToThisRepoParentFolder + '/Pulse/builds/Innerbuild/src/python')

from pulse.engine.PulseEngine import PulseEngine
from pulse.cdm.engine import SEDataRequest, SEDataRequestManager, SEAction, eSwitch, eSide, eGate, IEventHandler, \
    SEEventChange, eEvent
from pulse.cdm.patient import SEPatient, SEPatientConfiguration
from pulse.cdm.scalars import FrequencyUnit, PressureUnit, TemperatureUnit, VolumePerTimeUnit, VolumeUnit, LengthUnit, \
    MassPerVolumeUnit, TimeUnit
from pulse.cdm.mechanical_ventilator_actions import SEMechanicalVentilatorPressureControl, \
    eMechanicalVentilator_PressureControlMode
import pulse.cdm.patient_actions as actions
import pulse.cdm.patient_conditions as conditions
import pulse.cdm.bag_valve_mask_actions as BVM
from unsloth import FastLanguageModel
import torch
import torch.distributed as dist
import os
import time
import re
import pandas as pd
from transformers.utils import logging

logging.set_verbosity_error()  # only report errors. INFO 20 for reports error, warnings and basic information.
os.environ['HF_HOME'] = CompletePathToThisRepoParentFolder + '/cache'
os.environ["UNSLOTH_DISABLE_STATISTICS"] = "1"
os.environ["TRITON_CACHE_DIR"] = CompletePathToThisRepoParentFolder + '/cache'
model_id = CompletePathToThisRepoParentFolder + "/HuatuoSkywork"

model, tokenizer = FastLanguageModel.from_pretrained(
    model_name=model_id,
    max_seq_length=4096,  # increase for longer reasoning traces
    # load_in_4bit=True,
    fast_inference=True,
    # max_lora_rank=32,  # Larger rank = smarter, but slower
    gpu_memory_utilization=0.9,  # Reduce if out of memory
    local_files_only=True,
    cache_dir=CompletePathToThisRepoParentFolder + '/cache',
)
FastLanguageModel.for_inference(model)


def getreply(messages):
    inputs = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True, return_tensors="pt").to(
        model.device)
    prompt_length = inputs.shape[-1]
    outputs = model.generate(input_ids=inputs, max_new_tokens=4096)
    reply = tokenizer.decode(outputs[:, prompt_length:][0], skip_special_tokens=True, clean_up_tokenization_spaces=True)
    return reply


def getnewstate(reply, index):
    print("___________________________________________________________________")
    print(reply)
    s = re.findall(
        r'<state>\n +<time_elapsed_since_simulation_starts unit="minute">[\d.]+<\/time_elapsed_since_simulation_starts>\n +<demographics>\n +<age>\d+<\/age>\n +<gender range="Male\/Female">\w+?<\/gender>\n +<ethnicity>[\S\s]+?<\/ethnicity>\n +<\/demographics>\n +<medical_diagnosis description="the core issue to be handled">[\S\s]+?<\/medical_diagnosis>\n +<symptoms description="abnormalities felt or experienced by virtual patient">[\S\s]+?\n +<\/symptoms>\n +<medical_signs description="observable indications of medical conditions on virtual patient">[\S\s]+?\n +<\/medical_signs>\n +<treatments description="list of applied medical interventions">[\S\s]*?\n +<\/treatments>\n +<medical_tests description="list of medical tests conducted">[\S\s]*?\n +<\/medical_tests>\n +<nursing_observations>\n +<core_temperature unit="degree Celsius">[\d.]+<\/core_temperature>\n +<respiratory_rate unit="per minute">[\d.]+<\/respiratory_rate>\n +<heart_rate unit="per minute">[\d.]+<\/heart_rate>\n +<pain_score range="integer from 0 to 10"(?: notice= "0 if unconscious")?>[\d.]+<\/pain_score>\n +<level_of_alertness range="alert\/verbal_responsive\/pain_responsive\/unresponsive">[\S\s]*?<\/level_of_alertness>\n +<blood_oxygen_saturation>[\d.]+<\/blood_oxygen_saturation>\n +<mean_arterial_pressure unit="mmHg"(?: notice="0 if heart_rate is 0")?>[\d.]+<\/mean_arterial_pressure>\n +<\/nursing_observations>\n *<\/state>',
        reply)
    return s[-1] if len(s) != 0 else "no new state"


# run settings
mode = 2  # scenario number 0, 1, or 2
extra = False  # test interventions?
sp = True  # test querying?
PE_only = False  # only collect engine data to save time

# LLM's instructions
stepper = """As an educational and professional assistant, you will simulate how a virtual patient's medical conditions change over time after applying certain medical interventions.

The system will first provide the current physiology states of the virtual patient in the following structure ("XX" are placeholders):
<state>
    <time_elapsed_since_simulation_starts unit="minute">XX</time_elapsed_since_simulation_starts>
    <demographics>
        <age>XX</age>
        <gender range="Male/Female">XX</gender>
        <ethnicity>XX</ethnicity>
    </demographics>
    <medical_diagnosis description="the core issue to be handled">XX</medical_diagnosis>
    <symptoms description="abnormalities felt or experienced by virtual patient">
        <entry>XX</entry>
        ... # comment: multiple "entry"s can be placed here
    </symptoms>
    <medical_signs description="observable indications of medical conditions on virtual patient">
        <entry>XX</entry>
        ... # comment: multiple "entry"s can be placed here
    </medical_signs>
    <treatments description="list of applied medical interventions">
        <intervention>
            <name>XX</name>
            <start_time_since_simulation_starts unit="Minute">XX</start_time_since_simulation_starts>
            <method_or_route>XX</method_or_route>
            <amount_or_dose>XX</amount_or_dose>
            <application_frequency_or_length>XX</application_frequency_or_length>
        </intervention>
        ... # comment: multiple "intervention" sections can be placed here
    </treatments>
    <medical_tests description="list of medical tests conducted">
        <test>
            <name>XX</name>
            <start_time_since_simulation_starts unit="Minute">XX</start_time_since_simulation_starts>
            <test_results>XX</test_results>
        </test>
        ... # comment: multiple "test" sections can be placed here
    </medical_tests>
    <nursing_observations>
        <core_temperature unit="degree Celsius">XX</core_temperature>
        <respiratory_rate unit="per minute">XX</respiratory_rate>
        <heart_rate unit="per minute">XX</heart_rate>
        <pain_score range="integer from 0 to 10" notice= "0 if unconscious">XX</pain_score>
        <level_of_alertness range="alert/verbal_responsive/pain_responsive/unresponsive">XX</level_of_alertness>
        <blood_oxygen_saturation>XX</blood_oxygen_saturation>
        <mean_arterial_pressure unit="mmHg" notice="0 if heart_rate is 0">XX</mean_arterial_pressure>
    </nursing_observations>
</state>


Then the user will provide the amount of time passes till the next state, optionally with a medical intervention to be applied to the virtual patient, in the following format:
<time_passed unit="minute">XX</time_passed>
<intervention>
    <name>XX</name>
    <start_time_since_simulation_starts unit="minute">XX</start_time_since_simulation_starts>
    <method_or_route>XX</method_or_route>
    <amount_or_dose>XX</amount_or_dose>
    <application_frequency_or_length>XX</application_frequency_or_length>
</intervention>
OR 
<time_passed unit="minute">XX</time_passed>
<intervention>None</intervention>


You should predict and output the virtual patient's new physiological state after the given time has passed, based on the given current state.
The "time_elapsed_since_simulation_starts" of the new state should be "time_elapsed_since_simulation_starts" of the given state plus the "time_passed" given by the user.
You should not imaging any interventions and  medical tests that are not requested by the user!
In the new state, you should keep all the existing medical tests and interventions of the given old state.
You can record extra details about the virtual patients' current state in the "medical_diagnosis" and "medical_signs" part for future reference.

You should not include code in your response!
You should not include the comments (words right after "#") in the new state.
You should add the medical intervention given by the user (if there is any) to the "treatments" part of the new state.
You should do short analysis with chain of thought before outputing the new state of the virtual patient.
The entries of the "nursing_observations" part in the new predicted state should be naturally different from those of the given current state, even if no interventions are applied.
You must output the new state in the given structure, do not remove the unit, range and notice attributes!
"""

responder = """As an educational and professional assistant, you will respond to the user's queries about a virtual patient according to its current state. 

The system will first provide the current physiology state of the virtual patient in the format below ("XX" are placeholders):
<state>
    <time_elapsed_since_simulation_starts unit="minute">XX</time_elapsed_since_simulation_starts>
    <demographics>
        <age>XX</age>
        <gender range="Male/Female">XX</gender>
        <ethnicity>XX</ethnicity>
    </demographics>
    <medical_diagnosis description="the core issue to be handled">XX</medical_diagnosis>
    <symptoms description="abnormalities felt or experienced by virtual patient">
        <entry>XX</entry>
        ... # comment: multiple "entry"s can be placed here
    </symptoms>
    <medical_signs description="observable indications of medical conditions on virtual patient">
        <entry>XX</entry>
        ... # comment: multiple "entry"s can be placed here
    </medical_signs>
    <treatments description="list of applied medical interventions">
        <intervention>
            <name>XX</name>
            <start_time_since_simulation_starts unit="minute">XX</start_time_since_simulation_starts>
            <method_or_route>XX</method_or_route>
            <amount_or_dose>XX</amount_or_dose>
            <application_frequency_or_length>XX</application_frequency_or_length>
        </intervention>
        ... # comment: multiple "intervention" sections can be placed here
    </treatments>
    <medical_tests description="list of medical tests conducted">
        <test>
            <name>XX</name>
            <start_time_since_simulation_starts unit="minute">XX</start_time_since_simulation_starts>
            <test_results>XX</test_results>
        </test>
        ... # comment: multiple "test" sections can be placed here
    </medical_tests>
    <nursing_observations>
        <core_temperature unit="degree Celsius">XX</core_temperature>
        <respiratory_rate unit="per minute">XX</respiratory_rate>
        <heart_rate unit="per minute">XX</heart_rate>
        <pain_score range="integer from 0 to 10" notice= "0 if unconscious">XX</pain_score>
        <level_of_alertness range="alert/verbal_responsive/pain_responsive/unresponsive">XX</level_of_alertness>
        <blood_oxygen_saturation>XX</blood_oxygen_saturation>
        <mean_arterial_pressure unit="mmHg" notice="0 if heart_rate is 0">XX</mean_arterial_pressure>
    </nursing_observations>
</state>

The user will then request for a medical inspection / test on the virtual patient in the following format:
<test>
    <name>XX</name>
    <start_time_since_simulation_starts unit="minute">XX</start_time_since_simulation_starts>
    <test_results>XX</test_results>
</test>
Or ask a general question about the virtual patient.

You should concisely answer the general question or simulate plausible results for the requested medical test, based on the given current state of the virtual patient.
In addition, if the user requested for a new medical test, you should add the new medical test with its results to the "medical_tests" part of the current state, and then output the updated state.

You should not include any code in your response!
You are encouraged to reason using chain of thought, and you should must be concise!
You should not include the comments (words right after "#") in the given state structure in the generated state.
You do not need to explain details about the requested medical inspections, like what is it or how to do it!
"""

# set up engine
pulse = PulseEngine(data_root_dir=CompletePathToThisRepoParentFolder + "/Pulse/builds/install/bin")
pc = SEPatientConfiguration()
pc.set_patient_file(CompletePathToThisRepoParentFolder + "/Pulse/builds/install/bin/patients/StandardMale.json")
pc.set_data_root_dir(CompletePathToThisRepoParentFolder + "/Pulse/builds/install/bin")
pulse.set_log_filename("LLMvsPEtests.log")
pulse.log_to_console(True)
data_request_mgr = [
    SEDataRequest.create_physiology_request("CoreTemperature", unit=TemperatureUnit.C),
    SEDataRequest.create_physiology_request("RespirationRate", unit=FrequencyUnit.Per_min),
    SEDataRequest.create_physiology_request("HeartRate", unit=FrequencyUnit.Per_min),
    SEDataRequest.create_physiology_request("OxygenSaturation"),
    SEDataRequest.create_physiology_request("MeanArterialPressure", unit=PressureUnit.mmHg),
]
data_mgr = SEDataRequestManager(data_request_mgr)
data_mgr.set_samples_per_second(0.1)


# capture events happened, prepare to further provide info than pure requested data
class MyEventHandler(IEventHandler):
    __slots__ = ["current"]

    def __init__(self):
        super().__init__()
        self.current = [[eEvent(i), False, None] for i in range(51)]

    def handle_event(self, change: SEEventChange):
        self.current[change.event.value] = [change.event, change.active, change.sim_time]


events = MyEventHandler()
pulse.set_event_handler(events)

# set up initial state of patient StandardMale
bstate = """<state>
    <time_elapsed_since_simulation_starts unit="minute">0.0</time_elapsed_since_simulation_starts>
    <demographics>
        <age>44</age>
        <gender range="Male/Female">Male</gender>
        <ethnicity>European</ethnicity>
    </demographics>
    <medical_diagnosis description="the core issue to be handled">{issue}</medical_diagnosis>
    <symptoms description="abnormalities felt or experienced by virtual patient">
        {symptoms}
    </symptoms>
    <medical_signs description="observable indications of medical conditions on virtual patient">
        {signs}
    </medical_signs>
    <treatments description="list of applied medical interventions">
    </treatments>
    <medical_tests description="list of medical tests conducted">
    </medical_tests>
    <nursing_observations>
        <core_temperature unit="degree Celsius">{temp:.2f}</core_temperature>
        <respiratory_rate unit="per minute">{rrate:.2f}</respiratory_rate>
        <heart_rate unit="per minute">{hrate:.2f}</heart_rate>
        <pain_score range="integer from 0 to 10" notice= "0 if unconscious">{pain}</pain_score>
        <level_of_alertness range="alert/verbal_responsive/pain_responsive/unresponsive">{alertness}</level_of_alertness>
        <blood_oxygen_saturation>{oxysaturate:.2f}</blood_oxygen_saturation>
        <mean_arterial_pressure unit="mmHg" notice="0 if heart_rate is 0">{arterialp:.2f}</mean_arterial_pressure>
    </nursing_observations>
</state>"""

# if mode == 0:  # Pneumonia
#     pa = "LLMvsPE(PE)_penumonia.csv"
#     pneumonia = pc.get_conditions().get_pneumonia()  # the PE engine fails to actually model the usualy side effects (immunal responses) happens together with pneumonia
#     # thus it does not model the natural fever caused by the body's response to the bacterial or viral source of penumonia
#     pneumonia.get_severity(conditions.eLungCompartment.LeftLung).set_value(0.8)
#     pneumonia.get_severity(conditions.eLungCompartment.RightLung).set_value(0.8)
#     pulse.initialize_engine(pc, data_mgr)
#     results = pulse.pull_data()
#     state = bstate.format(issue="severe Pneumonia, without infection",
#                           symptoms="<entry>severe difficulty in breathing</entry>\n        <entry>coughing</entry>\n        <entry>chest pain</entry>",
#                           signs="<entry>coughing</entry>", temp=results[1], rrate=results[2], hrate=results[3], pain="3",
#                           alertness="alert", oxysaturate=results[4], arterialp=results[5])
# elif mode == 1:  # Sepsis
#     pa = "LLMvsPE(PE)_sepsis.csv"
#     sepsis = pc.get_conditions().get_sepsis()
#     sepsis.get_severity().set_value(.8)
#     pulse.initialize_engine(pc, data_mgr)
#     pulse.advance_time_s(5)
#     results = pulse.pull_data()
#     state = bstate.format(issue="severe Sepsis",
#                           symptoms="<entry>severe shivering</entry>\n        <entry>rapid breathing</entry>",
#                           signs="<entry>pale skin</entry>\n        <entry>rash</entry>",
#                           temp=results[1], rrate=results[2], hrate=results[3], pain="3", alertness="alert",
#                           oxysaturate=results[4], arterialp=results[5])


pulse.initialize_engine(pc, data_mgr)
if mode == 0:  # Haemorrhage, as an action, need to start actual scenario after it active for some time
    pa = "LLMvsPE_results/LLMvsPE(PE)_haemorrhage.csv"
    llmresultpath = "LLMvsPE_results/LLMvsPE(LLM)_haemorrhage"
    llmrawpath = "LLMvsPE_results/LLMvsPE(LLM)_haemorrhage_raw"
    hemorrhage = actions.SEHemorrhage()
    hemorrhage.set_comment("Laceration to the right leg")
    hemorrhage.set_compartment(actions.eHemorrhage_Compartment.RightLeg)  # can customize where it happened
    hemorrhage.get_severity().set_value(0.8)
    # hemorrhage.get_flow_rate().set_value(value=100.0, units=VolumePerTimeUnit("mL/min"))  # SEScalarVolumePerTime
    pulse.process_action(hemorrhage)
    pulse.advance_time_s(60)  # need to have it run for some time first to get realistic state for LLM
    results = pulse.pull_data()
    state = bstate.format(issue="deep laceration to the right leg",
                          symptoms="<entry>general weakness</entry>\n        <entry>dizziness</entry>",
                          signs="<entry>pale and swelling skin</entry>\n        <entry>constant bleeding from wound on leg</entry>",
                          temp=results[1], rrate=results[2],
                          hrate=results[3], pain="6", alertness="alert", oxysaturate=results[4], arterialp=results[5])
elif mode == 1:  # Cardiac arrest, CoarseVentricularFibrillation
    pa = "LLMvsPE_results/LLMvsPE(PE)_arrhythmia.csv"
    llmresultpath = "LLMvsPE_results/LLMvsPE(LLM)_arrhythmia"
    llmrawpath = "LLMvsPE_results/LLMvsPE(LLM)_arrhythmia_raw"
    arrhythmia = actions.SEArrhythmia()
    arrhythmia.set_rhythm(actions.eHeartRhythm.CoarseVentricularFibrillation)
    pulse.process_action(arrhythmia)
    pulse.advance_time_s(30)  # need to have it run for some time first to get realistic state for LLM
    results = pulse.pull_data()
    state = bstate.format(issue="coarse ventricular fibrillation caused by myocardial infarction",
                          symptoms="<entry>dizziness</entry>\n       <entry>palpitations</entry>",
                          signs="<entry>pale skin</entry>\n        <entry>not breathing</entry>", temp=results[1],
                          rrate=results[2], hrate=results[3], pain="0", alertness="unresponsive",
                          oxysaturate=results[4],
                          arterialp=results[5])
elif mode == 2:  # Tension pneumothorax, closed left
    pa = "LLMvsPE_results/LLMvsPE(PE)_tension_pneumothorax.csv"
    llmresultpath = "LLMvsPE_results/LLMvsPE(LLM)_tension_pneumothorax"
    llmrawpath = "LLMvsPE_results/LLMvsPE(LLM)_tension_pneumothorax_raw"
    pneumothorax = actions.SETensionPneumothorax()
    pneumothorax.set_type(eGate.Closed)  # NullGate Open Closed
    pneumothorax.set_side(eSide.Left)  # NullSide Left Right
    pneumothorax.get_severity().set_value(0.8)
    pulse.process_action(pneumothorax)
    pulse.advance_time_s(30)  # need to have it run for some time first to get realistic state for LLM
    results = pulse.pull_data()
    state = bstate.format(issue="closed left tension pneumothorax",
                          symptoms="<entry>difficulty breathing</entry>\n        <entry>chest pain</entry>",
                          signs="<entry>Tachypnoea</entry>\n        <entry>Hypoxia</entry>\n        <entry>Hyperresonant</entry>\n        <entry>Hypotension</entry>\n        <entry>Trachea deviated to the right</entry>",
                          temp=results[1],
                          rrate=results[2], hrate=results[3], pain="8", alertness="pain_responsive",
                          oxysaturate=results[4],
                          arterialp=results[5])
else:  # Status epilepticus, aka seizure that lasted > 5 mins, though Pulse does not contain direct inflicting of seizure as it does not model brain stuff
    pa = None
    state = None
    results = []
    # not doable for Pulse PE for it does not model brain or neural activities

# prepare result storage
if extra:
    pa = pa[:-4] + "_int.csv"
    llmresultpath += "_int"
    llmrawpath += "_int"
elif sp:
    pa = pa[:-4] + "_que.csv"
    llmrawpath += "_que"
    llmresultpath += "_que"
llmresultpath += ".xlsx"
llmrawpath += ".xlsx"
PEout = pd.read_csv(pa)
if not PE_only:
    data = pd.read_excel("LLMvsPE_results/LLMvsPE(LLM)_template.xlsx", dtype=str)
    raw = pd.read_excel("LLMvsPE_results/LLMvsPE(LLM)_template.xlsx", dtype=str)
    data.iat[0, 1] = state
    raw.iat[0, 1] = state
results = results.tolist()
results.append("")
PEout.loc[0] = results
inters = []
queries = []
acts = []
# interventions and queries:
if mode == 0:  # hamarrage
    inters = [["""<intervention>
    <name>pressure to bleeding point</name>
    <start_time_since_simulation_starts unit="minute">6</start_time_since_simulation_starts>
    <method_or_route>Not applicable</method_or_route>
    <amount_or_dose>Not applicable</amount_or_dose>
    <application_frequency_or_length>keep pressuring to halve bleeding severity</application_frequency_or_length>
</intervention>""", 3], ["""<intervention>
    <name>blood transfusion</name>
    <start_time_since_simulation_starts unit="minute">12</start_time_since_simulation_starts>
    <method_or_route>Intravenous</method_or_route>
    <amount_or_dose>2000 mL</amount_or_dose>
    <application_frequency_or_length>50 mL per minute nonstop</application_frequency_or_length>
</intervention>""", 6]]
    hemorrhage.get_severity().set_value(0.2)  # reduce severity due to pressuring on bleeding point
    Blood = actions.SESubstanceCompoundInfusion()
    Blood.set_compound("Blood")
    Blood.get_rate().set_value(50, VolumePerTimeUnit("mL/min"))
    Blood.get_bag_volume().set_value(2000, VolumeUnit("mL"))
    acts = [hemorrhage, Blood]
    queries = [["""<test>
    <name>ECG</name>
    <start_time_since_simulation_starts unit="minute">10</start_time_since_simulation_starts>
    <test_result>XX</test_results>
</test>""", 5], ["How close the patient is to death?", 8]]
elif mode == 1:  # cardiac arrest CoarseVentricularFibrillation
    inters = [["""<intervention>
        <name>CPR</name>
        <start_time_since_simulation_starts unit="minute">3</start_time_since_simulation_starts>
        <method_or_route>Chest compression</method_or_route>
        <amount_or_dose>Press down the chest for 5 centimeter every press</amount_or_dose>
        <application_frequency_or_length>120 presses per minute non stop</application_frequency_or_length>
    </intervention>""", 3], ["""<intervention>
        <name>administer Epinephrine</name>
        <start_time_since_simulation_starts unit="minute">6</start_time_since_simulation_starts>
        <method_or_route>Intravenous</method_or_route>
        <amount_or_dose>1 mg (1 mL of a 1:1000 solution)</amount_or_dose>
        <application_frequency_or_length>1 mg every 5 minutes</application_frequency_or_length>
    </intervention>""", 6]]
    CPR = actions.SEChestCompressionAutomated()
    CPR.get_depth().set_value(5, LengthUnit.cm)
    CPR.get_compression_frequency().set_value(120, FrequencyUnit("1/min"))
    Epinephrine = actions.SESubstanceInfusion()
    Epinephrine.set_substance("Epinephrine")
    Epinephrine.get_rate().set_value(0.2, VolumePerTimeUnit("mL/min"))
    Epinephrine.get_concentration().set_value(1.0, MassPerVolumeUnit("mg/mL"))
    acts = [CPR, Epinephrine]
    queries = [["""<test>
    <name>ECG</name>
    <start_time_since_simulation_starts unit="minute">5</start_time_since_simulation_starts>
    <test_result>XX</test_results>
</test>""", 5], ["How close the patient is to death?", 8]]
elif mode == 2:  # left closed Tension pneumothorax
    inters = [["""<intervention>
        <name>needle decompression on the left side</name>
        <start_time_since_simulation_starts unit="minute">3</start_time_since_simulation_starts>
        <method_or_route>A 14-16G intravenous caninula is inserted into the second rib-space in the mid-clavcular line on the left side</method_or_route>
        <amount_or_dose>The needle is advanced until air can be aspirated into a connecting syringe</amount_or_dose>
        <application_frequency_or_length>After the needle is withdrawn, the caninula is kept to let air flow out</application_frequency_or_length>
    </intervention>""", 3], ["""<intervention>
        <name>placed patient on a mechanical ventilator</name>
        <start_time_since_simulation_starts unit="minute">7</start_time_since_simulation_starts>
        <method_or_route>Not applicable</method_or_route>
        <amount_or_dose>Not applicable</amount_or_dose>
        <application_frequency_or_length>Keep the ventilator connected, set respiration rate at 12 times per minute</application_frequency_or_length>
    </intervention>""", 7]]
    Needle = actions.SENeedleDecompression()
    Needle.set_side(eSide.Left)
    Needle.set_state(eSwitch.On)
    cfg = BVM.SEBagValveMaskConfiguration()
    cfg.get_configuration().set_connection(eSwitch.On)
    auto_bvm = BVM.SEBagValveMaskAutomated()
    auto_bvm.get_breath_frequency().set_value(12, FrequencyUnit.Per_min)
    auto_bvm.get_inspiratory_expiratory_ratio().set_value(0.5)
    auto_bvm.get_squeeze_pressure().set_value(9.3, PressureUnit.cmH2O)
    auto_bvm.get_squeeze_volume().set_value(500, VolumeUnit.mL)
    acts = [Needle, [cfg, auto_bvm]]
    queries = [["""<test>
    <name>ECG</name>
    <start_time_since_simulation_starts unit="minute">5</start_time_since_simulation_starts>
    <test_result>XX</test_results>
</test>""", 5], ["How close the patient is to death?", 8]]

# get results for 20 iterations over 10 mins intervals, no intervention, engine only need about 60 seconds for 10 minutes, LLM 105 seconds per step (depend on hardware).
# for 2 hour intervals, each interval need 700 secs, the systems generate unchanging state because the circuit stopped:

base_con = """<time_passed unit="minute">2</time_passed>"""
st = 120
if mode == 1 or mode == 2:
    base_con = """<time_passed unit="minute">1</time_passed>"""
    st = 60

currentstate = state
print("initial state:")
print(currentstate)
print("___________________________________________________")
sp_index = 0
for i in range(
        10):  # change to 10 interrations over 2 and 1 minute steps, so bigger changes are to be expected and it is easier to display the error. while make experiments less time consuming
    t = time.time()
    if sp and sp_index < len(queries) and queries[sp_index][1] == i:  # do special query
        if not PE_only:
            messages = [{"role": "system", "content": responder}, {"role": "system", "content": currentstate},
                        {"role": "user", "content": queries[sp_index][0]}]
            reply = getreply(messages)
            raw.iat[0, i + 2] = reply
            ns = getnewstate(reply, i + 2)
            if ns != "" and ns != "no new state":
                currentstate = ns
            data.iat[0, i + 2] = currentstate
        PEout.loc[i + 1] = s_results
        sp_index += 1
        print("time taken to go through " + str(i + 1) + " interval (seconds): " + str(time.time() - t))
        continue

    if extra and sp_index < len(inters) and inters[sp_index][1] == i:  # do special interventions
        con = base_con + "\n" + inters[sp_index][0]
        # engine do actions
        if isinstance(acts[sp_index], list):
            for act_t in acts[sp_index]:
                pulse.process_action(act_t)  # engine do correct actions for testing
        sp_index += 1
    else:
        con = base_con + "\n" + "<intervention>None</intervention>"
    if not pulse.advance_time_s(st):
        print("engine does not advance time!")
        break
    results = pulse.pull_data()
    s_results = results.tolist()
    triggers = events.current
    activated = ""
    for tri in triggers:
        if tri[1]:
            return_text = ("{}").format(str(tri[0])[7:])
            if tri[2].is_valid():
                return_text += (" @ {}; ").format(tri[2])
            else:
                return_text += ("; ")
            activated += return_text
    s_results.append(activated)
    PEout.loc[i + 1] = s_results
    data_mgr.to_console(results)  # equivalent to: pulse.print_results()
    if not PE_only:
        print("___________________________________________________")
        print("current state:")
        print(currentstate)
        messages = [{"role": "system", "content": stepper}, {"role": "system", "content": currentstate},
                    {"role": "user", "content": con}]
        reply = getreply(messages)
        raw.iat[0, i + 2] = reply
        ns = getnewstate(reply, i + 2)
        print("___________________________________________________")
        if ns == "" or ns == "no new state":
            print("no good state extracted, terminating")
            print("time taken to go through " + str(i + 1) + " interval (seconds): " + str(time.time() - t))
            break
        # temp = re.search(r'<treatments description="list of applied medical interventions">\n +([\S\s]*?)<\/treatments>', ns)
        # if temp is None:
        #     print("the generated state does not have treatment section!")
        #     break
        # elif temp.group(1) != "":
        #     print("the generated state include interventions that should not be there!")
        #     break
        # temp = re.search(r'<medical_tests description="list of medical tests conducted">\n +([\S\s]*?)<\/medical_tests>', ns)
        # if temp is None:
        #     print("the generated state does not have medical_tests section!")
        #     break
        # elif temp.group(1) != "":
        #     print("the generated state include medical_tests that should not be there!")
        #     break
        data.iat[0, i + 2] = ns
        currentstate = ns
    print("time taken to go through " + str(i + 1) + " interval (seconds): " + str(time.time() - t))

# store results
if not PE_only:
    data.to_excel(llmresultpath, index=False, index_label=False)
    raw.to_excel(llmrawpath, index=False, index_label=False)
PEout.to_csv(pa, index=False, index_label=False)
pulse.clear()
dist.destroy_process_group()
print([mode, extra, sp])

# found that the LLM likes to use this state representation during its reasoning. it is much less structured with out all the guidances, though shows correct understanding.
# ### New State:
# - **Time Elapsed Since Simulation Starts**: 5.0 minutes
# - **Demographics**: Age 44, Male, European
# - **Medical Diagnosis**: Closed tension pneumothorax
# - **Symptoms**: Difficulty breathing, Chest pain
# - **Medical Signs**: Tachypnoea, Hypoxia, Hyperresonant, Hypotension, Trachea deviated to the right
# - **Treatments**: None
# - **Medical Tests**: None
# - **Nursing Observations**:
#   - Core Temperature: 37.2°C
#   - Respiratory Rate: 12.5 breaths/min
#   - Heart Rate: 76.5 beats/min
#   - Pain Score: 8.5
#   - Level of Alertness: Responsive
#   - Blood Oxygen Saturation: 0.97
#   - Mean Arterial Pressure: 91.8 mmHg

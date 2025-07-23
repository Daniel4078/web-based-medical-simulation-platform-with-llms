import sys

sys.path.insert(0, '/vol/bitbucket/jw2824/Pulse/engine/src/python')
sys.path.insert(0, '/vol/bitbucket/jw2824/Pulse/builds/Innerbuild/src/python')

from pulse.engine.PulseEngine import PulseEngine
from pulse.cdm.engine import SEDataRequest, SEDataRequestManager, SEAction, eSwitch, eSide, eGate, IEventHandler, \
    SEEventChange, eEvent
from pulse.cdm.patient import SEPatient, SEPatientConfiguration
from pulse.cdm.scalars import FrequencyUnit, PressureUnit, TemperatureUnit, VolumePerTimeUnit, VolumeUnit, LengthUnit, \
    MassPerVolumeUnit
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

logging.set_verbosity_error()  # only report errors. INFO 20 for reports error, warnings and basic information.
os.environ['HF_HOME'] = '/vol/bitbucket/jw2824/cache'
os.environ["UNSLOTH_DISABLE_STATISTICS"] = "1"
os.environ["TRITON_CACHE_DIR"] = '/vol/bitbucket/jw2824/cache'
model_id = "/vol/bitbucket/jw2824/individual/HuatuoSkywork"

model, tokenizer = FastLanguageModel.from_pretrained(
    model_name=model_id,
    max_seq_length=4096,  # increase for longer reasoning traces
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
    outputs = model.generate(input_ids=inputs, max_new_tokens=4096)
    reply = tokenizer.decode(outputs[:, prompt_length:][0], skip_special_tokens=True, clean_up_tokenization_spaces=True)
    return reply


def getnewstate(reply, index):
    print("___________________________________________________________________")
    print(reply)
    s = re.findall(r'<state>\n +<index>0?' + str(
        index) + r'<\/index>\n +<time_elapsed_since_first_state unit="Minute">[\d.]+<\/time_elapsed_since_first_state>\n +<demographics>\n +<age>\d+<\/age>\n +<gender range="Male\/Female">\w+<\/gender>\n +<ethnicity>[\S\s]+?<\/ethnicity>\n +<\/demographics>\n +<medical_diagnosis description="the core issue to be handled">[\S\s]+?<\/medical_diagnosis>\n +<symptoms description="abnormalities felt or experienced by virtual patient">[\S\s]+?\n +<\/symptoms>\n +<medical_signs description="observable indications of medical conditions on virtual patient">[\S\s]+?\n +<\/medical_signs>\n +<treatments description="list of applied medical interventions">[\S\s]*?\n +<\/treatments>\n +<medical_tests description="list of medical tests conducted">[\S\s]*?\n +<\/medical_tests>\n +<nursing_observations>\n +<core_temperature unit="degree Celsius">[\d.]+<\/core_temperature>\n +<respiratory_rate unit="per minute">[\d.]+<\/respiratory_rate>\n +<heart_rate unit="per minute">[\d.]+<\/heart_rate>\n +<pain_score range="integers from 0 to 10" notice= "0 if unconscious">[\d.]+<\/pain_score>\n +<level_of_alertness range="alert\/verbal_responsive\/pain_responsive\/unresponsive">[\S\s]*?<\/level_of_alertness>\n +<blood_oxygen_saturation unit="%">[\d.]+<\/blood_oxygen_saturation>\n +<mean_arterial_pressure unit="mmHg" notice="0 if heart_rate is 0">[\d.]+<\/mean_arterial_pressure>\n +<\/nursing_observations>\n<\/state>',
                   reply)
    return s[-1] if len(s) != 0 else "no new state"


# LLM's instructions
stepper = """As an educational and professional assistant, you will simulate how a virtual patient's medical conditions change over time after applying certain medical interventions.

The system will first provide the current physiology state of the virtual patient in the following structure ("X" are placeholders):
<state>
    <index>XX</index>
    <time_elapsed_since_first_state unit="Minute">XX</time_elapsed_since_first_state>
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
            <start_time_since_first_state unit="Minute">XX</start_time_since_first_state>
            <method_or_route>XX</method_or_route>
            <amount_or_dose>XX</amount_or_dose>
            <application_frequency_or_length>XX</application_frequency_or_length>
        </intervention>
        ... # comment: multiple "intervention" sections can be placed here
    </treatments>
    <medical_tests description="list of medical tests conducted">
        <test>
            <name>XX</name>
            <start_time_since_first_state unit="Minute">XX</start_time_since_first_state>
            <test_results>XX</test_results>
        </test>
        ... # comment: multiple "test" sections can be placed here
    </medical_tests>
    <nursing_observations>
        <core_temperature unit="degree Celsius">XX</core_temperature>
        <respiratory_rate unit="per minute">XX</respiratory_rate>
        <heart_rate unit="per minute">XX</heart_rate>
        <pain_score range="integers from 0 to 10" notice= "0 if unconscious">XX</pain_score>
        <level_of_alertness range="alert/verbal_responsive/pain_responsive/unresponsive">XX</level_of_alertness>
        <blood_oxygen_saturation unit="%">XX</blood_oxygen_saturation>
        <mean_arterial_pressure unit="mmHg" notice="0 if heart_rate is 0">XX</mean_arterial_pressure>
    </nursing_observations>
</state>


Then the user will provide the amount of time passes till the next state, optionally with a medical intervention to be applied to the virtual patient, in the following format:
<time_passed unit="Minute">XX</time_passed>
<intervention>
    <name>XX</name>
    <start_time_since_first_state unit="Minute">XX</start_time_since_first_state>
    <method_or_route>XX</method_or_route>
    <amount_or_dose>XX</amount_or_dose>
    <application_frequency_or_length>XX</application_frequency_or_length>
</intervention>
OR 
<time_passed unit="Minute">XX</time_passed>
<intervention>None</intervention>


You should predict the virtual patient's new physiological state after the given time has passed.
You should update the "index" and "time_elapsed_since_first_state" part of the new state correctly so it is different from the given current state.
Note, the unit of time in both the "time_elapsed_since_first_state" and "time_passed" in the given state and user's input are minutes!
You should not imaging any interventions, treatments or medical tests that are not included in the current state!
You should not consider any interventions, treatments or medical tests that are not requested by the user!
You should output the new state using the given structure, only editing and filling in places marked with the placeholder "X".
You should not include the comments (words right after "#") in the given state structure in the generated state.
You should not update the "demographics" part of the virtual patient's state.
You should add the medical intervention given by the user (if there is any) to the "treatments" part of the new state.

All entries in the "nursing_observations" part of the new state should have significant difference from the previous state's entries even if no intervention is applied, as that is more natural and realistic!
You can record extra details about the virtual patients' current state in the "medical_diagnosis" and "medical_signs" part for future reference.
You should refer to "time_elapsed_since_first_state" when updating the state, as some changes (like sudden blood pressure drop after losing too much blood over time) will happen after some hidden thresholds are crossed.
Your responses should not contain any code.
You should ensure the new state does not include any new interventions, treatments, or medical tests that are not requested by the user!
"""

responder = """As an educational and professional assistant, you will respond to the user's queries about a virtual patient according to its current state. 

The system will first provide the current physiology state of the virtual patient in the format below ("X" are placeholders):
<state>
    <index>XX</index>
    <time_elapsed_since_first_state unit="Minute">XX</time_elapsed_since_first_state>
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
            <start_time_since_first_state unit="Minute">XX</start_time_since_first_state>
            <method_or_route>XX</method_or_route>
            <amount_or_dose>XX</amount_or_dose>
            <application_frequency_or_length>XX</application_frequency_or_length>
        </intervention>
        ... # comment: multiple "intervention" sections can be placed here
    </treatments>
    <medical_tests description="list of medical tests conducted">
        <test>
            <name>XX</name>
            <start_time_since_first_state unit="Minute">XX</start_time_since_first_state>
            <test_results>XX</test_results>
        </test>
        ... # comment: multiple "test" sections can be placed here
    </medical_tests>
    <nursing_observations>
        <core_temperature unit="degree Celsius">XX</core_temperature>
        <respiratory_rate unit="per minute">XX</respiratory_rate>
        <heart_rate unit="per minute">XX</heart_rate>
        <pain_score range="integers from 0 to 10" notice= "0 if unconscious">XX</pain_score>
        <level_of_alertness range="alert/verbal_responsive/pain_responsive/unresponsive">XX</level_of_alertness>
        <blood_oxygen_saturation unit="%">XX</blood_oxygen_saturation>
        <mean_arterial_pressure unit="mmHg" notice="0 if heart_rate is 0">XX</mean_arterial_pressure>
    </nursing_observations>
</state>

The user will then request for a medical inspection / test on the virtual patient in the following format:
<test>
    <name>XX</name>
    <start_time_since_first_state unit="Minute">XX</start_time_since_first_state>
    <test_results>XX</test_results>
</test>

You should concisely answer the questions or simulate plausible results for the requested tests, based on the given current state of the virtual patient.
You only need to provide rough estimates for numerical results, like the nursing observations and lab test results.

In addition, after responding to the user's query, you should add the new test results to the "medical_tests" part of the state,
then you should output the new state using the same format as the given state, with all the placeholder "X" replaced.

Your responses should not contain any code!
You should not include the comments (words right after "#") in the given state structure in the generated state.
You do not need to explain details about the requested medical inspections, like what is it or how to do it!
"""

# set up engine
pulse = PulseEngine(data_root_dir="/vol/bitbucket/jw2824/Pulse/builds/install/bin")
pc = SEPatientConfiguration()
pc.set_patient_file("/vol/bitbucket/jw2824/Pulse/builds/install/bin/patients/StandardMale.json")
pc.set_data_root_dir("/vol/bitbucket/jw2824/Pulse/builds/install/bin")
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


# pulse.serialize_from_file("./states/StandardMale@0s.json", data_mgr)
# pulse.serialize_from_file("./states/StandardFemale@0s.json", data_mgr)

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
    <index>1</index>
    <time_elapsed_since_first_state unit="Minute">0.0</time_elapsed_since_first_state>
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
        <pain_score range="integers from 0 to 10" notice= "0 if unconscious">{pain}</pain_score>
        <level_of_alertness range="alert/verbal_responsive/pain_responsive/unresponsive">{alertness}</level_of_alertness>
        <blood_oxygen_saturation unit="%">{oxysaturate:.2f}</blood_oxygen_saturation>
        <mean_arterial_pressure unit="mmHg" notice="0 if heart_rate is 0">{arterialp:.2f}</mean_arterial_pressure>
    </nursing_observations>
</state>"""

mode = 1
if mode == 0:  # Pneumonia
    pa = "LLMvsPE(PE)_penumonia.csv"
    pneumonia = pc.get_conditions().get_pneumonia()  # the PE engine fails to actually model the usualy side effects (immunal responses) happens together with pneumonia
    # thus it does not model the natural fever caused by the body's response to the bacterial or viral source of penumonia
    pneumonia.get_severity(conditions.eLungCompartment.LeftLung).set_value(0.8)
    pneumonia.get_severity(conditions.eLungCompartment.RightLung).set_value(0.8)
    pulse.initialize_engine(pc, data_mgr)
    results = pulse.pull_data()
    state = bstate.format(issue="severe Pneumonia, without infection",
                          symptoms="<entry>severe difficulty in breathing</entry>\n        <entry>coughing</entry>\n        <entry>chest pain</entry>",
                          signs="coughing", temp=results[1], rrate=results[2], hrate=results[3], pain="3",
                          alertness="alert", oxysaturate=results[4], arterialp=results[5])
elif mode == 1:  # Sepsis
    pa = "LLMvsPE(PE)_sepsis.csv"
    sepsis = pc.get_conditions().get_sepsis()
    sepsis.get_severity().set_value(.8)
    pulse.initialize_engine(pc, data_mgr)
    pulse.advance_time_s(5)
    results = pulse.pull_data()
    state = bstate.format(issue="severe Sepsis",
                          symptoms="<entry>severe shivering</entry>\n        <entry>rapid breathing</entry>",
                          signs="<entry>pale skin</entry>\n        <entry>rash</entry>",
                          temp=results[1], rrate=results[2], hrate=results[3], pain="3", alertness="alert",
                          oxysaturate=results[4], arterialp=results[5])
elif mode == 2:  # Haemorrhage, as an action, need to start actual scenario after it active for some time
    pa = "LLMvsPE(PE)_haemorrhage.csv"
    pulse.initialize_engine(pc, data_mgr)
    hemorrhage = actions.SEHemorrhage()
    hemorrhage.set_comment("Laceration to the right leg")
    hemorrhage.set_compartment(actions.eHemorrhage_Compartment.RightLeg)  # can customize where it happened
    hemorrhage.get_severity().set_value(0.8)
    # hemorrhage.get_flow_rate().set_value(value=100.0, units=VolumePerTimeUnit("mL/min"))  # SEScalarVolumePerTime
    pulse.process_action(hemorrhage)
    pulse.advance_time_s(2 * 60)  # need to have it run for some time first to get realistic state for LLM
    results = pulse.pull_data()
    # manually make sure the symptoms, signs, alert level, and pain scores are correct!
    state = bstate.format(issue="deep laceration to the right leg",
                          symptoms="<entry>general weakness</entry>\n        <entry>dizziness</entry>",
                          signs="<entry>pale and swelling skin</entry>\n        <entry>constant bleeding from wound on leg</entry>",
                          temp=results[1], rrate=results[2],
                          hrate=results[3], pain="6", alertness="alert", oxysaturate=results[4], arterialp=results[5])
elif mode == 3:  # Cardiac arrest of different kinds – e.g. ventricular fibrillation, pulseless electrical activity
    pa = "LLMvsPE(PE)_arrhythmia.csv"
    pulse.initialize_engine(pc, data_mgr)
    # check these scenario files for examples
    # Cardiac Arrest to Normal Sinus
    # acls / AsystoleToNormalSinus.json = ScenarioTest
    # acls / CoarseVentricularFibrillationToNormalSinus.json = ScenarioTest
    # acls / FineVentricularFibrillationToNormalSinus.json = ScenarioTest
    # acls / PulselessVentricularTachycardiaToNormalSinus.json = ScenarioTest
    # acls / SinusPulselessElectricalActivityToNormalSinus.json = ScenarioTest
    # Cardiac Arrest to a Non Normal Sinus Beating Rhythm
    # acls / AsystoleToSinusBradycardia.json = ScenarioTest
    # acls / AsystoleToSinusTachycardia.json = ScenarioTest
    # acls / AsystoleToStableVentricularTachycardia.json = ScenarioTest
    # acls / AsystoleToUnstableVentricularTachycardia.json = ScenarioTest
    arrhythmia = actions.SEArrhythmia()
    arrhythmia.set_rhythm(actions.eHeartRhythm.CoarseVentricularFibrillation)
    #     NormalSinus = 0
    #     SinusBradycardia = 1
    #     SinusTachycardia = 2
    #     SinusPulselessElectricalActivity = 3
    #     Asystole = 4
    #     CoarseVentricularFibrillation = 5
    #     FineVentricularFibrillation = 6
    #     PulselessVentricularTachycardia = 7
    #     StableVentricularTachycardia = 8
    #     UnstableVentricularTachycardia = 9
    pulse.process_action(arrhythmia)
    pulse.advance_time_s(2 * 60)  # need to have it run for some time first to get realistic state for LLM
    results = pulse.pull_data()
    # manually make sure the symptoms, signs, alert level, and pain scores are correct!
    state = bstate.format(issue="coarse ventricular fibrillation caused by myocardial infarction",
                          symptoms="<entry>dizziness</entry>\n       <entry>palpitations</entry>",
                          signs="<entry>pale skin</entry>\n        <entry>not breathing<\entry>", temp=results[1],
                          rrate=results[2], hrate=results[3], pain="0", alertness="unresponsive",
                          oxysaturate=results[4],
                          arterialp=results[5])
elif mode == 4:  # Tension pneumothorax
    pa = "LLMvsPE(PE)_tension_pneumothorax.csv"
    pulse.initialize_engine(pc, data_mgr)
    pneumothorax = actions.SETensionPneumothorax()
    pneumothorax.set_type(eGate.Closed)  # NullGate Open Closed
    pneumothorax.set_side(eSide.Left)  # NullSide Left Right
    pneumothorax.get_severity().set_value(0.8)
    pulse.process_action(pneumothorax)
    pulse.advance_time_s(2 * 60)  # need to have it run for some time first to get realistic state for LLM
    results = pulse.pull_data()
    # manually make sure the symptoms, signs, alert level, and pain scores are correct!
    state = bstate.format(issue="closed tension pneumothorax",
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

extra = False  # test interventions?
# prepare result storage
if extra:
    pa = pa[:-4] + "_int.csv"
    id = mode + 3
else:
    id = mode
PEout = pd.read_csv(pa)
data = pd.read_excel("LLMvsPE(LLM).xlsx", dtype=str)
data.iat[id, 1] = state
results = results.tolist()
results.append("")
PEout.loc[0] = results
inters = []
queries = []
acts = []
# interventions:
if mode == 2:  # hamarrage
    inters = [["""<intervention>
    <name>pressure to bleeding point</name>
    <start_time_since_first_state unit="Minute">10</start_time_since_first_state>
    <method_or_route>Not applicable</method_or_route>
    <amount_or_dose>Not applicable</amount_or_dose>
    <application_frequency_or_length>keep pressuring till bleeding stops</application_frequency_or_length>
</intervention>""", 11], ["""<intervention>
    <name>blood transfusion</name>
    <start_time_since_first_state unit="Minute">12</start_time_since_first_state>
    <method_or_route>Intravenous</method_or_route>
    <amount_or_dose>2000 mL</amount_or_dose>
    <application_frequency_or_length>2 mL per minute</application_frequency_or_length>
</intervention>""", 13]]
    hemorrhage.get_severity().set_value(0.4)  # reduce severity due to pressuring on bleeding point
    Blood = actions.SESubstanceCompoundInfusion()
    Blood.set_compound("Blood")
    Blood.get_rate().set_value(2, VolumePerTimeUnit("mL/min"))
    Blood.get_bag_volume().set_value(450, VolumeUnit("mL"))
    acts = [hemorrhage, Blood]
    queries = [["""<test>
    <name>ECG</name>
    <start_time_since_first_state unit="Minute">{}</start_time_since_first_state>
    <test_results>XX</test_results>
</test>""", 5]]

if mode == 3:  # cardiac arrest CoarseVentricularFibrillation
    inters = [["""<intervention>
        <name>CPR</name>
        <start_time_since_first_state unit="Minute">2.5</start_time_since_first_state>
        <method_or_route>Chest compression</method_or_route>
        <amount_or_dose>Press down the chest for 5 centimeter and hold before release.</amount_or_dose>
        <application_frequency_or_length>120 presses per minute for 10 minutes</application_frequency_or_length>
    </intervention>""", 6], ["""<intervention>
        <name>administer Epinephrine</name>
        <start_time_since_first_state unit="Minute">7.5</start_time_since_first_state>
        <method_or_route>Intravenous</method_or_route>
        <amount_or_dose>1 mg (1 mL of a 1:1000 solution)</amount_or_dose>
        <application_frequency_or_length>1 mg every 5 minutes</application_frequency_or_length>
    </intervention>""", 16]]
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
        <start_time_since_first_state unit="Minute">{}</start_time_since_first_state>
        <test_result>XX</test_results>
    </test>""", 5]]

# get results for 20 iterations over 10 mins intervals, no intervention, engine only need about 60 seconds for 10 minutes, LLM 105 seconds per step (depend on hardware).
# for 2 hour intervals, each interval need 700 secs, the systems generate unchanging state because the circuit stopped:

base_con = """<time_passed unit="Minute">2</time_passed>
<intervention>None</intervention>"""
st = 60
if mode == 3 or mode == 4:
    base_con = """<time_passed unit="Minute">1</time_passed>
<intervention>None</intervention>"""
    st = 30

laststate = ""
currentstate=state
print("initial state:")
print(currentstate)
print("___________________________________________________")
inter_index = 0
for i in range(10): # change to 10 interrations over 2 and 1 minute steps, so bigger changes are to be expected and it is easier to display the error. while make experiments less time consuming
    t = time.time()
    if extra and inters[inter_index][1] == i:  # do special interventions
        con = base_con + "\n" + inters[inter_index][0]
        # engine do actions
        pulse.process_action(acts[inter_index])
        inter_index += 1
    else:
        con = base_con + "\n" + "<intervention>None</intervention>"
    # do special query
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
    messages = [{"role": "system", "content": stepper}, {"role": "system", "content": laststate+currentstate},
                {"role": "user", "content": con}]
    reply = getreply(messages)
    ns = getnewstate(reply, i + 2)
    print("current state: ")
    print(ns)
    print("___________________________________________________")
    if ns == "" or ns == "no new state":
        print("no good state extracted, terminating")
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
    data.iat[id, i + 2] = ns
    # laststate = currentstate
    currentstate = ns
    print("time taken to go through " + str(i + 1) + " interval (seconds): " + str(time.time() - t))
# store LLM results
data.to_excel("LLMvsPE(LLM).xlsx", index=False, index_label=False)
PEout.to_csv(pa, index=False, index_label=False)
pulse.clear()
dist.destroy_process_group()

import sys

sys.path.insert(0, '/vol/bitbucket/jw2824/Pulse/engine/src/python')
sys.path.insert(0, '/vol/bitbucket/jw2824/Pulse/builds/Innerbuild/src/python')

from pulse.engine.PulseEngine import PulseEngine
from pulse.cdm.engine import SEDataRequest, SEDataRequestManager, SEAction, eSwitch, eSide, eGate, IEventHandler, \
    SEEventChange, eEvent
from pulse.cdm.patient import SEPatient, SEPatientConfiguration
from pulse.cdm.scalars import FrequencyUnit, PressureUnit, TemperatureUnit, VolumePerTimeUnit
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
    s = re.search(r'<state>([\S\s]+?)<\/state>', reply)
    return s.group() if s is not None else "no new state"


# LLM's instructions
stepper = """As an educational and professional assistant, you will simulate how a low fidelity virtual patient's medical conditions change over time after applying certain medical interventions.

The system will first provide the current physiology states of the virtual patient with each state described in the format below:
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
        ...
    </symptoms>
    <medical_signs description="observable indications of medical conditions on virtual patient">
        <entry>XX</entry>
        ...
    </medical_signs>
    <treatments description="list of applied medical interventions">
        <intervention>
            <name>XX</name>
            <start_time_since_first_state unit="Minute">XX</start_time_since_first_state>
            <method_or_route>XX</method_or_route>
            <amount_or_dose>XX</amount_or_dose>
            <application_frequency_or_length>XX</application_frequency_or_length>
        </intervention>
        ...
    </treatments>
    <medical_tests description="list of medical tests conducted">
        <test>
            <name>XX</name>
            <start_time_since_first_state unit="Minute">XX</start_time_since_first_state>
            <result_type>XX</result_type>
            <result_content>XX</result_content>
        </test>
        ...
    </medical_tests>
    <nursing_observations>
        <core_temperature unit="degree Celsius">XX</core_temperature>
        <respiratory_rate unit="per minute">XX</respiratory_rate>
        <heart_rate unit="per minute">XX</heart_rate>
        <pain_score range="0 to 10" notice= "0 if unconscious">XX</pain_score>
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

With these information, you should predict how the virtual patient's physiological state changes after the given time passed with the intervention applied.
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
    <time_elapsed_since_first_state unit="Minute">XX</time_elapsed_since_first_state>
    <demographics>
        <age>XX</age>
        <gender range="Male/Female">XX</gender>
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
        <intervention>
            <name>XX</name>
            <start_time_since_first_state unit="Minute">XX</start_time_since_first_state>
            <method_or_route>XX</method_or_route>
            <amount_or_dose>XX</amount_or_dose>
            <application_frequency_or_length>XX</application_frequency_or_length>
        </intervention>
        ...
    </treatments>
    <medical_tests description="list of medical tests conducted">
        <test>
            <name>XX</name>
            <start_time_since_first_state unit="Minute">XX</start_time_since_first_state>
            <result_type>XX</result_type>
            <result_content>XX</result_content>
        </test>
        ...
    </medical_tests>
    <nursing_observations>
        <core_temperature unit="degree Celsius">XX</core_temperature>
        <respiratory_rate unit="per minute">XX</respiratory_rate>
        <heart_rate unit="per minute">XX</heart_rate>
        <pain_score range="0 to 10" notice= "0 if unconscious">XX</pain_score>
        <level_of_alertness range="alert/verbal_responsive/pain_responsive/unresponsive">XX</level_of_alertness>
        <blood_oxygen_saturation unit="%">XX</blood_oxygen_saturation>
        <mean_arterial_pressure unit="mmHg" notice="0 if heart_rate is 0">XX</mean_arterial_pressure>
    </nursing_observations>
</state>

The user will then request for a medical inspection / test on the virtual patient in the following format:
<test>
    <name>XX</name>
    <start_time_since_first_state unit="Minute">XX</start_time_since_first_state>
    <result_type>XX</result_type>
    <result_content>XX</result_content>
</test>

You should concisely answer the questions or simulate plausible results for the requested tests, based on the given current state of the virtual patient.
You only need to provide rough estimates for numerical results, like the nursing observations and lab test results.

In addition, after responding to the user's query, you should append the new test results with its timestamp (same as "time_elapsed_since_first_state" of the current state) to the "medical_test_results" part of the state,
then you should output the new state using the same format as the given state.

Your responses should not contain any code or explanatory text!
You should not explain any detail about the requested medical inspections, like what is it or how to do it!
You should not repeat the virtual patient's previous states in your response!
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
    <time_elapsed_since_first_state unit="Minute">0</time_elapsed_since_first_state>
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
    <medical_tests description="list of medical tests conducted">
    </medical_tests>
    <nursing_observations>
        <core_temperature unit="degree Celsius">{temp:.2f}/core_temperature>
        <respiratory_rate unit="per minute">{rrate:.2f}</respiratory_rate>
        <heart_rate unit="per minute">{hrate:.2f}</heart_rate>
        <pain_score range="0 to 10" notice= "0 if unconscious">{pain}</pain_score>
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
                          symptoms="severe difficulty in breathing ;coughing ; chest pain",
                          signs="coughing", temp=results[1], rrate=results[2], hrate=results[3], pain="3",
                          alertness="alert", oxysaturate=results[4], arterialp=results[5])
elif mode == 1:  # Sepsis
    pa = "LLMvsPE(PE)_sepsis.csv"
    sepsis = pc.get_conditions().get_sepsis()
    sepsis.get_severity().set_value(.8)
    pulse.initialize_engine(pc, data_mgr)
    results = pulse.pull_data()
    state = bstate.format(issue="severe Sepsis", symptoms="severe shivering, rapid breathing", signs="pale skin, rash",
                          temp=results[1], rrate=results[2], hrate=results[3], pain="3", alertness="alert",
                          oxysaturate=results[4], arterialp=results[5])
elif mode == 2:  # Haemorrhage, as an action, need to start actual scenario after it active for some time
    pa = "LLMvsPE(PE)_haemorrhage.csv"
    pulse.initialize_engine(pc, data_mgr)
    hemorrhage = actions.SEHemorrhage()
    hemorrhage.set_comment("Laceration to the right leg")
    hemorrhage.set_compartment(actions.eHemorrhage_Compartment.RightLeg)  # can customize where it happened
    # hemorrhage.get_severity().set_value(0.8)
    hemorrhage.get_flow_rate().set_value(value=100.0, units=VolumePerTimeUnit("mL/min"))  # SEScalarVolumePerTime
    pulse.process_action(hemorrhage)
    pulse.advance_time_s(60)  # need to have it run for some time first to get realistic state for LLM
    results = pulse.pull_data()
    # manually make sure the symptoms, signs, alert level, and pain scores are correct!
    state = bstate.format(issue="deep laceration to the right leg", symptoms="general weakness, dizziness",
                          signs="pale and swelling skin, bleeding from wound on leg", temp=results[1], rrate=results[2],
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
    pulse.advance_time_s(60)  # need to have it run for some time first to get realistic state for LLM
    results = pulse.pull_data()
    # manually make sure the symptoms, signs, alert level, and pain scores are correct!
    state = bstate.format(issue="coarse ventricular fibrillation", symptoms="??", signs="??", temp=results[1],
                          rrate=results[2], hrate=results[3], pain="??", alertness="??", oxysaturate=results[4],
                          arterialp=results[5])
elif mode == 4:  # Tension pneumothorax
    pa = "LLMvsPE(PE)_tension_pneumothorax.csv"
    pulse.initialize_engine(pc, data_mgr)
    pneumothorax = actions.SETensionPneumothorax()
    pneumothorax.set_type(eGate.Closed)  # NullGate Open Closed
    pneumothorax.set_side(eSide.Left)  # NullSide Left Right
    pneumothorax.get_severity().set_value(0.8)
    pulse.process_action(pneumothorax)
    pulse.advance_time_s(60 * 3)  # need to have it run for some time first to get realistic state for LLM
    results = pulse.pull_data()
    # manually make sure the symptoms, signs, alert level, and pain scores are correct!
    state = bstate.format(issue="closed tension pneumothorax", symptoms="??", signs="??", temp=results[1],
                          rrate=results[2], hrate=results[3], pain="??", alertness="??", oxysaturate=results[4],
                          arterialp=results[5])
else:  # Status epilepticus, aka seizure that lasted > 5 mins, though Pulse does not contain direct inflicting of seizure as it does not model brain stuff
    pa = None
    state = None
    results = []
    # not doable for Pulse PE for it does not model brain or neural activities

# prepare result storage
PEout = pd.read_csv(pa)
data = pd.read_excel("LLMvsPE(LLM).xlsx", dtype=str)
data.iat[mode, 1] = state
results = results.tolist()
results.append("")
PEout.loc[0] = results
# get results for 20 iterations over 10 mins intervals, no intervention, engine only need about 60 seconds for 10 minutes, LLM+PE total 145s
# for 2 hour intervals, each interval need 700 secs, the systems generate unchanging state because the circuit stopped:
# [FATAL] [1585.24(s)] Can't transport with a negative volume included. Node = RightPulmonaryVeins. Volume = -8.29623 mL
# [INFO] [1585.24(s)] [Event IrreversibleState 1]  Patient has entered irreversible state.
# try constant flow rate, 1 mins interval, as anything more would cause engine to stop progressing
con = """<time_passed unit="Minute">1</time_passed>
<intervention>None</intervention>"""
for i in range(20):
    t = time.time()
    if not pulse.advance_time_s(60):
        print("engine does not advance time!")
        break
    results = pulse.pull_data()
    s_results = results.tolist()
    triggers = events.current
    activated = ""
    for tri in triggers:
        if tri[1]:
            return_text = ("{} is {}").format(tri[0], "Active")
            if tri[2].is_valid():
                return_text += (" @ {};").format(tri[2])
            activated += return_text
    s_results.append(activated)
    PEout.loc[i + 1] = s_results
    data_mgr.to_console(results)  # equivalent to: pulse.print_results()
    messages = [{"role": "system", "content": stepper}, {"role": "system", "content": state},
                {"role": "user", "content": con}]
    reply = getreply(messages)
    ns = getnewstate(reply)
    data.iat[mode, i + 2] = ns
    state = ns
    print("time taken to go through " + str(i + 1) + " interval (seconds): " + str(time.time() - t))
# store LLM results
data.to_excel("LLMvsPE(LLM).xlsx", index=False, index_label=False)
PEout.to_csv(pa, index=False, index_label=False)
pulse.clear()
dist.destroy_process_group()

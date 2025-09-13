from unsloth import FastLanguageModel
import torch
import torch.distributed as dist
import os
import time
import re
from transformers.utils import logging
from os.path import dirname, abspath

CompletePathToThisRepoParentFolder = dirname(dirname(abspath(__file__)))
logging.set_verbosity_error()  # only report errors. INFO 20 for reports error, warnings and basic information.
os.environ['HF_HOME'] = CompletePathToThisRepoParentFolder + '/cache'
os.environ["UNSLOTH_DISABLE_STATISTICS"] = "1"
os.environ["TRITON_CACHE_DIR"] = CompletePathToThisRepoParentFolder + '/cache'
model_id = CompletePathToThisRepoParentFolder + "/HuatuoSkywork"
model, tokenizer = FastLanguageModel.from_pretrained(
    model_name=model_id,
    max_seq_length=4096,  # increase for longer reasoning traces
    fast_inference=True,
    gpu_memory_utilization=0.9,  # Reduce if out of memory
    local_files_only=True,
    cache_dir=CompletePathToThisRepoParentFolder + "/cache",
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
    return reply


def getstate(reply):
    s = re.findall(
        r'<state>\n +<time_elapsed_since_simulation_starts unit="minute">[\d.]+<\/time_elapsed_since_simulation_starts>\n +<demographics>\n +<age>\d+<\/age>\n +<gender range="Male\/Female">\w+?<\/gender>\n +<ethnicity>[\S\s]+?<\/ethnicity>\n +<\/demographics>\n +<medical_diagnosis description="the core issue to be handled">[\S\s]+?<\/medical_diagnosis>\n +<symptoms description="abnormalities felt or experienced by virtual patient">[\S\s]+?\n +<\/symptoms>\n +<medical_signs description="observable indications of medical conditions on virtual patient">[\S\s]+?\n +<\/medical_signs>\n +<treatments description="list of applied medical interventions">[\S\s]*?\n +<\/treatments>\n +<medical_tests description="list of medical tests conducted">[\S\s]*?\n +<\/medical_tests>\n +<nursing_observations>\n +<core_temperature unit="degree Celsius">[\d.]+<\/core_temperature>\n +<respiratory_rate unit="per minute">[\d.]+<\/respiratory_rate>\n +<heart_rate unit="per minute">[\d.]+<\/heart_rate>\n +<pain_score range="integer from 0 to 10"(?: notice="0 if unconscious")?>[\d.]+<\/pain_score>\n +<level_of_alertness range="alert\/verbal_responsive\/pain_responsive\/unresponsive">[\S\s]*?<\/level_of_alertness>\n +<blood_oxygen_saturation>[\d.]+<\/blood_oxygen_saturation>\n +<mean_arterial_pressure unit="mmHg"(?: notice="0 if heart_rate is 0")?>[\d.]+<\/mean_arterial_pressure>\n +<\/nursing_observations>\n *<\/state>',
        reply)
    return s[-1] if len(s) != 0 else None


# generate initial state that correspond to a classic advanced life support course virtual patient
context = """As an educational assistant, you will generate the initial state of a random realistic virtual patient to be used for teaching Advanced Life Support according to the user's input.
The user will describe the requirements that your virtual patient should strictly adhere to as the follow 3 key points:
1. The nature of the main problem the virtual patient suffers from: 
2. The demographics of the virtual patient:
3. The overall initial rhythms and conditions the virtual patient is in:

You should then output the initial state of the virtual patient you generated in exactly the following structure:
<state>
    <time_elapsed_since_simulation_starts unit="minute">0</time_elapsed_since_simulation_starts>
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
    </treatments>
    <medical_tests description="list of medical tests conducted">
    </medical_tests>
    <nursing_observations>
        <core_temperature unit="degree Celsius">XX</core_temperature>
        <respiratory_rate unit="per minute">XX</respiratory_rate>
        <heart_rate unit="per minute">XX</heart_rate>
        <pain_score range="integer from 0 to 10" notice="0 if unconscious">XX</pain_score>
        <level_of_alertness range="alert/verbal_responsive/pain_responsive/unresponsive">XX</level_of_alertness>
        <blood_oxygen_saturation>XX</blood_oxygen_saturation>
        <mean_arterial_pressure unit="mmHg" notice="0 if heart_rate is 0">XX</mean_arterial_pressure>
    </nursing_observations>
</state>

you should fill in all entries (replacing all "XX"s) of the state with details that are realistic and reasonable for the medical scenario describe by the user.
You should ensure the state you output exactly follow the given format as plain text, you should not utilize any code to generate them.
The medical_signs and the symptoms part of the state should be describing the recent status of the virtual patient and should not contradict with each other.
The whole state you output should represent a realistic living virtual patient, without any contradicting details including the medical diagnosis.
No detailed explanation or code should be outputted!
"""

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
        ... # comment: zero or more "intervention" sections can be placed here
    </treatments>
    <medical_tests description="list of medical tests conducted">
        <test>
            <name>XX</name>
            <start_time_since_simulation_starts unit="Minute">XX</start_time_since_simulation_starts>
            <test_results>XX</test_results>
        </test>
        ... # comment: zero or more "test" sections can be placed here
    </medical_tests>
    <nursing_observations>
        <core_temperature unit="degree Celsius">XX</core_temperature>
        <respiratory_rate unit="per minute">XX</respiratory_rate>
        <heart_rate unit="per minute">XX</heart_rate>
        <pain_score range="integer from 0 to 10" notice="0 if unconscious">XX</pain_score>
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
        ... # comment: zero or more "intervention" sections can be placed here
    </treatments>
    <medical_tests description="list of medical tests conducted">
        <test>
            <name>XX</name>
            <start_time_since_simulation_starts unit="minute">XX</start_time_since_simulation_starts>
            <test_results>XX</test_results>
        </test>
        ... # comment: zero or more "test" sections can be placed here
    </medical_tests>
    <nursing_observations>
        <core_temperature unit="degree Celsius">XX</core_temperature>
        <respiratory_rate unit="per minute">XX</respiratory_rate>
        <heart_rate unit="per minute">XX</heart_rate>
        <pain_score range="integer from 0 to 10" notice="0 if unconscious">XX</pain_score>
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

You should simulate plausible results for the requested medical test, based on the given current state of the virtual patient.
You should add the requested medical test with its simulated results to the "medical_tests" part of the current state, and then output the updated state.

You should not include any code in your response!
You are encouraged to use chain of thought, and you must be concise!
You should not include the comments (words right after "#") in the new state.
You should not change other contents of the state outside of the "medical_tests" part.
You do not need to explain details about the requested medical inspections, like what is it or how to do it!
"""

responder_question = """As an educational and professional assistant, you will respond to the user's queries about a virtual patient according to its current state. 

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
        ... # comment: zero or more "intervention" sections can be placed here
    </treatments>
    <medical_tests description="list of medical tests conducted">
        <test>
            <name>XX</name>
            <start_time_since_simulation_starts unit="minute">XX</start_time_since_simulation_starts>
            <test_results>XX</test_results>
        </test>
        ... # comment: zero or more "test" sections can be placed here
    </medical_tests>
    <nursing_observations>
        <core_temperature unit="degree Celsius">XX</core_temperature>
        <respiratory_rate unit="per minute">XX</respiratory_rate>
        <heart_rate unit="per minute">XX</heart_rate>
        <pain_score range="integer from 0 to 10" notice="0 if unconscious">XX</pain_score>
        <level_of_alertness range="alert/verbal_responsive/pain_responsive/unresponsive">XX</level_of_alertness>
        <blood_oxygen_saturation>XX</blood_oxygen_saturation>
        <mean_arterial_pressure unit="mmHg" notice="0 if heart_rate is 0">XX</mean_arterial_pressure>
    </nursing_observations>
</state>

The user will then ask a general question about the virtual patient.

You should concisely answer the question based on the given current state of the virtual patient.
You should output your response that includes detailed justifications in this structure: <answer>XX</answer>
For example: <answer>The patient is in coarse ventricular fibrillation cardiac arrest. This carries a very poor prognosis particularly without early CPR and defibrillation. If not cared for the patient will die within seconds to minutes.  In the current state, the patient by some definitions could be considered dead.</answer>

You should not include any code in your response!
You should not include the comments (words right after "#") in the new state.
You are encouraged to use chain of thought, and you must be concise!
"""

temp = [""] * 10
# ask user about the general scenario settings or manual setting initial states
while True:
    mode = input(
        "Type '1' if want to fill in the initial patient state manually; \ntype '2' if want to given descriptions of a scenario and auto-generate a corresponding initial patient state; \ntype 'exit' to exit :")
    if mode == "1":
        state = """<state>
    <index>{index}</index>
    <time_elapsed_since_first_state format="Day/Hour/Minute">{Day}/{Hour}/{Minute}</time_elapsed_since_first_state>
    <demographics>
        <age>{age}</age>
        <gender range="Male/Female">{gender}</gender>
        <ethnicity>{ethnicity}</ethnicity>
    </demographics>
    <medical_diagnosis description="the core issue to be handled">{medical_diagnosis}</medical_diagnosis>"""
        print("______________________________________")
        print("Lets start fill in the details of the virtual patient.")
        temp[0] = input("input the index number of the state, usually '1' as the initial state: ")
        temp[1] = input("input the number of days past since the first state, use '0' for the initial state: ")
        temp[2] = input("input the number of hours past since the first state, use '0' for the initial state: ")
        temp[3] = input("input the number of minutes past since the first state, use '0' for the initial state: ")
        temp[4] = input("input the age of the virtual patient: ")
        temp[5] = input("input the gender of the virtual patient: ")
        temp[6] = input("input the ethnicity of the virtual patient: ")
        temp[7] = input("input the medical diagnosis of the main issue on the virtual patient: ")
        state = state.format(index=temp[0], Day=temp[1], Hour=temp[2], Minute=temp[3], age=temp[4], gender=temp[5],
                             ethnicity=temp[6], medical_diagnosis=temp[7])
        print("______________________________________")
        print("Lets fill in a list of symptoms on the virtual patient.")
        state += """
        <symptoms description="abnormalities felt or experienced by virtual patient">"""
        while True:
            entry = input("input next symptom, or enter 'STOP' to stop entering: ")
            if entry == "STOP":
                break
            state += """
        <entry>{}</entry>""".format(entry)
        print("______________________________________")
        print("Lets fill in a list of medical signs shown on the virtual patient.")
        state += """
    </symptoms>
    <medical_signs description="observable indications of medical conditions on virtual patient">"""
        while True:
            entry = input("input next symptom, or enter 'STOP' to stop entering: ")
            if entry == "STOP":
                break
            state += """
        <entry>{}</entry>""".format(entry)
        print("______________________________________")
        print("Lets fill in a list of medical treatments already applied on the virtual patient.")
        state += """
    </medical_signs>
    <treatments description="list of applied medical interventions">"""
        while True:
            entry = input("input the name of applied intervention, or enter 'STOP' to stop entering: ")
            if entry == "STOP":
                break
            start_stamp = input("input when is the intervention applied, as in minutes since initial state: ")
            route = input("input the application route or method the intervention: ")
            dose = input("input the dose or amount of the intervention: ")
            frequency = input("input the application frequency or duration of the intervention: ")
            state += """
        <intervention>
            <name>{}</name>
            <start_time_since_first_state unit="Minute">{}</start_time_since_first_state>
            <method_or_route>{}</method_or_route>
            <amount_or_dose>{}</amount_or_dose>
            <application_frequency_or_duration>{}</application_frequency_or_duration>
        </intervention>""".format(entry, start_stamp, route, dose, frequency)
        print("______________________________________")
        print("Lets fill in a list of medical treatments already applied on the virtual patient.")
        state += """
    </treatments>
    <medical_tests description="list of medical tests conducted">"""
        while True:
            entry = input("input next medical test's name, or enter 'STOP' to stop entering: ")
            if entry == "STOP":
                break
            start_stamp = input("input when is the medical tests conducted, as in minutes since initial state: ")
            un = input("input the type/format of the result of the medical test: ")
            res = input("input the result content of the medical test: ")
            state += """
            <test>
                <name>{}</name>
                <start_time_since_first_state unit="Minute">{}</start_time_since_first_state>
                <result_type>{}</result_type>
                <result_content>{}</result_content>
            </test>""".format(entry, start_stamp, un, res)
        state += """
    </medical_tests>
    <nursing_observations>
        <core_temperature unit="degree Celsius">{body_temperature}</core_temperature>
        <respiratory_rate unit="per minute">{respiratory_rate}</respiratory_rate>
        <heart_rate unit="per minute">{heart_rate}</heart_rate>
        <pain_score range="integers from 0 to 10">{pain_score}</pain_score>
        <level_of_alertness range="alert/verbal_responsive/pain_responsive/unresponsive">{level_of_alertness}</level_of_alertness>
        <blood_oxygen_saturation unit="%">{blood_oxygen_saturation}</blood_oxygen_saturation>
        <mean_arterial_pressure unit="mmHg" notice="0 if heart_rate is 0">{blood_pressure}</mean_arterial_pressure>
    </nursing_observations>
</state>"""
        print("______________________________________")
        print("Lets fill in the first nursing observation details of the virtual patient.")
        temp[0] = input("input the core temperature of the virtual patient, unit is degree Celsius: ")
        temp[1] = input("input the respiratory rate of the virtual patient, unit is beats per minute: ")
        temp[2] = input("input the heart rate of the virtual patient, unit is beats per minute: ")
        temp[3] = input("input the pain score of the virtual patient, from 0 to 10: ")
        temp[4] = input(
            "input the level of alertness of the virtual patient, from 'alert/verbal_responsive/pain_responsive/unresponsive': ")
        temp[5] = input("input the blood oxygen saturation of the virtual patient, unit is %: ")
        temp[6] = input("input the blood pressure of the virtual patient, unit is mmHg: ")
        state = state.format(body_temperature=temp[0], respiratory_rate=temp[1], heart_rate=temp[2], pain_score=temp[3],
                             level_of_alertness=temp[4], blood_oxygen_saturation=temp[5], blood_pressure=temp[6])
        print("______________________________________")
        print("Thanks! Below is the initial state created from your inputs: ")
        print(state)
        state = [state]
        break
    elif mode == "2":
        p = """1. The nature of the main problem the virtual patient suffers from: {nature}
2. The demographics of the virtual patient: {type}
3. The overall initial rhythms and conditions the virtual patient is in: {rhythms}"""
        temp[0] = input(
            "Input the main problem that the virtual patient suffers from, like 'Asystole Cardiac Arrest' or 'Airway Obstruction': ")
        temp[1] = input(
            "Input the demographics of the virtual patient, like 'Age 44, Male, Europea': ")
        temp[2] = input(
            "Input the starting rhythms and conditions of the virtual patient, like 'Ventricular Fibrillation' or 'Asystole': ")
        p = p.format(nature=temp[0], type=temp[1], rhythms=temp[2])
        print("Now LLM will try to generate an initial state according to the scenario you give. Please wait.")
        messages = [{"role": "system", "content": context}, {"role": "user", "content": p}]
        reply = getreply(messages)
        s = getstate(reply)
        if s is not None:
            print("______________________________________")
            print("Thanks! Below is the initial state created from your inputs: ")
            state = s
            print(state)
            state = [state]
        else:
            print("______________________________________")
            print(
                "OOPS! the LLM somehow does not generate a valid initial state. Here is its full output for debugging: ")
            print(reply)
            state = None
        break
    elif mode == "exit":
        print("The program will stop shortly after. Bye")
        state = None
        break
    else:
        print("Invalid input, please try again")

# actual simulation session starts
log = []
index = 1
print("_______________________________________________________________________________")
while state is not None:
    mode = input(
        "Input '1' if you want to apply a new intervention and update the state of patient, input '2' if you want to request a medical inspection to the patient, input '3' if you want to ask a question about the patient, else type EXIT to stop: ")
    if mode == '1':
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
        print("please wait for the LLM's response...")
        print("_______________________________________________________________________________")
        log.append("user intervention: " + query)
        start = time.time()
        messages = [{"role": "system", "content": stepper}, {"role": "system", "content": state[-1]},
                    {"role": "user", "content": query}]
        nreply = getreply(messages)  # update virtual patient
        index += 1
        ns = getstate(nreply)
        print("below is the LLM's response: ")
        print(nreply)
        if ns is not None:
            state.append(ns)
            print("Below is the newest state extracted from the response: ")
            print(state[-1])
        else:
            print("Somehow the LLM does not produce a valid state.")
        log.append(nreply)
    elif mode == '2':
        entry = input("input the medical test's name: ")
        start_stamp = input("input when is the medical tests conducted, as in minutes since initial state: ")
        un = input("input the type/format of the result of the medical test: ")
        res = input("input the result content of the medical test: ")
        query = """<test>
    <name>{}</name>
    <start_time_since_first_state unit="Minute">{}</start_time_since_first_state>
    <result_type>{}</result_type>
    <result_content>{}</result_content>
</test>""".format(entry, start_stamp, un, res)
        print("please wait for the LLM's response...")
        print("_______________________________________________________________________________")
        log.append("user requested test: " + query)
        messages = [{"role": "system", "content": responder}, {"role": "system", "content": state[-1]},
                    {"role": "user", "content": query}]
        nreply = getreply(messages)  # process query
        index += 1
        ns = getstate(nreply)
        if ns is not None:
            state.append(ns)
        print("below is the LLM's response: ")
        print(nreply)
        log.append(nreply)
    elif mode == '3':
        query = input("input your question: ")
        print("please wait for the LLM's response...")
        print("_______________________________________________________________________________")
        log.append("user questions: " + query)
        messages = [{"role": "system", "content": responder_question}, {"role": "system", "content": state[-1]},
                    {"role": "user", "content": query}]
        nreply = getreply(messages)  # process query
        index += 1
        answer = re.findall(r'<answer>[\S\s]+?<\/answer>',reply)
        a = answer[-1] if len(answer) != 0 else None
        print("below is the LLM's response: ")
        print(a)
        log.append(nreply)
    elif mode == 'EXIT':
        save = input(
            "please input the file name like 'save.txt' to save the log of the whole interaction to working dir: ")
        outputs = ["Below is a series of states the virtual patient go through during this trial: "]
        outputs += state
        outputs.append("Below is the log of conversation between user and LLM during this trial:")
        outputs += log
        with open(save, "w") as text_file:
            text_file.writelines(outputs)
        break
    print("_______________________________________________________________________________")

dist.destroy_process_group()

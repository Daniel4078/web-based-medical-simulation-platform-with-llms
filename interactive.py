from unsloth import FastLanguageModel
import torch
import torch.distributed as dist
import os
import time
import re
import pandas as pd
from transformers.utils import logging
import multiprocessing

# logging.set_verbosity_error()  # only report errors. INFO 20 for reports error, warnings and basic information.
os.environ['HF_HOME'] = '../cache'
os.environ["UNSLOTH_DISABLE_STATISTICS"] = "1"
os.environ["TRITON_CACHE_DIR"] = '../cache'
model_id = "../HuatuoSkywork"
model, tokenizer = FastLanguageModel.from_pretrained(
    model_name=model_id,
    max_seq_length=2048,  # increase for longer reasoning traces
    # load_in_4bit=True,
    fast_inference=True,
    # max_lora_rank=32,  # Larger rank = smarter, but slower
    gpu_memory_utilization=0.9,  # Reduce if out of memory
    local_files_only=True,
    cache_dir="../cache",
)
FastLanguageModel.for_inference(model)

out_conn, in_conn = multiprocessing.Pipe()
connections = [out_conn, in_conn]
animation = "|/-\\"


def getreply(messages):
    run_p = multiprocessing.Process(target=run_model, args=(messages, in_conn))
    run_p.start()
    idx = 0
    while True:
        if out_conn.poll(0.1):
            try:
                reply = out_conn.recv()
                print("The LLm finished working!")
                return reply
            except EOFError:
                return None
        else:
            print("The LLM is currently working " + animation[idx % len(animation)], end="\r")
            idx += 1
            time.sleep(0.1)


def run_model(messages, in_conn):
    inputs = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True, return_tensors="pt").to(
        model.device)
    prompt_length = inputs.shape[-1]
    outputs = model.generate(input_ids=inputs, max_new_tokens=3000)
    reply = tokenizer.decode(outputs[:, prompt_length:][0], skip_special_tokens=True, clean_up_tokenization_spaces=True)
    in_conn.send(reply)
    return None


def getstate(reply):
    match = re.search(
        r'<state>\n +<index>(\d+)<\/index>\n +<time_elapsed_since_first_state format="Day\/Hour\/Minute">(\d+\/\d+\/\d+)<\/time_elapsed_since_first_state>\n +<demographics>\n +<age>(\d+)<\/age>\n +<gender>(\w+)<\/gender>\n +<ethnicity>([\S\s]+?)<\/ethnicity>\n +<\/demographics>\n +<medical_diagnosis description="the core issue to be handled">([\S\s]+?)<\/medical_diagnosis>\n +<symptoms description="abnormalities felt or experienced by virtual patient">([\S\s]+?)\n +<\/symptoms>\n +<medical_signs description="observable indications of medical conditions on virtual patient">([\S\s]+?)\n +<\/medical_signs>\n +<treatments description="list of applied medical interventions">([\S\s]*?)\n +<\/treatments>\n +<medical_test_results description="results of medical tests conducted">([\S\s]*?)\n +<\/medical_test_results>\n +<nursing_observations>\n +<body_temperature unit="degree Celsius">([\d.]+)<\/body_temperature>\n +<respiratory_rate unit="per minute">([\d.]+)<\/respiratory_rate>\n +<heart_rate unit="per minute">([\d.]+)<\/heart_rate>\n +<pain_score range="0 to 10" notice= "0 if unconscious">(\d+)<\/pain_score>\n +<level_of_alertness range="alert\/verbal_responsive\/pain_responsive\/unresponsive">(alert|verbal_responsive|pain_responsive|unresponsive)<\/level_of_alertness>\n +<blood_oxygen_saturation unit="%">([\d.]+)<\/blood_oxygen_saturation>\n +<blood_pressure unit="mmHg" notice="0 if heart_rate is 0">([\d.]+)<\/blood_pressure>\n +<\/nursing_observations>\n<\/state>',
        reply)
    if match is not None:
        return re.search(r"<state>[\S\s]+?<\/state>", reply).group()
    return None


# generate initial state that correspond to a classic advanced life support course virtual patient
context = """As an educational assistant, you will generate the initial state of a random realistic virtual patient to be used for teaching Advanced Life Support according to the user's input.
The user will describe the requirements that your virtual patient should strictly adhere to as the follow 4 key points:
1. The nature of the main problem the virtual patient suffers from: 
2. The general type of medical scenario the virtual patient represents:
3. The overall initial rhythms and conditions the virtual patient is in:
4. The key knowledge points that the virtual patient will help students to practice and learn:

You should then output the initial state of the virtual patient you generated in exactly the following XML structure:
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
    </treatments>
    <medical_test_results description="results of medical tests conducted">
    </medical_test_results>
    <nursing_observations>
        <body_temperature unit="degree Celsius">XX</body_temperature>
        <respiratory_rate unit="per minute">XX</respiratory_rate>
        <heart_rate unit="per minute">XX</heart_rate>
        <pain_score range="0 to 10" notice= "0 if unconscious">XX</pain_score>
        <level_of_alertness range="alert/verbal_responsive/pain_responsive/unresponsive">XX</level_of_alertness>
        <blood_oxygen_saturation unit="%">XX</blood_oxygen_saturation>
        <blood_pressure unit="mmHg" notice="0 if heart_rate is 0">XX</blood_pressure>
    </nursing_observations>
</state>

you should fill in all entries (replacing all "XXX"s, except the treatments section) of the state with details that are realistic and reasonable for the medical scenario describe by the user.
You should ensure the state you output exactly follow the given format as plain text, you should not utilize any code or tools to generate them.
The medical_signs and the symptoms part of the state should be describing the recent situation of the virtual patient and should not contradict with each other.
The whole state you output should represent a realistic living virtual patient, without any contradicting details including the medical diagnosis.
No detailed explanation or code should be outputted!
"""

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
        <blood_pressure unit="mmHg">XX</blood_pressure>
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
        <blood_pressure unit="mmHg" notice="0 if heart_rate is 0">XX</blood_pressure>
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
        <blood_pressure unit="mmHg" notice="0 if heart_rate is 0">XX</blood_pressure>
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
        <gender>{gender}</gender>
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
            entry = input("input next applied interventions, or enter 'STOP' to stop entering: ")
            if entry == "STOP":
                break
            state += """
        <entry>{}</entry>""".format(entry)
        print("______________________________________")
        print("Lets fill in a list of medical treatments already applied on the virtual patient.")
        state += """
    </treatments>
    <medical_test_results description="results of medical tests conducted">"""
        while True:
            entry = input("input next medical test's result, or enter 'STOP' to stop enterin: ")
            if entry == "STOP":
                break
            state += """
        <entry>{}</entry>""".format(entry)
        state += """
    </medical_test_results>
    <nursing_observations>
        <body_temperature unit="degree Celsius">{body_temperature}</body_temperature>
        <respiratory_rate unit="per minute">{respiratory_rate}</respiratory_rate>
        <heart_rate unit="per minute">{heart_rate}</heart_rate>
        <pain_score range="0 to 10">{pain_score}</pain_score>
        <level_of_alertness range="alert/verbal_responsive/pain_responsive/unresponsive">{level_of_alertness}</level_of_alertness>
        <blood_oxygen_saturation unit="%">{blood_oxygen_saturation}</blood_oxygen_saturation>
        <blood_pressure unit="mmHg">{blood_pressure}</blood_pressure>
    </nursing_observations>
</state>"""
        print("______________________________________")
        print("Lets fill in the first nursing observation details of the virtual patient.")
        temp[0] = input("input the body temperature of the virtual patient, unit is degree Celsius: ")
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
2. The general type of medical scenario the virtual patient represents: {type}
3. The overall initial rhythms and conditions the virtual patient is in: {rhythms}
4. The key knowledge points that the virtual patient will help students to practice and learn: {knowledge}"""
        temp[0] = input(
            "Input the main problem that the virtual patient suffers from, like 'Asystole Cardiac Arrest' or 'Airway Obstruction': ")
        temp[1] = input(
            "Input the general type of medical scenario the virtual patient represents, like 'Arrest (shockable)' or 'Peri-arrest': ")
        temp[2] = input(
            "Input the starting rhythms and conditions of the virtual patient, like 'Ventricular Fibrillation' or 'Asystole': ")
        temp[3] = input(
            "Input the key knowledge points that this scenario focuses on, like 'Atropine, pacing, monitor for deterioration': ")
        p = p.format(nature=temp[0], type=temp[1], rhythms=temp[2], knowledge=temp[3])
        print("Now LLM will try to generate an initial state according to the scenario you give. Please wait.")
        messages = [{"role": "system", "content": context}, {"role": "user", "content": p}]
        reply = getreply(messages)
        s = getstate(reply)
        if s is not None:
            print("______________________________________")
            print("Thanks! Below is the initial state created from your inputs: ")
            state = s.group()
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
print("_______________________________________________________________________________")
while state is not None:
    messages = [{"role": "system", "content": interpreter}, {"role": "system", "content": state[-1]}]
    query = input(
        "Input either interventions (please include the amount of time that passed); or questions (queries of medical inspections); eise type EXIT to stop: ")
    log.append(query)
    print("_______________________________________________________________________________")
    if query == "EXIT":
        save = input(
            "please input the file name like 'save.txt' to save the log of the whole interaction to working dir: ")
        outputs = ["Below is a series of states the virtual patient go through during this trial: "]
        outputs += state
        outputs.append("Below is the log of conversation between user and LLM during this trial:")
        outputs += log
        with open(save, "w") as text_file:
            text_file.writelines(outputs)
        break
    messages.append({"role": "user", "content": query})
    start = time.time()
    reply = getreply(messages)  # first interpret
    if re.search(r"<suggestion>[\S\s]+?<\/suggestion>", reply) is not None:
        print("The interpreter think the query is not sensible and here is its response: ")
        print(reply)
        log.append(reply)
    elif re.search(r"1", reply) is not None:
        messages = [{"role": "system", "content": stepper}, {"role": "system", "content": state[-1]},
                    {"role": "user", "content": query}]
        nreply = getreply(messages)  # update virtual patient
        ns = getstate(nreply)
        print("The LLM has treated your input as an intervention to be applied, below is its response: ")
        print(nreply)
        if ns is not None:
            state.append(ns)
            print("Below is the newest state extracted from the response: ")
            print(ns)
        else:
            print("Somehow the LLM does not produce a valid state.")
        log.append(nreply)
    elif re.search(r"2", reply) is not None:
        messages = [{"role": "system", "content": responder}, {"role": "system", "content": state[-1]},
                    {"role": "user", "content": query}]
        nreply = getreply(messages)  # process query
        ns = getstate(nreply)
        if ns is not None:
            state.append(ns)
        print(
            "The LLM has treated your input as an query for medical inspection or information, below is its response: ")
        print(nreply)
        log.append(nreply)
    else:  # interpreter somehow does not give any conclusion
        print(
            "The interpreter somehow fails to given any sensible reply to your input, here is its reply for debugging:")
        log.append(reply)
    print("_______________________________________________________________________________")
    print("time taken to process last response (seconds): " + str(time.time() - start))

dist.destroy_process_group()
for conn in connections:
    try:
        conn.close()
    except Exception:
        pass

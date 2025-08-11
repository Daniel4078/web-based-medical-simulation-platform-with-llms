import sys

sys.path.insert(0, '/vol/bitbucket/jw2824/Pulse/engine/src/python')
sys.path.insert(0, '/vol/bitbucket/jw2824/Pulse/builds/Innerbuild/src/python')

from pulse.engine.PulseEngine import PulseEngine
import pulse.cdm.engine as engine
import pulse.cdm.patient as patient
import pulse.cdm.scalars as scalars
import pulse.cdm.patient_actions as actions
import pulse.cdm.patient_conditions as conditions
import pulse.cdm.bag_valve_mask_actions as BVM
from pulse.cdm.physiology import SERespiratoryMechanics, eLungCompartment, \
                                 SECardiovascularMechanicsModifiers, SERespiratoryMechanicsModifiers
from pulse.cdm.mechanical_ventilator_actions import SEMechanicalVentilatorPressureControl, SEMechanicalVentilatorVolumeControl, eMechanicalVentilator_PressureControlMode, eMechanicalVentilator_VolumeControlMode
from langchain_core.prompts import PromptTemplate
from langchain.chains import create_retrieval_chain
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_huggingface.llms import HuggingFacePipeline
from qdrant_client import QdrantClient
from langchain_qdrant import QdrantVectorStore, RetrievalMode, FastEmbedSparse
import json
from unsloth import FastLanguageModel
import torch
import torch.distributed as dist
import os
import time
import re
import pandas as pd
import RAG.settings as settings
from transformers.utils import logging
from transformers import pipeline

# set up the agent and RAG
logging.set_verbosity_error()  # only report errors. INFO 20 for reports error, warnings and basic information.
os.environ['HF_HOME'] = '/vol/bitbucket/jw2824/cache'
os.environ["UNSLOTH_DISABLE_STATISTICS"] = "1"
os.environ["TRITON_CACHE_DIR"] = '/vol/bitbucket/jw2824/cache'
os.environ["SENTENCE_TRANSFORMERS_HOME"] = '/vol/bitbucket/jw2824/cache'
os.environ['FASTEMBED_CACHE_PATH'] = '/vol/bitbucket/jw2824/cache'

model, tokenizer = FastLanguageModel.from_pretrained(
    model_name=settings.LLM_PATH,
    max_seq_length=3000,  # increase for longer reasoning traces
    fast_inference=True,
    gpu_memory_utilization=0.9,  # Reduce if out of memory
    local_files_only=True,
    cache_dir="/vol/bitbucket/jw2824/cache",
)
FastLanguageModel.for_inference(model)
pipe = pipeline("text-generation", model=model, tokenizer=tokenizer, max_new_tokens=2000, device_map="auto")
RAG = HuggingFacePipeline(pipeline=pipe)
print("LLM Initialized....")

client = QdrantClient(path=settings.VECTOR_DB_path)
prompt = PromptTemplate.from_template(settings.PROMPT_TEMPLATE)
combine_docs_chain = create_stuff_documents_chain(RAG, prompt)
model_kwargs = {'device': 'cuda', 'local_files_only': True}
print("load embedders")
embeddings = HuggingFaceEmbeddings(model_name=settings.EMBEDDINGS, model_kwargs=settings.model_kwargs,
                                   encode_kwargs=settings.encode_kwargs, show_progress=True)
sparse = FastEmbedSparse(providers=["CUDAExecutionProvider"], cuda=True)
print("done")

db = QdrantVectorStore(
    client=client,
    collection_name=settings.VECTOR_DB_NAME,
    embedding=embeddings,
    sparse_embedding=sparse,
    retrieval_mode=RetrievalMode.SPARSE,
    # found that hybrid mode seems to prioritize large chunks that can be not relevent
    # set hybrid mode here maybe provide score fusion as a retriever, but not know what score fusion is used.
    # the sparse mode is reliably getting the correct properties, actions and stuff, good for the small query steps
    vector_name='PubMedBERT_Embed',
    sparse_vector_name='BM25',
)

# some interventions can only be simulated by directly changing existing actions and conditions
# some interventions involves adding or editing equipments, which are actions themselfs
# some interventions involves doing a certain action or multiple?
filter = settings.generate_filter([0, 8, 15])
RRF_retriver = settings.RRF_search(k=10, fetch_k=30, c=client, fi=filter, em=embeddings, sp=sparse)
int_to_act = create_retrieval_chain(RRF_retriver, combine_docs_chain)
filter = settings.generate_filter([6])
RRF_retriver = settings.RRF_search(k=5, fetch_k=20, c=client, fi=filter, em=embeddings, sp=sparse)
int_to_con = create_retrieval_chain(RRF_retriver, combine_docs_chain)
filter = settings.generate_filter([0, 2, 4, 5, 13, 14, 15])
RRF_retriver = settings.RRF_search(k=5, fetch_k=30, c=client, fi=filter, em=embeddings, sp=sparse)
act_to_command = create_retrieval_chain(RRF_retriver, combine_docs_chain)
def get_command(query):
    # ask RAG is this intervention modelable by the engine as action, and what command to use if true.
    responsea = int_to_act.invoke({"input": settings.prompt_tempt_int.format(input=query)})
    s = re.findall(r'<action_name>([\S\s]+?)<\/action_name>', responsea['answer'])
    name = s[-1] if len(s) != 0 else None
    if name == "not found":
        # check if is modelable by conditions, the actual effect of the intervention on the virtual patient's existing conditions, though some of that is already covered by certain ImpairedAlveolarExchangeExacerbation actions.
        responseb = int_to_con.invoke({"input": settings.prompt_tempt_condition.format(input=query)})
        s = re.findall(r'<condition_name>([\S\s]+?)<\/condition_name>', responseb['answer'])
        name = s[-1] if len(s) != 0 else None
        if name == "None": # no sensible way to model the intervention in the engine is found. need to ask user to retry
            print("The Pulse physiology engine seems not able to simulate the intervention request!")
            return "The Pulse physiology engine seems not able to simulate the intervention request!"
        elif name is None:
            print("RAG failed to produce a well formed output when mapping intervention to conditions!")
            return "RAG failed to produce a well formed output when mapping intervention to conditions!"
        else:# parse the parameters to be set for the condition.
            s = re.findall(r'<attributes>(?:([\w_]+:[\w\d]+), )*([\w_]+:[\w\d]+)<\/attributes>', responseb['answer'])
            if len(s) != 0:
                att = s[-1]
            else:
                return "RAG failed to produce a well formed output when getting the condition attributes!"
            return [False, name, att] # att will be a tuple
    elif name is None:
        print("RAG failed to produce a well formed output when mapping intervention to action!")
        return "RAG failed to produce a well formed output when mapping intervention to action!"
    else: # get the parameters to be set for the action.
        responseb = act_to_command.invoke({"input": settings.prompt_tempt_action_param.format(request=query, action=name)})
        s = re.findall(r'<properties>(?:([\w_]+:[\w\d]+), )*([\w_]+:[\w\d]+)<\/properties>', responseb['answer'])
        if len(s) != 0:
            att = s[-1]
        else:
            return "RAG failed to produce a well formed output when getting the action attributes!"
        return [True, name, att]# get the parameters to be set for the action. # att will be a tuple

filter = settings.generate_filter([0,1,3,7,9,10,11,12,14,15])
RRF_retriver = settings.RRF_search(k=10, fetch_k=30, c=client, fi=filter, em=embeddings, sp=sparse)
que_to_req = create_retrieval_chain(RRF_retriver, combine_docs_chain)
filter = settings.generate_filter([0,1,3,5,7,9,10,11,12])
RRF_retriver = settings.RRF_search(k=10, fetch_k=30, c=client, fi=filter, em=embeddings, sp=sparse)
req_to_param = create_retrieval_chain(RRF_retriver, combine_docs_chain)
def get_request(query):
    # use different prompt templet for general question and medical inspection
    if query[:6] == "<test>": # ask RAG is this something the engine can monitor
        response = que_to_req.invoke({"input": settings.prompt_tempt_ins.format(input=query)})
    else:
        response = que_to_req.invoke({"input": settings.prompt_tempt_que.format(input=query)})
    s = re.findall(r'<category>(None|eDataRequest_category.[\S\s]+?)<\/category>', response['answer'])
    name = s[-1] if len(s) != 0 else None
    if name == "None":
        print("The Pulse physiology engine seems not able to gather the info you need. Will use LLM to answer.")
        return "LLM"
    elif name[:22] == "eDataRequest_category.":
        if name[22:] == "ECG": # need special case for ECG as the engine's own ecg data request is not useful, should rely on current event to extract currentheart pattern
            return "ECG"
        else: # ask RAG what data request object/parameters is needed to monitor it.
            response = req_to_param.invoke({"input": settings.prompt_tempt_request_param.format(request=query, category=name)})
            s = re.findall(r'<category>eDataRequest_category.(\w*)<\/category>\n<compartment>(\w*)<\/compartment>\n<action>(\w*)<\/action>\n<substance>(\w*)<\/substance>\n<property>(\w*)<\/property>\n<datatype>([\w\d]*)<\/datatype>', response['answer'])
            if len(s) != 0:
                parameters = {'category': s[-1][0], 'compartment': s[-1][1], 'action': s[-1][2], 'substance': s[-1][3], 'property': s[-1][4],'datatype': s[-1][5]}
                return parameters
            else:
                return "RAG failed to produce a well formed output when getting parameters for request!"
    else:
        print("RAG failed to produce a well formed output when mapping intervention to request!")
        return "RAG failed to produce a well formed output when mapping intervention to request!"


# prompt for interpreting results from the engine and output as nursing observations

def getreply(messages):
    inputs = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True, return_tensors="pt").to(
        model.device)
    prompt_length = inputs.shape[-1]
    outputs = model.generate(input_ids=inputs, max_new_tokens=2048)
    reply = tokenizer.decode(outputs[:, prompt_length:][0], skip_special_tokens=True, clean_up_tokenization_spaces=True)
    return reply


# set up engine
pulse = PulseEngine(data_root_dir="/vol/bitbucket/jw2824/Pulse/builds/install/bin")
pc = patient.SEPatientConfiguration()
pc.set_data_root_dir("/vol/bitbucket/jw2824/Pulse/builds/install/bin")
pulse.set_log_filename("Hybrid.log")
pulse.log_to_console(True)
data_request_mgr = [
    engine.SEDataRequest.create_physiology_request("CoreTemperature", unit=scalars.TemperatureUnit.C),
    engine.SEDataRequest.create_physiology_request("RespirationRate", unit=scalars.FrequencyUnit.Per_min),
    engine.SEDataRequest.create_physiology_request("HeartRate", unit=scalars.FrequencyUnit.Per_min),
    engine.SEDataRequest.create_physiology_request("OxygenSaturation"),
    engine.SEDataRequest.create_physiology_request("MeanArterialPressure", unit=scalars.PressureUnit.mmHg),
]
data_mgr = engine.SEDataRequestManager(data_request_mgr)
data_mgr.set_samples_per_second(0.1)


# capture events happened, prepare to further provide info than pure requested data
class MyEventHandler(engine.IEventHandler):
    __slots__ = ["current"]

    def __init__(self):
        super().__init__()
        self.current = [[engine.eEvent(i), False, None] for i in range(51)]

    def handle_event(self, change: engine.SEEventChange):
        self.current[change.event.value] = [change.event, change.active, change.sim_time]

class MyEventlLogger(engine.ILoggerForward):
    __slots__ = ["current"]

    def __init__(self):
        super().__init__()
        self.current = "NormalSinus"

    # def forward_debug(self, msg: str):
    #     print(msg)
    def forward_info(self, msg: str):
        t = re.search(r'\[[\S\s]+?\] Switching heart rhythm to ([\w]+)',msg)
        if t is not None:
            self.current = t.group(1)
            # print("current heart rythm: "+self.current)
    # def forward_warning(self, msg: str):
    #     print(msg)
    # def forward_error(self, msg: str):
    #     print(msg)
    # def forward_fatal(self, msg: str):
    #     print(msg)

events = MyEventHandler()
logger = MyEventlLogger()
pulse.set_event_handler(events)
pulse.set_log_listener(logger)
pulse.initialize_engine(pc, data_mgr)
# prepare storing results, multiple files for parallel runs
path_rag = "Hybrid_RAG"
path_llm = "Hybrid_LLM"
# set up the three times three scenarios
pc.set_patient_file("/vol/bitbucket/jw2824/Pulse/builds/install/bin/patients/StandardMale.json")
mode = 0  # which base case to do
inter = False  # add interventions?
ins = False  # add inspections?
if mode == 0:  # Haemorrhage, deep laceration to the right leg
    path_rag += "_haemorrhage"
    path_llm += "_haemorrhage"
    hemorrhage = actions.SEHemorrhage()
    hemorrhage.set_compartment(actions.eHemorrhage_Compartment.RightLeg)
    hemorrhage.get_severity().set_value(0.8)
    # hemorrhage.get_flow_rate().set_value(value=100.0, units=VolumePerTimeUnit("mL/min")) # constant flow rate not realistic over long time
    pulse.process_action(hemorrhage)
    pulse.advance_time_s(60)
elif mode == 1:  # Cardiac arrest, CoarseVentricularFibrillation
    path_rag += "_arrhythmia"
    path_llm += "_arrhythmia"
    arrhythmia = actions.SEArrhythmia()
    arrhythmia.set_rhythm(actions.eHeartRhythm.CoarseVentricularFibrillation)
    pulse.process_action(arrhythmia)
    pulse.advance_time_s(30)
elif mode == 2:  # closed left tension pneumothorax
    path_rag += "_pneumothorax"
    path_llm += "_pneumothorax"
    pneumothorax = actions.SETensionPneumothorax()
    pneumothorax.set_type(engine.eGate.Closed)
    pneumothorax.set_side(engine.eSide.Left)
    pneumothorax.get_severity().set_value(0.8)
    pulse.process_action(pneumothorax)
    pulse.advance_time_s(30)
# interventions and queries:
inters = []
queries = []
acts = []
if mode == 0:  # hamarrage
    inters = [["""<intervention>
    <name>pressure to bleeding right leg</name>
    <method_or_route>use bandage</method_or_route>
    <amount_or_dose>pressure to halve bleeding severity</amount_or_dose>
    <application_frequency_or_length>at least 10 minutes</application_frequency_or_length>
</intervention>""", 3], ["""<intervention>
    <name>Blood Transfusion</name>
    <method_or_route>Intravenous</method_or_route>
    <amount_or_dose>2000 mL</amount_or_dose>
    <application_frequency_or_length>50 mL per minute nonstop</application_frequency_or_length>
</intervention>""", 6]]
    hemorrhage.get_severity().set_value(0.2)  # reduce severity due to pressuring on bleeding point
    Blood = actions.SESubstanceCompoundInfusion()
    Blood.set_compound("Blood")
    Blood.get_rate().set_value(50, scalars.VolumePerTimeUnit("mL/min"))
    Blood.get_bag_volume().set_value(2000, scalars.VolumeUnit("mL"))
    acts = [hemorrhage, Blood]
    queries = [["Perform a electrocardiogram test on the virtual patient.", 5], ["How unwell is the patient?", 8]]
elif mode == 1:  # cardiac arrest CoarseVentricularFibrillation
    inters = [["""<intervention>
    <name>CPR</name>
    <method_or_route>Chest compression</method_or_route>
    <amount_or_dose>Press down the chest for 5 centimeter every press</amount_or_dose>
    <application_frequency_or_length>120 presses per minute non stop</application_frequency_or_length>
</intervention>""", 3], ["""<intervention>
    <name>Inject Epinephrine</name>
    <method_or_route>Intravenous</method_or_route>
    <amount_or_dose>1 mg (1 mL of a 1:1000 solution)</amount_or_dose>
    <application_frequency_or_length>1 mg every 5 minutes</application_frequency_or_length>
</intervention>""", 6]]
    CPR = actions.SEChestCompressionAutomated()
    CPR.get_depth().set_value(5, scalars.LengthUnit("cm"))
    CPR.get_compression_frequency().set_value(120, scalars.FrequencyUnit("1/min"))
    Epinephrine = actions.SESubstanceInfusion()
    Epinephrine.set_substance("Epinephrine")
    Epinephrine.get_rate().set_value(0.2, scalars.VolumePerTimeUnit("mL/min"))
    Epinephrine.get_concentration().set_value(1.0, scalars.MassPerVolumeUnit("mg/mL"))
    acts = [CPR, Epinephrine]
    queries = [["Perform a electrocardiogram test on the virtual patient.", 5], ["How unwell is the patient?", 8]]
elif mode == 2:  # left closed Tension pneumothorax
    inters = [["""<intervention>
    <name>needle decompression</name>
    <method_or_route>A 14-16G intravenous caninula is inserted into the second rib-space in the mid-clavcular line on the left side</method_or_route>
    <amount_or_dose>The needle is advanced until air can be aspirated into a connecting syringe</amount_or_dose>
    <application_frequency_or_length>After the needle is withdrawn, the caninula is kept to let air flow out</application_frequency_or_length>
</intervention>""", 3], ["""<intervention>
    <name>placed patient on a mechanical ventilator</name>
    <method_or_route>Not applicable</method_or_route>
    <amount_or_dose>set respiration rate at 12 times per minute</amount_or_dose>
    <application_frequency_or_length>Keep the ventilator connected</application_frequency_or_length>
</intervention>""", 7]]
    Needle = actions.SENeedleDecompression()
    Needle.set_side(engine.eSide.Left)
    Needle.set_state(engine.eSwitch.On)
    pc_ac = SEMechanicalVentilatorPressureControl()
    pc_ac.set_connection(engine.eSwitch.On)
    pc_ac.set_mode(eMechanicalVentilator_PressureControlMode.ContinuousMandatoryVentilation)
    pc_ac.get_fraction_inspired_oxygen().set_value(0.21)
    pc_ac.get_inspiratory_period().set_value(1.0, scalars.TimeUnit.s)
    pc_ac.get_inspiratory_pressure().set_value(13.0, scalars.PressureUnit.cmH2O)
    pc_ac.get_positive_end_expired_pressure().set_value(5.0, scalars.PressureUnit.cmH2O)
    pc_ac.get_respiration_rate().set_value(12.0, scalars.FrequencyUnit.Per_min)
    pc_ac.get_slope().set_value(0.1, scalars.TimeUnit.s)
    acts = [Needle, pc_ac]
    queries = [["Perform a electrocardiogram test on the virtual patient.", 5], ["How unwell is the patient?", 8]]
# base input
if mode == 0:
    base_query = """<time_passed unit="minute">2</time_passed>"""
    st = 60
else:
    base_query = """<time_passed unit="minute">1</time_passed>"""
    st = 30
# the main loop starts, 10 steps
if inter:
    path_rag += "_int"
    path_llm += "_int"
if ins:
    path_rag += "_ins"
    path_llm += "_ins"
path_rag += ".xlsx"
path_llm += ".xlsx"
RAG_out = pd.read_excel(path_rag, dtype=str)
LLM_out = pd.read_excel(path_llm, dtype=str)
index = 0
sp_index = 0

cfg = BVM.SEBagValveMaskConfiguration()
cfg.get_configuration().set_connection(engine.eSwitch.On)
pulse.process_action(cfg)

while index < 10:
    t = time.time()
    # user input intervention or inspection, prefixed for testing
    if ins and sp_index < len(queries) and queries[sp_index][1] == index:  # do special query
        sp_index += 1
        query = queries[sp_index][0]
        step = False
    elif inter and sp_index < len(inters) and inters[sp_index][1] == index:  # do special interventions
        sp_index += 1
        query = inters[sp_index][0]
        step = True
    else:
        query = "<intervention>None</intervention>"
        step = True
    # RAG parse and output command (parameters?) for PE
    if step:  # need to increment time while interpretate interventions
        parameters = get_command(query)
        if isinstance(parameters, list):
            if parameters[0]: #action
                RAG_out.iat[0, index]=parameters # record generated parameters and values
            else: # condition
                RAG_out.iat[0, index]=parameters # record generated parameters and values
            # compare generated parameters and values with ture one, then do the true one.
        else: # RAG failed
            RAG_out.iat[0, index]=parameters
        if inter:
            # engine do correct actions
            pulse.process_action(acts[sp_index])
        if not pulse.advance_time_s(st):
            print("engine does not advance time!")
            break
        # pull new engine data and let LLM return new nursing observation
        results = pulse.pull_data()
        LLM_out.iat[0, index]= getreply() # TODO
    else:  # just add new inspection and pull new data
        parameter_dict = get_request(query)
        if isinstance(parameter_dict, dict):
            RAG_out.iat[0, index]=parameter_dict
            engine_state = pulse.serialize_to_string(engine.eSerializationFormat.JSON)
            requests = data_request_mgr.get_data_requests()
            new_ins = engine.SEDataRequest(**parameter_dict)
            requests.append(new_ins)
            data_request_mgr.set_data_requests(requests)
            pulse.serialize_from_string(engine_state, data_request_mgr,
                                        engine.eSerializationFormat.JSON)  # reconfigure engine
            results = pulse.pull_data()
            LLM_out.iat[0, index]= getreply() #TODO agent interpretate and output inspection results
        elif parameter_dict == "ECG": # special case for ECG, get heart rhythm and heart rate
            results = pulse.pull_data()
            RAG_out.iat[0, index]= "Directly gathering ECG conclusions as requested."
            LLM_out.iat[0, index]= "The ECG shows that the virtual patient's current heart rhythm is: {rhythm}, and the current heart rate is about: {hrate:.2f} beats per minute".format(rhythm=logger.current, hrate=results[2])
        elif parameter_dict == "LLM": # agent guess a plausable result for the inspection/query
            RAG_out.iat[0, index]= "The Pulse physiology engine seems not able to gather the info you need. Will use LLM to answer."
            LLM_out.iat[0, index]= getreply() # TODO
        else:  # RAG failed!
            RAG_out.iat[0, index]=parameter_dict
    index += 1
    print("time taken to go through " + str(index) + " interval (seconds): " + str(time.time() - t))

# store results and cleanup
RAG_out.to_excel(path_rag, index=False, index_label=False)
LLM_out.to_excel(path_llm, index=False, index_label=False)
pulse.clear()
dist.destroy_process_group()

import sys

sys.path.insert(0, '/vol/bitbucket/jw2824/Pulse/engine/src/python')
sys.path.insert(0, '/vol/bitbucket/jw2824/Pulse/builds/Innerbuild/src/python')

from pulse.engine.PulseEngine import PulseEngine
import pulse.cdm.engine as engine
import pulse.cdm.patient as patient
import pulse.cdm.scalars as scalars
import pulse.cdm.patient_actions as actions
import pulse.cdm.patient_conditions as conditions
from pulse.cdm.mechanical_ventilator_actions import SEMechanicalVentilatorPressureControl, \
    eMechanicalVentilator_PressureControlMode
from langchain_core.prompts import PromptTemplate
from langchain.chains import create_retrieval_chain
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough
from langchain_community.document_transformers import LongContextReorder
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_huggingface.llms import HuggingFacePipeline
from qdrant_client import QdrantClient
from langchain_qdrant import QdrantVectorStore, RetrievalMode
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

prompt_tempt_int = """The Pulse Physiology Engine is simulating a virtual patient, and the user requested to apply the following medical intervention on the virtual patient:
{intervention}
Figure out if the given intervention can be simulated by the Pulse Physiology Engine by creating and applying an action object of a certain subclass under SEAction.
If an action can be used to simulate the given intervention, you should output the SEAction subclass of the action like these two example: <action_name>Hemorrhage</action_name>; <action_name>TensionPneumothorax</action_name>
then list all of its properties that should be set in this format:<properties>[property1, property2, ...]</properties>"""
intervention_template = """<intervention>
    <name>{name}</name>
    <method_or_route>{method}</method_or_route>
    <amount_or_dose>{dose}</amount_or_dose>
    <application_frequency_or_length>{frequency}</application_frequency_or_length>
</intervention>"""
prompt_tempt_condition = """"""

prompt_tempt_ins = """The Pulse Physiology Engine is simulating a virtual patient, and the user named a medical inspection to be conducted on the virtual patient.
Figure out if the following medical inspection's result can be requested from the Pulse Physiology Engine by creating a "SEDataRequest" object:
Inspection: {inspection}
If the Pulse Physiology Engine does not provide a property that can reflect the medical inspection's result, you should output <use_engine>False</use_engine>.
Otherwise, you should output <use_engine>True</use_engine> and the eDataRequest_category of the "SEDataRequest" object that should be used."""
prompt_tempt_que = """The Pulse Physiology Engine is simulating a virtual patient, and the user asked a question about the virtual patient's current status.
Figure out if the following user's query can be exactly answered by creating a "SEDataRequest" object and request the Pulse Physiology Engine to retrieve certain data: 
User's question: {query}
If the Pulse Physiology Engine does not provide any property that exactly answers the the user's query, you should output <use_engine>False</use_engine>.
Otherwise, you should first output <use_engine>True</use_engine>, and then output eDataRequest_category of the "SEDataRequest" object that should be used,
like this: <category>eDataRequest_category.ThermalCompartment</category>"""
prompt_tempt_request_param = """The Pulse Physiology Engine is simulating a virtual patient, and the user wants to create a "SEDataRequest" of this category: {category}
"""


model, tokenizer = FastLanguageModel.from_pretrained(
    model_name=model_id,
    max_seq_length=4096,  # increase for longer reasoning traces
    fast_inference=True,
    gpu_memory_utilization=0.9,  # Reduce if out of memory
    local_files_only=True,
    cache_dir="/vol/bitbucket/jw2824/cache",
)
FastLanguageModel.for_inference(model)
pipe = pipeline("text-generation", model=model, tokenizer=tokenizer, max_new_tokens=1024, device_map="auto")
RAG = HuggingFacePipeline(pipeline=pipe)
client = QdrantClient(path=settings.VECTOR_DB_path)
prompt = PromptTemplate.from_template(settings.PROMPT_TEMPLATE)
model_kwargs = {'device': 'cuda', 'local_files_only': True}
Embeder = HuggingFaceEmbeddings(model_name=settings.EMBEDDINGS, model_kwargs=model_kwargs)
db = QdrantVectorStore(client=client, embeddings=Embeder, collection_name=settings.VECTOR_DB_NAME,
                       retrieval_mode=RetrievalMode.DENSE)
retriever = db.as_retriever(search_type="mmr", search_kwargs={"k": 5, "fetch_k": 15}, )
# the retrival chains
combine_docs_chain = create_stuff_documents_chain(RAG, prompt)
qa = create_retrieval_chain(retriever, combine_docs_chain)


def get_command(query):
    # ask RAG is this intervention/action directly modelable by the engine as new action, and what command to use if true.
    response = qa.invoke({"input": prompt_tempt_int.format(instruction=query)})
    # if false, ask any medical AI about the actual effect of the intervention on the virtual patient's existing conditions
    # if possible, get the code to edit the conditions
    response = qa.invoke({"input": prompt_tempt_condition.format(instruction=query)})
    # else, as no sensible way to model the intervention in the engine is found. need to ask user to retry
    return


def get_request(query):
    # use different prompt templet for general question and medical inspection
    # need special case for ECG as the engine's own ecg data request is not useful, should rely on current event to extract currentheart pattern
    if query[:6] == "<test>":
        response = qa.invoke({"input": prompt_tempt_ins.format(inspection=query)})
    else:
        response = qa.invoke({"input": prompt_tempt_que.format(query=query)})
    # ask RAG is this something the engine can monitor
    use_engine = False
    # then ask RAG what data request object/parameters is needed to monitor it.
    # else let the LLM guess the result.
    # parse response
    parameters = {'category': None, 'action': None, 'compartment': None, 'substance': None, 'property': None,
                  'unit': None}
    # ?user validate the command or ask for repeat?
    return (use_engine, parameters)

# prompt for interpreting results from the engine and output as nursing observations

def getreply(messages):
    inputs = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True, return_tensors="pt").to(
        model.device)
    prompt_length = inputs.shape[-1]
    outputs = model.generate(input_ids=inputs, max_new_tokens=4096)
    reply = tokenizer.decode(outputs[:, prompt_length:][0], skip_special_tokens=True, clean_up_tokenization_spaces=True)
    return reply


# set up engine
pulse = PulseEngine(data_root_dir="/vol/bitbucket/jw2824/Pulse/builds/install/bin")
pc = engine.SEPatientConfiguration()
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


events = MyEventHandler()
pulse.set_event_handler(events)
pulse.initialize_engine(pc, data_mgr)
# prepare storing results, multiple files for parallel runs
path_eng = "Hybrid_PE"
path_llm = "Hybrid_LLM"
engine_out = pd.read_excel(path_eng, dtype=str)
LLM_out = pd.read_excel(path_llm, dtype=str)
# set up the three times three scenarios
pc.set_patient_file("/vol/bitbucket/jw2824/Pulse/builds/install/bin/patients/StandardMale.json")
mode = 0  # which base case to do
inter = False  # add interventions?
ins = False  # add inspections?
if mode == 0:  # Haemorrhage, deep laceration to the right leg
    path_eng += "_haemorrhage"
    path_llm += "_haemorrhage"
    hemorrhage = actions.SEHemorrhage()
    hemorrhage.set_compartment(actions.eHemorrhage_Compartment.RightLeg)
    hemorrhage.get_severity().set_value(0.8)
    # hemorrhage.get_flow_rate().set_value(value=100.0, units=VolumePerTimeUnit("mL/min")) # constant flow rate not realistic over long time
    pulse.process_action(hemorrhage)
    pulse.advance_time_s(60)
elif mode == 1:  # Cardiac arrest, CoarseVentricularFibrillation
    path_eng += "_arrhythmia"
    path_llm += "_arrhythmia"
    arrhythmia = actions.SEArrhythmia()
    arrhythmia.set_rhythm(actions.eHeartRhythm.CoarseVentricularFibrillation)
    pulse.process_action(arrhythmia)
    pulse.advance_time_s(30)
elif mode == 2:  # closed left tension pneumothorax
    path_eng += "_pneumothorax"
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
    Blood.get_rate().set_value(50, scalars.VolumePerTimeUnit("mL/min"))
    Blood.get_bag_volume().set_value(2000, scalars.VolumeUnit("mL"))
    acts = [hemorrhage, Blood]
    queries = [["""<test>
    <name>3 lead ECG</name>
    <start_time_since_simulation_starts unit="minute">10</start_time_since_simulation_starts>
    <test_result>XX</test_results>
</test>""", 5], ["""How unwell is the patient?""", 8]]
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
    CPR.get_depth().set_value(5, scalars.LengthUnit("cm"))
    CPR.get_compression_frequency().set_value(120, scalars.FrequencyUnit("1/min"))
    Epinephrine = actions.SESubstanceInfusion()
    Epinephrine.set_substance("Epinephrine")
    Epinephrine.get_rate().set_value(0.2, scalars.VolumePerTimeUnit("mL/min"))
    Epinephrine.get_concentration().set_value(1.0, scalars.MassPerVolumeUnit("mg/mL"))
    acts = [CPR, Epinephrine]
    queries = [["""<test>
    <name>3 lead ECG</name>
    <start_time_since_simulation_starts unit="minute">5</start_time_since_simulation_starts>
    <test_result>XX</test_results>
</test>""", 5], ["""How unwell is the patient?""", 8]]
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
    queries = [["""<test>
    <name>3 lead ECG</name>
    <start_time_since_simulation_starts unit="minute">5</start_time_since_simulation_starts>
    <test_result>XX</test_results>
</test>""", 5], ["""How unwell is the patient?""", 8]]
# base input
if mode == 0:
    base_query = """<time_passed unit="minute">2</time_passed>"""
    st = 60
else:
    base_query = """<time_passed unit="minute">1</time_passed>"""
    st = 30
# the main loop starts, 10 steps
if inter:
    path_eng += "_int"
    path_llm += "_int"
if ins:
    path_eng += "_ins"
    path_llm += "_ins"
path_eng += ".xlsx"
path_llm += ".xlsx"
engine_out = pd.read_excel(path_eng, dtype=str)
LLM_out = pd.read_excel(path_llm, dtype=str)
index = 0
que_index = 0
inter_index = 0
while index < 10:
    t = time.time()
    # user input intervention or inspection, prefixed for testing
    if ins and que_index < len(queries) and queries[que_index][1] == index:  # do special query
        que_index += 1
        query = queries[que_index][0]
        step = False
    elif inter and inter_index < len(inters) and inters[inter_index][1] == index:  # do special interventions
        inter_index += 1
        query = inters[inter_index][0]
        step = True
    else:
        query = "<intervention>None</intervention>"
        step = True
    # RAG parse and output command (parameters?) for PE
    if step:  # need to increment time while interpretate interventions
        # some interventions can only be simulated by directly changing existing actions and conditions
        # some interventions involves adding or editing equipments
        # some interventions involves doing a certain action or multiple?
        # 
        # run the command and advance simulation
        # pulse.process_action() or pc.get_conditions().get_something
        if not pulse.advance_time_s(st):
            print("engine does not advance time!")
            break
        # pull new engine data and let LLM return full nursing observation

    else:  # just add new inspection and pull new data
        modelable, parameter_dict = get_request(query)
        if modelable:
            engine_state = pulse.serialize_to_string(engine.eSerializationFormat.JSON)
            requests = data_request_mgr.get_data_requests()
            new_ins = engine.SEDataRequest(**parameter_dict)
            requests.append(new_ins)
            data_request_mgr.set_data_requests(requests)
            pulse.serialize_from_string(engine_state, data_request_mgr,
                                        engine.eSerializationFormat.JSON)  # reconfigure engine
            results = pulse.pull_data()
            # agent interpretate and output inspection results
        else: # admit that the engine can not model the inspection/query
            response = getreply() # agent guess a plausable result for the inspection/query
    index += 1
    print("time taken to go through " + str(index) + " interval (seconds): " + str(time.time() - t))

# store results and cleanup
engine_out = pd.read_excel("Hybrid_PE.xlsx", dtype=str)
LLM_out = pd.read_excel("Hybrid_LLM.xlsx", dtype=str)
pulse.clear()
dist.destroy_process_group()

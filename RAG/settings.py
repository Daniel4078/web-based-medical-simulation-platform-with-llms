from qdrant_client import QdrantClient, models
from langchain_qdrant import FastEmbedSparse
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_core.callbacks import CallbackManagerForRetrieverRun
from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever
from langchain_community.document_transformers import LongContextReorder
from typing import List

VECTOR_DB_path = "/vol/bitbucket/jw2824/individual/vector_db"
VECTOR_DB_NAME = "vector_db"
DATA_DIR = "/vol/bitbucket/jw2824/individual/web-based-medical-simulation-platform-with-llms/RAG/data/"
EMBEDDINGS = "/vol/bitbucket/jw2824/individual/PubMedBERT_Embed"
SPASE = "/vol/bitbucket/jw2824/individual/BM25"
LLM_PATH = "/vol/bitbucket/jw2824/individual/HuatuoSkywork"
file_name = ['How does PE model the environment around the virtual patient.txt',
'How to request PE for monitoring various data about the simulation.txt',
'List of all actions that PE can apply on the virtual patient, the environment and the equipments.txt',
'List of all equipment that PE can hook up with the virtual patient.txt',
'List of all nutrients that PE can simulate the virtual patient eating.txt',
'List of all substances that PE can simulate interacting with the virtual patient.txt',
'List of all the compounds that PE can model interacting with the virtual patient.txt',
'List of all the conditions that can be set in PE to modify the virtual patient and the environment.txt',
'List of all the gas compartments that PE uses to model the virtual patient.txt',
'List of all the liquid compartments that PE uses to model the virtual patient.txt',
'List of all the systems that PE use to model the virtual patient.txt',
'List of all the thermal compartments that PE uses to model the virtual patient.txt',
'List of all the tissue compartments that PE uses to model the virtual patient.txt',
'List of all types of values and their measuring units that PE uses.txt']

model_kwargs = {'device': 'cuda', 'local_files_only': True, 'similarity_fn_name': 'cosine'}
encode_kwargs = {'normalize_embeddings': False, }
PROMPT_TEMPLATE = """<|begin_of_text|><|start_header_id|>system<|end_header_id|>
Given the following pieces of context information:
<context>
{context}
</context>

{input}
You must not generate any python code!
If you can not find the answer in the given context, you must not make up an answer or generate code that produce the answer!
You do not need to explain your response.<|eot_id|><|start_header_id|>assistant<|end_header_id|>

"""

How_to_creat_action="""
The Pulse Physiology Engine allows users to apply a wide range of Actions to the virtual patient, to the environment surrounding the virtual patient, and to the equipment used on the virtual patient. Their effects are controlled by setting the various properties of each specific actions.
Users can create a new action (object of a subclass under "SEAction" class) like this: new_action = <class name of the action>(). For example: hemorrhage = SEHemorrhage() and arrhythmia = SEArrhythmia().
Note that the class name to use when creating an action is to add 'SE' before the action's name (one used in creating "SEDataRequest" objects). For instance, action "AcuteStress"'s class name is SEAcuteStress.

After creating the new action object, you need to edit/set the various properties/attributes of the action object before letting PE process the action. The action's properties in general can be edited in this manner:
"new_action.<attribute name converted from property name>._value=new_value"; "new_action.<attribute name converted from property name>._units=new_unit" (not needed for unitless values).

To be more specific, while the property name (one used in creating "SEDataRequest" objects) is in this format: "AbbCddEff", where A, C, and E represents uppercase letters and b,d,and f represents lowercase ones, then the attribute name should be like this: "_abb_cdd_eff".
For example, if the origenal property name is "ArterialOxygenContent", then the attribute name to use when editing should be "_arterial_oxygen_content".

Note that for all actions with "_severity" or "Severity" property/attribute, setting that property's "_value" attribute to 0 means completely remove the action's effect.

Here are some examples for creating and editing actions to be applied to the virtual patient: 
    pneumothorax = SETensionPneumothorax()
    pneumothorax._type = eGate.Closed
    pneumothorax._side = eSide.Left
    pneumothorax._severity._value=0.8
and 
    hemorrhage = SEHemorrhage()
    hemorrhage._compartment = actions.eHemorrhage_Compartment.RightLeg
    hemorrhage.get_flow_rate._value=100.0
    hemorrhage.get_flow_rate._units=VolumePerTimeUnit("mL/min")
"""

How_to_create_data_request="""The Pulse Physiology Engine allows a large range of data, which describes the virtual patient's (and other relevant entities') current state during a simulation, to be monitored and retrieved by creating "SEDataRequest" objects.
When creating a "SEDataRequest" object, you need to set the 'property' attribute as the name of the data to be monitored. Then depending on the requested data, you may also need to set the 'unit' attribute as a "SEScalarUnit" object that is valid for said data/property."""

How_to_apply_conditions="""Users can apply Conditions (objects of various subclasses under the "SEPatientCondition" class) on the virtual patient to command the Pulse Physiology Engine to simulate the applied Conditions' effect in real life.
Conditions that Pulse Physiology Engine supports can be acquired in this way: "target_condition = pc.get_conditions().get_XXX()", where XXX is the name of the target condition.
The attributes of that acquried Condition can be edited like this example of getting and applying severe Sepsis to the virtual patient:
    sepsis = pc.get_conditions().get_sepsis()
    sepsis.get_severity.set_value(0.8)
and
    sepsis = pc.get_conditions().get_sepsis()
    sepsis._severity=SEScalar0To1()
    sepsis._severity._value=0.8 
"""

what_are_enum_and_datatypes="""Enums are special classes that Pulse Physiology Engine(PE) uses as data types that collects all the possible states/value that the corresponding data/property can be, so users can only pick and use one of the states in the Enum to set the value of those properties.
You can create an object of a certain state of a Enum like these examples:
    new_enum=eSide.Left
    new_enum=eBreathState.ExpiratoryHold

The "SEScalar" class are classes of data types used by all scalar properties/data of other objects in Pulse Physiology Engine. All of them have an attribute called "_value" that stores the actual number, while some of them have a second attribute called "_units" that stores the current unit that value is using as objects of a certain subclass of the "SEScalarUnit" class.
The subclasses of "SEScalarUnit" are classes hosting types of available units that should be used for their corresponding "SEScalar" data types.
You can create an object of these units like these examples:
    new_unit=AmountPerTimeUnit("pmol/min")
    new_unit=MassPerAmountUnit("mg/mol")
"""

How_to_use_equipment="""The Pulse Physiology Engine (PE) allow the user to simulate connecting the virtual patient with the following three types of medical equipment:
* Bag Valve Mask (use action of class SEBagValveMask)
* Extracorporeal Membrane Oxygenation (use action of class SEECMO)
* Mechanical Ventilator (use action of class SEMechanicalVentilation)

The user can set up and attach the equipment to the virtual patient by creating action object of the equipment's corresponding class and set its properties with commands like this: equipment.get<property with scalar datatype>.set_value(<scalar value>,<corresponding scalar unit>) and equipment.set<property with enum data dtype>(<corresponding enum state>)."""

# customize retriver for hybrid search with filter
def generate_filter(target_document_index):
    s= []
    for t in target_document_index:
        s.append(models.FieldCondition(
            key="metadata.source",
            match=models.MatchValue(value=DATA_DIR+file_name[t]) # can decide the files to extra chunks from
        ))
    fil=models.Filter(should=s)
    return fil


class RRF_search(BaseRetriever):
    fetch_k: int
    k: int
    c: QdrantClient
    fi: models.Filter
    sp: FastEmbedSparse
    em: HuggingFaceEmbeddings
    def _get_relevant_documents(
        self, query, run_manager: CallbackManagerForRetrieverRun, collection_name=VECTOR_DB_NAME, alpha=60, default_rank=1000,
    ) -> List[Document]:
        query_sparse_vector=self.sp.embed_query([query])
        query_dense_vector=self.em.embed_query(query)
        search_result = self.c.query_points(
            with_payload=True,
            collection_name=collection_name,
            query=models.FusionQuery(
                fusion=models.Fusion.RRF  # we are using reciprocal rank fusion here
            ),
            prefetch=[
                models.Prefetch(
                    query=query_dense_vector,
                    using="PubMedBERT_Embed",
                    limit=self.fetch_k,
                    filter=self.fi,
                ),
                models.Prefetch(
                    query=models.SparseVector(
                        indices=query_sparse_vector.indices,
                        values=query_sparse_vector.values
                    ),
                    using="BM25",
                    limit=self.fetch_k,
                    filter=self.fi,
                ),
            ],
            limit=self.k,
        ).points
        # Select and return metadata as Documents
        retrived = [Document(page_content=point.payload['page_content'], metadata=point.payload['metadata']) for point in search_result]
        reordering = LongContextReorder()
        reordered_docs = reordering.transform_documents(retrived)
        return reordered_docs

prompt_tempt_int = """The Pulse Physiology Engine is simulating a virtual patient, and the user requested to apply a medical intervention on the virtual patient.
Based on the given context information, answer if the following given medical intervention can be simulated with Actions as an action object of a certain subclass under SEAction.
User-requested intervention: {input}

If you found the Action that can simulate the effect of the given medical intervention in the context, you should output the SEAction subclass of the action in this format <action_name>XXX</action_name>.
For example: "<action_name>Hemorrhage</action_name>", "<action_name>TensionPneumothorax</action_name>".
Otherwise, you should respond "<condition_name>not found</condition_name>"."""

intervention_template = """<intervention>
    <name>{name}</name>
    <method_or_route>{method}</method_or_route>
    <amount_or_dose>{dose}</amount_or_dose>
    <application_frequency_or_length>{frequency}</application_frequency_or_length>
</intervention>"""

prompt_tempt_condition = """The Pulse Physiology Engine is simulating a virtual patient, and the user requested to apply a medical intervention on the virtual patient.
Based on the given context information, you need to answer if the following medical intervention can be simulated by apply Conditions (object of a subclass under SEPatientCondition) on the virtual patient, or by customizing the simulated environment with object of SEEnvironmentalConditions.
User-requested intervention: {input}

If you found the Condition that can simulate the effect of the given medical intervention in the context, you should output the name of the condition in this format "<condition_name>XXX</condition_name>".
For example: "<condition_name>pneumonia</condition_name>", "<condition_name>chronic_pericardial_effusion</condition_name>".
Otherwise, you should respond <condition_name>not found</condition_name>."""

prompt_tempt_ins = """The Pulse Physiology Engine is simulating a virtual patient, and the user named a medical inspection to be conducted on the virtual patient.
Based on the given context information, you need to answer if the following medical inspection's result can be requested from the Pulse Physiology Engine by creating a "SEDataRequest" object.
User-requested inspection: {input}

If the Pulse Physiology Engine does not provide a property that can reflect the medical inspection's result, you should output <use_engine>False</use_engine>.
Otherwise, you should respond <use_engine>True</use_engine> and the eDataRequest_category of the "SEDataRequest" object that should be used in this format <category>eDataRequest_category.XXX</category>.
For example: <category>eDataRequest_category.ThermalCompartment</category>"""

prompt_tempt_que = """The Pulse Physiology Engine is simulating a virtual patient, and the user asked a question about the virtual patient's current status.
Based on the given context information, you need to answer if the following user's query can be answered with a scalar value requested from the Pulse Physiology Engine: 
User's question: {input}

If the user's query can not be answered by a number retrived from a property stored in the Pulse Physiology Engine, you should output <use_engine>False</use_engine>.
Otherwise, you should respond <use_engine>True</use_engine> and the eDataRequest_category of the "SEDataRequest" object that should be used in this format: <category>eDataRequest_category.XXX</category>.
For example: <category>eDataRequest_category.ThermalCompartment</category>"""

prompt_tempt_request_param = """The Pulse Physiology Engine is simulating a virtual patient, and the user wants to create a "SEDataRequest" of this category: {category}
"""
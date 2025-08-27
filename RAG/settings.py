from qdrant_client import QdrantClient, models
from langchain_qdrant import FastEmbedSparse
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_core.callbacks import CallbackManagerForRetrieverRun
from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever
from langchain_community.document_transformers import LongContextReorder
from typing import List
from os.path import dirname, abspath

CompletePathToThisRepoParentFolder = dirname(dirname(dirname(abspath(__file__))))
VECTOR_DB_path = CompletePathToThisRepoParentFolder + "/vector_db"
VECTOR_DB_path_sec = CompletePathToThisRepoParentFolder + "/vector_db_2"
VECTOR_DB_NAME = "vector_db"
DATA_DIR = dirname(abspath(__file__)) + "/data/"
EMBEDDINGS = CompletePathToThisRepoParentFolder + "/PubMedBERT_Embed"
SPASE = CompletePathToThisRepoParentFolder + "/BM25"
LLM_PATH = CompletePathToThisRepoParentFolder + "/HuatuoSkywork"
file_name = ['The Environment System and its properties.txt',
             'How to request PE for monitoring various data about the simulation.txt',
             'Properties of actions.txt',
             'Properties of equipment.txt',
             'List of nutrients virtual patient can eat.txt',
             'Properties of substances.txt',
             'List of all virtual patient conditions and properties.txt',
             'The physiological systems and their properties.txt',
             'List of actions.txt',
             'List of gas compartments and Properties.txt',
             'List of liquid compartments and Properties.txt',
             'List of thermal compartments and Properties.txt',
             'List of tissue compartments and Properties.txt',
             'List of enums, dtypes and units.txt',
             'List of compounds.txt',
             'List of substances.txt', ]

model_kwargs = {'device': 'cuda', 'local_files_only': True, 'similarity_fn_name': 'cosine'}
encode_kwargs = {'normalize_embeddings': False, }
PROMPT_TEMPLATE = """<|begin_of_text|><|start_header_id|>system<|end_header_id|>
Given the following pieces of context information:
<context>
{context}
</context>

{input}

You must response concisely with the given format! You should not generate any code.
If the given context does not contain the information needed, you must not make up answers!<|eot_id|><|start_header_id|>assistant<|end_header_id|>

"""

Example_action = """Note that for all actions with "_severity" or "Severity" property/attribute, setting that property's "_value" attribute to 0 means completely remove the action's effect.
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

How_to_apply_conditions = """Users can apply Conditions (objects of various subclasses under the "SEPatientCondition" class) on the virtual patient to command the Pulse Physiology Engine to simulate the applied Conditions' effect in real life.
Conditions that Pulse Physiology Engine supports can be acquired in this way: "target_condition = pc.get_conditions().get_XXX()", where XXX is the name of the target condition.
The attributes of that acquired Condition can be edited like this example of getting and applying severe Sepsis to the virtual patient:
    sepsis = pc.get_conditions().get_sepsis()
    sepsis.get_severity.set_value(0.8)
and
    sepsis = pc.get_conditions().get_sepsis()
    sepsis._severity=SEScalar0To1()
    sepsis._severity._value=0.8 
"""

How_to_edit_environment = """The Pulse Physiology Engine can simulate a customized environment around the virtual patient.
You can configure that environment by first acquire the "SEEnvironmentalConditions" object like this: "env=pc.get_conditions().get_initial_environmental_conditions()",
and then edit the properties of the "SEEnvironmentalConditions" object, which describes the current state of the environment the virtual patient is in.
Here are examples of applying various conditions to the current simulated environment: 
    env = pc.get_conditions().get_initial_environmental_conditions()
    env.get_environmental_conditions().get_air_density().set_value(1.225, MassPerVolumeUnit("kg/m^3"))
    env.get_environmental_conditions().get_ambient_temperature().set_value(33, TemperatureUnit("C"))
    env.get_environmental_conditions().get_respiration_ambient_temperature().set_value(33, TemperatureUnit("C"))
and
    env = pc.get_conditions().get_initial_environmental_conditions()
    env.get_environmental_conditions()._air_density._value=1.225
    env.get_environmental_conditions()._air_density._units=MassPerVolumeUnit("kg/m^3")
    env.get_environmental_conditions()._ambient_temperature._value=33
    env.get_environmental_conditions()._air_density._units=TemperatureUnit("C")
    env.get_environmental_conditions()._respiration_ambient_temperature._value=33
    env.get_environmental_conditions()._respiration_ambient_temperature._units=TemperatureUnit("C")
"""

what_are_enum_and_datatypes = """Enums are special classes that Pulse Physiology Engine(PE) uses as data types that collects all the possible states/value that the corresponding data/property can be, so users can only pick and use one of the states in the Enum to set the value of those properties.
You can create an object of a certain state of a Enum like these examples:
    new_enum=eSide.Left
    new_enum=eBreathState.ExpiratoryHold

The "SEScalar" class are classes of data types used by all scalar properties/data of other objects in Pulse Physiology Engine. All of them have an attribute called "_value" that stores the actual number, while some of them have a second attribute called "_units" that stores the current unit that value is using as objects of a certain subclass of the "SEScalarUnit" class.
The subclasses of "SEScalarUnit" are classes hosting types of available units that should be used for their corresponding "SEScalar" data types.
You can create an object of these units like these examples:
    new_unit=AmountPerTimeUnit("pmol/min")
    new_unit=MassPerAmountUnit("mg/mol")
"""

How_to_use_equipment = """The Pulse Physiology Engine (PE) allow the user to simulate connecting the virtual patient with the following three types of medical equipment:
* Bag Valve Mask (use action of class SEBagValveMask)
* Extracorporeal Membrane Oxygenation (use action of class SEECMO)
* Mechanical Ventilator (use action of class SEMechanicalVentilation)
The user can set up and attach the equipment to the virtual patient by creating action object of the equipment's corresponding class and set its properties with commands like this: equipment.get<property with scalar datatype>.set_value(<scalar value>,<corresponding scalar unit>) and equipment.set<property with enum data dtype>(<corresponding enum state>)."""

Example_BVM = """Here is an example code for setting up the Bag Valve Mask equipment on the virtual patient:
cfg = SEBagValveMaskConfiguration()
cfg.get_configuration().set_connection(eSwitch.On)
pulse.process_action(cfg)
"""

Example_ECMO = """Here is an example code for setting up the Extracorporeal Membrane Oxygenation (ECMO) equipment on the virtual patient:
cfg = SEECMOConfiguration()
settings = cfg.get_settings()
settings.set_inflow_location(eECMO_CannulationLocation.InternalJugular)
settings.set_outflow_location(eECMO_CannulationLocation.RightFemoralVein)
settings.get_oxygenator_volume().set_value(500, VolumeUnit.mL)
settings.get_transfusion_flow().set_value(5, VolumePerTimeUnit.mL_Per_s)
settings.set_substance_compound("Saline")
pulse.process_action(cfg)
"""

Example_MV = """Here is an example code for setting up the mechanical ventilator equipment on the virtual patient:
ventilation = SEMechanicalVentilation()
ventilation.get_flow().set_value(50, VolumePerTimeUnit.mL_Per_s)
ventilation.get_pressure().set_value(.2, PressureUnit.psi)
ventilation.set_state(eSwitch.On)
pulse.process_action(ventilation)
"""


# customize retriver for hybrid search with filter
def generate_filter(target_document_index):
    s = []
    for t in target_document_index:
        s.append(models.FieldCondition(
            key="metadata.source",
            match=models.MatchValue(value=DATA_DIR + file_name[t])  # can decide the files to extra chunks from
        ))
    fil = models.Filter(should=s)
    return fil


class RRF_search(BaseRetriever):
    fetch_k: int
    k: int
    c: QdrantClient
    fi: models.Filter
    sp: FastEmbedSparse
    em: HuggingFaceEmbeddings

    def _get_relevant_documents(
            self, query, run_manager: CallbackManagerForRetrieverRun, collection_name=VECTOR_DB_NAME, alpha=60,
            default_rank=1000,
    ) -> List[Document]:
        query_sparse_vector = self.sp.embed_query([query])
        query_dense_vector = self.em.embed_query(query)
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
        retrived = [Document(page_content=point.payload['page_content'], metadata=point.payload['metadata']) for point
                    in search_result]
        reordering = LongContextReorder()
        reordered_docs = reordering.transform_documents(retrived)
        return reordered_docs


prompt_tempt_int = """The Pulse Physiology Engine is simulating a virtual patient, and the user requested to apply a medical intervention on the virtual patient.
Based on the given context information, answer if the following given medical intervention's effect can be simulated by an Action (action object of a certain subclass under SEAction).
User-requested intervention: {input}

If the user requested intervention is "None", the you should just respond "<action_name>None</action_name>".
If you could not find the Action that can carry out the given medical intervention in the context, you should respond "<action_name>not found</action_name>".
Other wises, you should respond the name of that action in this format: "<action_name>XXX</action_name>".
For example: "<action_name>ThermalApplication</action_name>".
"""

intervention_template = """<intervention>
    <name>{name}</name>
    <method_or_route>{method}</method_or_route>
    <amount_or_dose>{dose}</amount_or_dose>
    <application_frequency_or_length>{frequency}</application_frequency_or_length>
</intervention>"""

prompt_tempt_condition = """The Pulse Physiology Engine is simulating a virtual patient, and the user requested to apply a medical intervention on the virtual patient.
Based on the given context information, you need to answer if the following medical intervention can affect the Conditions(object of subclass under SEPatientCondition) on the virtual patient.
User-requested intervention: {input}

If you fail to find a Condition that can reflec the impact of the medical intervention, you should just respond "<condition_name>None</condition_name>".
Other wise, you should respond the name and the affected attributes of that Condition in this format: 
"<condition_name>XXX</condition_name> <attributes>attribute1:datatype1, attribute2:datatype2, ...</attributes>".

For example:
"<condition_name>chronic_obstructive_pulmonary_disease</condition_name> <attributes>_bronchitis_severity:SEScalar0To1, _emphysema_severities:dict(eLungCompartment:SEScalar0To1)</attributes>"
and
"<condition_name>dehydration</condition_name> <attributes>_severity:SEScalar0To1</attributes>".
"""

prompt_tempt_ins = """The Pulse Physiology Engine is simulating a virtual patient, and the user named a medical inspection to be conducted on the virtual patient.
Based on the given context information, you need to answer if the Pulse Physiology Engine can not request properties corresponding to the following medical inspection by creating a "SEDataRequest" object.
User-requested inspection: {input}

If the Pulse Physiology Engine can not request properties corresponding to the medical inspection, you should respond "<category>None</category>".
If the user's medical inspection is about ECG test, you must just responde "<category>eDataRequest_category.ECG</category>".
Otherwise, you should respond the eDataRequest_category of the "SEDataRequest" object that should be used in this format: "<category>eDataRequest_category.XXX</category>".
For example: "<category>eDataRequest_category.Physiology</category>".
"""

prompt_tempt_que = """The Pulse Physiology Engine is simulating a virtual patient, and the user asked a question about the virtual patient's current status.
Based on the given context information, you need to answer if the following user's question is asking for a scalar property in the Pulse Physiology Engine: 
User's question: {input}

If the user's question is not specifically about a scalar property in the Pulse Physiology Engine, you should just respond "<category>None</category>".
If the user's question is about ECG test, you must just responde "<category>eDataRequest_category.ECG</category>".
Otherwise, you should respond the eDataRequest_category of the "SEDataRequest" object that should be used in this format: "<category>eDataRequest_category.XXX</category>".
For example: "<category>eDataRequest_category.Physiology</category>".
"""

How_to_create_data_request = """The Pulse Physiology Engine allows a large range of data, which describes the virtual patient's (and other relevant entities') current state during a simulation, to be monitored and retrieved by creating "SEDataRequest" objects.
When creating a "SEDataRequest" object, you need to set the 'property' attribute as the name of the data to be monitored. Then depending on the requested data, you may also need to set the 'unit' attribute as a "SEScalarUnit" object that is valid for said data/property.
"""

prompt_tempt_request_param = """To acquire data relevant to this request regarding the virtual patient: 
{request}
The user wants to create a SEDataRequest object of this category: {category}.
As a helpful assistant, you need to respond the correct parameters for this SEDataRequest object in the following format:
<category>eDataRequest_category.XXX</category>
<compartment>XXX</compartment> # fill with None if this property does not relate to a compartment
<action>XXX</action> # fill with None if this property does not relate to an action
<substance>XXX</substance> # fill with None if this property does not relate to a substance
<property>XXX</property>
<datatype>XXX</datatype>
For example:
<category>eDataRequest_category.Action</category>
<compartment>LeftKidney</compartment>
<action>Hemorrhage</action>
<substance>None</substance>
<property>TotalBloodLost</property>
<datatype>SEScalarVolume</datatype>
Note that to create a "SEDataRequest" object, you need to set the 'property' parameters as the name of the property to be monitored. Then you will need to set the 'datatype' parameters as the datatype of said property.
"""

How_to_creat_action = """
The Pulse Physiology Engine allows users to apply a wide range of Actions to the virtual patient, to the environment surrounding the virtual patient, and to the equipment used on the virtual patient. Their effects are controlled by setting the various properties of each specific actions.
Users can create a new action (object of a subclass under "SEAction" class) like this: new_action = <class name of the action>(). For example: hemorrhage = SEHemorrhage() and arrhythmia = SEArrhythmia().
Note that the class name to use when creating an action is to add 'SE' before the action's name (one used in creating "SEDataRequest" objects). For instance, action "AcuteStress"'s class name is SEAcuteStress.

After creating the new action object, you need to edit/set the various properties/attributes of the action object before letting PE process the action. The action's properties in general can be edited in this manner:
"new_action.<attribute name converted from property name>._value=new_value"; "new_action.<attribute name converted from property name>._units=new_unit" (not needed for unitless values).

To be more specific, while the property name (one used in creating "SEDataRequest" objects) is in this format: "AbbCddEff", where A, C, and E represents uppercase letters and b,d,and f represents lowercase ones, then the attribute name should be like this: "_abb_cdd_eff".
For example, if the original property name is "ArterialOxygenContent", then the attribute name to use when editing should be "_arterial_oxygen_content"."""

prompt_tempt_action_param = """The user wants to create a {action} Action that should exactly reflect the medical intervention.
As a helpful assistant, you need to gather and output all the properties with their datatypes of the given Action.

You must respond in the following structure:
"<properties>property1:datatype1, property2:datatype2, ...</properties>"

For example, for action LeftOpenTensionPneumothorax:
"<properties>Severity:SEScalar0To1, _type:eGate, _side:eSide</properties>".
"""

LLM_guess_query = """As an educational and professional virtual patient assistant, you will respond to the user's queries about a virtual patient simulated in a physiology engine according to the engine's output. 
Here are the current active events happening on the virtual patient: {eve}
Here is the main medical condition of the virtual patient: {condition}
Here are the demographics info of the virtual patient:
<demographics>
    <age>44</age>
    <gender range="Male/Female">Male</gender>
    <ethnicity>European</ethnicity>
</demographics>
Here are the current data extracted from the engine:
{data}

The user inputs the following medical question for the virtual patient:
User's input: {request}

You should produce a sensible answer to the user's medical question, based on the given information of the virtual patient.
If the available context information does not include a clear answer, you can make realistic assumptions about the virtual patient to produce a reasonable response.
You must output your response like this example: "<answer>The patient is currently feeling very dizzy.</answer>".
You must not use any code for the response!
"""

LLM_interpret_engine = """As an educational and professional virtual patient assistant, you will interpret and report the current state of a virtual patient being simulated in a physiology engine according to the engine's output.
Here are the current active events happening in the virtual patient: {eve}
Here is the main medical condition of the virtual patient: {condition}
Here are the demographics info of the virtual patient:
<demographics>
    <age>44</age>
    <gender range="Male/Female">Male</gender>
    <ethnicity>European</ethnicity>
</demographics>
Here are the current data extracted from the engine:
{data} 

With the information above, you should report the current state of virtual patient with proper medical terminology in the following structure:
<state>
    <medical_symptoms description="abnormalities currently or were experienced by virtual patient">XXX</medical_symptoms>
    <medical_signs description="observable indications of medical conditions on virtual patient">XXX</medical_signs>
    <nursing_observations>
        <body_temperature unit="degree Celsius">XXX</body_temperature>
        <respiratory_rate unit="per minute">XXX</respiratory_rate>
        <heart_rate unit="per minute">XXX</heart_rate>
        <AVPU_scale range="one of Alert/Verbal/Pain/Unresponsive">XXX</AVPU_scale>
        <systolic_arterial_pressure unit="mmHg">XXX</systolic_arterial_pressure>
        <diastolic_arterial_pressure unit="mmHg">XXX</diastolic_arterial_pressure>
    </nursing_observations>
</state>

For example:
<state>
    <medical_symptoms description="abnormalities currently or were experienced by virtual patient">The patient is feeling painful and more light headed.</medical_symptoms>
    <medical_signs description="observable indications of medical conditions on virtual patient">They look more unwell and they are less responsive. The laceration on the left arm continues bleeding.</medical_signs>
    <nursing_observations>
        <body_temperature unit="degree Celsius">35.5</body_temperature>
        <respiratory_rate unit="per minute">32</respiratory_rate>
        <heart_rate unit="per minute">120</heart_rate>
        <AVPU_scale range="one of Alert/Verbal/Pain/Unresponsive">Pain</AVPU_scale>
        <systolic_arterial_pressure unit="mmHg">86</systolic_arterial_pressure>
        <diastolic_arterial_pressure unit="mmHg">44</diastolic_arterial_pressure>
    </nursing_observations>
</state>

You must output your concise and accurate report of the virtual patient's current state in the given structure!
You must not write any code in your response!
"""

LLM_interpret_ins = """As an educational and professional virtual patient assistant, you will respond to the user's queries about a virtual patient simulated in a physiology engine according to the engine's output. 
Here are the current active events happening on the virtual patient: {eve}
Here is the main medical condition of the virtual patient: {condition}
Here are the demographics info of the virtual patient:
<demographics>
    <age>44</age>
    <gender range="Male/Female">Male</gender>
    <ethnicity>European</ethnicity>
</demographics>
Here are the current data extracted from the engine:
{data}

The user inputs the following medical inspection or question for the virtual patient:
User's input: {request}

You should produce a report to the user's medical inspection or question, based on the given information of the virtual patient.
You must output your response like this example: "<answer>The patient's Complete Blood Count test shows abnormally high RBC.</answer>".
You must not write any code in your response!
"""

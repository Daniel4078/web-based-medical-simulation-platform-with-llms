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

You must not generate code solution! You do not need to explain your solution!
If the context given does not contain the information you need, you just need to say that.
You must not make up an answer! <|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n"""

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
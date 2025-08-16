# MSc Computing individual project web-based medical simulation platform with LLMs


Below is a (lucidchart) link to a flowchart of the events that users typically would go through when using this medical simulation platform web application and what would the system do in the process. Please review, edit and write down notes if there is any comments, ideas or questions about the presented design of the system.
https://lucid.app/lucidchart/dec819b3-e610-42e5-99e1-e5b2e6cd454c/edit?viewport_loc=-58%2C224%2C2348%2C1037%2C0_0&invitationId=inv_ad267e1e-25dd-4991-bb83-0c342d990ce7


Here is a (lucidchart) link to a venn diagram showing the potential 2 types of user roles and the similarity and difficulties of the actions they can do and privileges they have. Same as above, feel free to make changes and leave comments.
https://lucid.app/lucidchart/69402995-2016-43d9-98cc-8b058e00c4d7/edit?viewport_loc=-516%2C-14%2C2791%2C1233%2C0_0&invitationId=inv_052477bc-2baf-477d-a3f0-ca60426bfc09


The charts above are largely deprecated due to 1 team member leaving this project.

This is a (lucidchart) link to a gantt chart showing the plan of the project a rough timeline with milestone.
https://lucid.app/lucidchart/9fdaf5ba-8bc0-4162-82f9-14462163ac13/edit?viewport_loc=-2052%2C801%2C1735%2C766%2C0_0&invitationId=inv_32a7c3a4-3c06-46bc-a9cc-907aa6f32be5


"interactive.py": allows the user to go through the whole process from designing the initial state of the virtual patient, 
to interacting with the virtual patient through various commands, by chatting with the LLM model with pure text in real time in command line.

"Hybridtests.py" and "LLMvsPEtests.py": code that runs the two method with fixed scenarios and collect data to analze the quality of the agents.

"main.py": the prototype version of the pure LLM agent that allow users to interact with the virtual patient agent through typing in command line.

"collectdata.py": discarded (would take too long+no practical way to evaluate correctness) code preparing to correct ground truth datasets for finetuning the LLM model for the pure LLM agent task.

"old_patient_profiles.py": unused (no enough time or computation resource) code that store complex patient initial profiles in xlsx files to be used later for training.

"temp.py": testing ground used for checking the functionalities and hidden behaviors of the Pulse Physiology Engine.

"RAGtests.py": testing ground used to try out prototype implementations of the RAG part of the hybird agent.

"create_vector_db.py": code that reads the Pulse txt documents in RAG/data to chunk and store them as vectors for RAG.

Please go through the steps below to set up the environment:
1. unzip the "unslothenv.zip" (https://drive.google.com/file/d/1Ih8U32rcuc2j5rDg0HSaPwKyjioBpacH/view?usp=sharing) to get the folder containing the python virtual environment "unslothenv". It contains all the libraries needed to run the code, though you need external cuda 12.4.0 support.
2. download LLM model grimjim/HuatuoSkywork-o1-Llama-3.1-8B through commandline **_to a local folder named "HuatuoSkywork" on the same level of this repo's folder_**: `$ hf download grimjim/HuatuoSkywork-o1-Llama-3.1-8B --local-dir HuatuoSkywork`
2. download the RAG dense embedder NeuML/pubmedbert-base-embeddings through commandline **_to a local folder named "PubMedBERT_Embed" on the same level of this repo's folder_**: `$ hf download NeuML/pubmedbert-base-embeddings --local-dir PubMedBERT_Embed`
3. download the RAG sparse embedder Qdrant/bm25 through commandline **_to a local folder named "BM25" on the same level of this repo's folder_**: `$ hf download Qdrant/bm25 --local-dir BM25`
4. set up Pulse Physiological engine by pulling from the integration branch (https://gitlab.kitware.com/physiology/engine/-/tree/integration?ref_type=heads). Then follow the build guide there to use cmake to build the local engine (expecting linux system, start from the folder that contain the repo folder):
`$ mkdir Pulse
$ cd Pulse
$ git clone https://gitlab.kitware.com/physiology/engine
$ git checkout -b integration
$ pip install -r engine/requirements.txt 
$ mkdir builds
$ cd builds
$ cmake -DCMAKE_BUILD_TYPE:STRING=Release -DPulse_PYTHON_API:BOOL=ON   ../engine
$ make -j4`
5. generate the Qdrant vector database for retrival by running the "create_vector_db.py" in the RAG folder.

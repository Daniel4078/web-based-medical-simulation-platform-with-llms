# MSc Computing individual project web-based medical simulation platform with LLMs


Below is a (lucidchart) link to a flowchart of the events that users typically would go through when using this medical simulation platform web application and what would the system do in the process. Please review, edit and write down notes if there is any comments, ideas or questions about the presented design of the system.
https://lucid.app/lucidchart/dec819b3-e610-42e5-99e1-e5b2e6cd454c/edit?viewport_loc=-58%2C224%2C2348%2C1037%2C0_0&invitationId=inv_ad267e1e-25dd-4991-bb83-0c342d990ce7


Here is a (lucidchart) link to a venn diagram showing the potential 2 types of user roles and the similarity and difficulties of the actions they can do and privileges they have. Same as above, feel free to make changes and leave comments.
https://lucid.app/lucidchart/69402995-2016-43d9-98cc-8b058e00c4d7/edit?viewport_loc=-516%2C-14%2C2791%2C1233%2C0_0&invitationId=inv_052477bc-2baf-477d-a3f0-ca60426bfc09


The charts above are largely deprecated due to 1 team member leaving this project.

This is a (lucidchart) link to a gantt chart showing the plan of the project a rough timeline with milestone.
https://lucid.app/lucidchart/9fdaf5ba-8bc0-4162-82f9-14462163ac13/edit?viewport_loc=-2052%2C801%2C1735%2C766%2C0_0&invitationId=inv_32a7c3a4-3c06-46bc-a9cc-907aa6f32be5


To run "interactive.py" (which allows the user to go through the whole process from designing the initial state of the virtual patient, 
to interacting with the virtual patient through various commands, by chatting with the LLM model with pure text in real time in command line), 
please go through the steps below to set up the environment:
1. unzip from "unslothenv.zip" in the repo and activate the python virtual environment "unslothenv". Or install unsloth youself by following the guidance on https://docs.unsloth.ai/get-started/installing-+-updating/pip-install
2. download model weight of grimjim/HuatuoSkywork-o1-Llama-3.1-8B through commandline **_to a local folder named "HuatuoSkywork" on the same level of this repo's folder_**: `huggingface-cli download grimjim/HuatuoSkywork-o1-Llama-3.1-8B --local-dir HuatuoSkywork`
3. run "interactive.py" in the active virtual environment like: `python interactive.py`
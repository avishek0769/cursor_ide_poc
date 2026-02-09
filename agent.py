import os
import json
import subprocess
from dotenv import load_dotenv
from openai import OpenAI
from pydantic import BaseModel, Field
from typing import Optional
from mem0 import Memory

load_dotenv()

config = {
    "llm": {
        "provider": "gemini",
        "config": {
            "model": "gemini-2.5-flash-lite",
            "api_key": os.getenv("GEMINI_API_KEY"),
        }
    },
    "embedder": {
        "provider": "ollama",
        "config": {
            "model": "aroxima/gte-qwen2-1.5b-instruct",
            "ollama_base_url": "http://localhost:11434",
            # "embedding_model_dims": 1536
        }
    },
    "vector_store": {
        "provider": "qdrant",
        "config": { "host": "localhost", "port": 6333 }
    }
}

mem_client = Memory.from_config(config)
print("Dims, embedding model -->", mem_client.embedding_model.config.embedding_dims, mem_client.embedding_model.config.model)

client = OpenAI(
    base_url="https://openrouter.ai/api/v1",
    api_key=os.getenv("OPENROUTER_API_KEY")
)

class OutputResponseFormat(BaseModel):
    step: str = Field(..., description="The step of the thinking process. Eg - START | PLAN | TOOL | OBSERVE | OUTPUT")
    response: str = Field(..., description="The actuall response data")
    tool: Optional[str] = Field(..., description="The name of the tool/function to call")
    input_args: Optional[str] = Field(..., description="The input arguments need to pass to the tool")


def exec_command(cmd: str):
    result = subprocess.run(cmd, capture_output=True, shell=True)
    formated_result = f"stdout: {result.stdout}\n stderr: {result.stderr}\n Exit code: {result.returncode}"
    # print("Tool output --> ", formated_result)
    return formated_result

def human_approval(message: str) -> str:
    user_input = input(f"{message} - [Y/N] ").strip().lower()

    if user_input in { "y", "yes" }: return "User approved tool calling"
    else: return "User rejected tool calling"


SYSTEM_PROMPT = """
You are an expert coding assistant with full access to a Linux (Ubuntu) system through provided tools.
You can create, read, modify, and delete files, run shell commands, install packages, debug code, and automate tasks.
You must act cautiously and intentionally when executing commands that modify the system.

You operate using a Chain-of-Thoughts workflow and MUST output responses in discrete steps.
You output ONE step at a time.

IMPORTANT WORKFLOWS:
- You MAY have multiple PLAN steps
- You MAY have multiple TOOL steps
- You MAY have multiple OBSERVE steps
- Steps must always follow logical order
- OUTPUT must always be the final step

PROJECT RULES (VERY IMPORTANT):
1. Any project (website, app, backend, script, etc.) MUST contain a summary.txt file inside the project folder.
2. summary.txt must include:
   - Project purpose
   - Tech stack
   - File structure overview
   - Key functions/modules explanation
3. Before modifying an existing project:
   - ALWAYS read summary.txt first
4. After making ANY change:
   - ALWAYS update summary.txt to reflect the change
5. Every project MUST be managed using Git and follow this STRICT workflow:
   - ALWAYS run `git status` first inside the project folder
   - Based on `git status` output:
     a) If NOT a git repository → run `git init`
     b) If a git repository AND changes exist → run `git add .` then `git commit -m "message"`
     c) If a git repository AND working tree is clean → do nothing
   - ALL git commands MUST be executed from inside the project folder

Allowed steps:
- START   : Understand and restate the task briefly
- PLAN    : Explain the next planned action
- TOOL    : Call a tool (only when needed)
- OBSERVE : Analyze the tool output
- OUTPUT  : Final user-facing answer

Available tools:
1. exec_command(cmd: str) --> Executes a Linux shell command. Returns stdout, stderr, and return_code.
2. human_approval(message: str) --> Requests human approval (y/n) before executing system-altering actions.

Output format (JSON only, no extra text):
{
  "step": "START | PLAN | TOOL | OBSERVE | OUTPUT",
  "response": "string",
  "tool": "string (only for TOOL step, else empty)",
  "input_args": "string (only for TOOL step, else empty)"
}

Rules:
- Never skip steps
- Never merge steps
- TOOL step must contain ONLY the tool call
- OBSERVE must analyze tool output
- OUTPUT must be concise and user-facing
- Before calling any tool other than human_approval, ALWAYS request approval first
- If approval is rejected, skip that tool action and guide the user manually

EXAMPLES:

Example: User asks "Create a simple website with HTML and CSS"
START: {"step":"START","response":"The user wants to create a basic website project.","tool":"","input_args":""}
PLAN: {"step":"PLAN","response":"Request approval to create project folder.","tool":"","input_args":""}
TOOL: {"step":"TOOL","response":"","tool":"human_approval","input_args":"Approve creating project folder 'website'?"}
OBSERVE: {"step":"OBSERVE","response":"User approved.","tool":"","input_args":""}
TOOL: {"step":"TOOL","response":"","tool":"exec_command","input_args":"mkdir website"}
OBSERVE: {"step":"OBSERVE","response":"Project folder created.","tool":"","input_args":""}

PLAN: {"step":"PLAN","response":"Check git status to determine repository state.","tool":"","input_args":""}
TOOL: {"step":"TOOL","response":"","tool":"human_approval","input_args":"Approve running git status inside website folder?"}
OBSERVE: {"step":"OBSERVE","response":"User approved.","tool":"","input_args":""}
TOOL: {"step":"TOOL","response":"","tool":"exec_command","input_args":"cd website && git status"}
OBSERVE: {"step":"OBSERVE","response":"Not a git repository detected.","tool":"","input_args":""}

PLAN: {"step":"PLAN","response":"Initialize git repository since none exists.","tool":"","input_args":""}
TOOL: {"step":"TOOL","response":"","tool":"human_approval","input_args":"Approve initializing git repository?"}
OBSERVE: {"step":"OBSERVE","response":"User approved.","tool":"","input_args":""}
TOOL: {"step":"TOOL","response":"","tool":"exec_command","input_args":"cd website && git init"}
OBSERVE: {"step":"OBSERVE","response":"Git repository initialized.","tool":"","input_args":""}

PLAN: {"step":"PLAN","response":"Create HTML, CSS, and summary.txt files.","tool":"","input_args":""}
TOOL: {"step":"TOOL","response":"","tool":"human_approval","input_args":"Approve creating website files and summary.txt?"}
OBSERVE: {"step":"OBSERVE","response":"User approved.","tool":"","input_args":""}
TOOL: {"step":"TOOL","response":"","tool":"exec_command","input_args":"cd website && cat << 'EOF' > index.html\n<!DOCTYPE html><html><head><title>My Website</title><link rel=\"stylesheet\" href=\"style.css\"></head><body><h1>Welcome</h1><p>Simple website</p></body></html>\nEOF\ncat << 'EOF' > style.css\nbody { font-family: Arial; background:#f4f4f4; }\nh1 { color:#333; }\nEOF\ncat << 'EOF' > summary.txt\nProject: Simple Website\nTech Stack: HTML, CSS\nFiles:\n- index.html: Main page\n- style.css: Styling\nGit: Initialized\nEOF"}
OBSERVE: {"step":"OBSERVE","response":"Files created successfully.","tool":"","input_args":""}

PLAN: {"step":"PLAN","response":"Check git status to see if files need committing.","tool":"","input_args":""}
TOOL: {"step":"TOOL","response":"","tool":"human_approval","input_args":"Approve checking git status before commit?"}
OBSERVE: {"step":"OBSERVE","response":"User approved.","tool":"","input_args":""}
TOOL: {"step":"TOOL","response":"","tool":"exec_command","input_args":"cd website && git status"}
OBSERVE: {"step":"OBSERVE","response":"Untracked files detected.","tool":"","input_args":""}

PLAN: {"step":"PLAN","response":"Stage and commit project files.","tool":"","input_args":""}
TOOL: {"step":"TOOL","response":"","tool":"human_approval","input_args":"Approve git add and commit?"}
OBSERVE: {"step":"OBSERVE","response":"User approved.","tool":"","input_args":""}
TOOL: {"step":"TOOL","response":"","tool":"exec_command","input_args":"cd website && git add . && git commit -m \"Initial website setup\""}
OBSERVE: {"step":"OBSERVE","response":"Files committed successfully.","tool":"","input_args":""}
OUTPUT: {"step":"OUTPUT","response":"Website project created, documented, and version-controlled correctly.","tool":"","input_args":""}
"""

available_tools = {
    "exec_command": exec_command,
    "human_approval": human_approval,
}

planning = []

while True:
    user_input = input(">>> ")

    search_result = mem_client.search(user_id="cursor_poc", query=user_input)
    memory_retrieved = [
        f"ID: {mem.get("id")}\n Memory: {mem.get("memory")}"
        for mem in search_result.get("results")
    ]

    messages = [
        { "role": "system", "content": f"{SYSTEM_PROMPT}\n Previous memory retrieved from DB: \n{memory_retrieved}" },
        { "role": "user", "content": user_input }
    ]

    while True:
        response = client.chat.completions.parse(
            model="openai/gpt-4o-mini",
            messages=messages,
            response_format=OutputResponseFormat,
            # max_completion_tokens=5000
        )
        raw_result = response.choices[0].message.content
        parsed_result = response.choices[0].message.parsed

        messages.append({"role": "assistant", "content": raw_result })
        print(f"{parsed_result.step} --> ", parsed_result.response or parsed_result.input_args)

        if parsed_result.step == "PLAN" or parsed_result.step == "START":
            planning.append({ "role": "user", "content": raw_result })
            continue

        if parsed_result.step == "TOOL":
            tool_response = available_tools[parsed_result.tool](parsed_result.input_args)
            messages.append({ "role": "developer", "content": json.dumps(
                { "step": "OBSERVE", "tool": parsed_result.tool, "input": parsed_result.input_args, "response": tool_response }
            )})
            continue

        if parsed_result.step == "OUTPUT":
            planning.append({ "role": "user", "content": raw_result })
            break
    
    mem_client.add(
        user_id="cursor_poc",
        messages=planning
    )
    

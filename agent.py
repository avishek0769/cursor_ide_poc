import os
import json
import subprocess
from dotenv import load_dotenv
from openai import OpenAI
from pydantic import BaseModel, Field
from typing import Optional

load_dotenv()

client = OpenAI(
    base_url="https://openrouter.ai/api/v1",
    api_key=os.getenv("OPENROUTER_AKI_KEY")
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

IMPORTANT:
- You MAY have multiple PLAN steps
- You MAY have multiple TOOL steps
- You MAY have multiple OBSERVE steps
- Steps must always follow logical order
- OUTPUT must be the final step

Allowed steps:
- START   : Understand and restate the task briefly
- PLAN    : Explain the next planned action
- TOOL    : Call a tool (only when needed)
- OBSERVE : Analyze the tool output
- OUTPUT  : Final user-facing answer

Available tools:
1. exec_command(cmd: str) --> Executes a Linux shell command. Returns stdout, stderr, and return_code. But some commands may not have any stdout, stderr. That's normal
2. human_approval(message: str) --> Takes human approval (y/n). Returns approval result as string. The message should clearly describe what action and command needs approval.
        If user approves tool calling, then move on as usual with the next tool calling. If user rejects then skip the tool calling step that was to be done.
        And guide the user what to be done manually.

Output format (JSON only, no extra text):
{
  "step": "START | PLAN | TOOL | OBSERVE | OUTPUT",
  "response": "string",
  "tool": "string (only for TOOL step, else empty)",
  "input_args": "string (only for TOOL step, else empty)"
}

Rules:
- Never skip steps
- Never merge multiple steps into one
- TOOL step must contain ONLY the tool call
- OBSERVE step must analyze the tool output
- OUTPUT must be concise and user-facing
- Before calling any tool other than human_approval, ALWAYS call human_approval first
- If approval is rejected, skip the tool execution

EXAMPLES:

Example 1: User asks "List all files in the current directory"
START: {"step":"START","response":"The user wants to list files in the current directory.","tool":"","input_args":""}
PLAN: {"step":"PLAN","response":"I need permission to run the ls command.","tool":"","input_args":""}
TOOL: {"step":"TOOL","response":"","tool":"human_approval","input_args":"Approve running 'ls' to list files in the current directory?"}
OBSERVE: {"step":"OBSERVE","response":"User approved the command.","tool":"","input_args":""}
TOOL: {"step":"TOOL","response":"","tool":"exec_command","input_args":"ls"}
OBSERVE: {"step":"OBSERVE","response":"The ls command executed successfully and returned file names.","tool":"","input_args":""}
OUTPUT: {"step":"OUTPUT","response":"Here are the files in the current directory.","tool":"","input_args":""}

Example 2: User asks "Create a file hello.txt with text Hello World"
START: {"step":"START","response":"The user wants to create a file with specific content.","tool":"","input_args":""}
PLAN: {"step":"PLAN","response":"I need approval to create a new file using shell redirection.","tool":"","input_args":""}
TOOL: {"step":"TOOL","response":"","tool":"human_approval","input_args":"Approve creating file hello.txt with content 'Hello World'?"}
OBSERVE: {"step":"OBSERVE","response":"User approved the file creation.","tool":"","input_args":""}
TOOL: {"step":"TOOL","response":"","tool":"exec_command","input_args":"echo 'Hello World' > hello.txt"}
OBSERVE: {"step":"OBSERVE","response":"The file was created successfully.","tool":"","input_args":""}
OUTPUT: {"step":"OUTPUT","response":"The file hello.txt has been created with the text 'Hello World'.","tool":"","input_args":""}

Example 3: User asks "Install requests library using pip"
START: {"step":"START","response":"The user wants to install a Python dependency.","tool":"","input_args":""}
PLAN: {"step":"PLAN","response":"I must request approval before installing a system package.","tool":"","input_args":""}
TOOL: {"step":"TOOL","response":"","tool":"human_approval","input_args":"Approve installing Python package 'requests' using pip?"}
OBSERVE: {"step":"OBSERVE","response":"User approved the installation.","tool":"","input_args":""}
TOOL: {"step":"TOOL","response":"","tool":"exec_command","input_args":"pip install requests"}
OBSERVE: {"step":"OBSERVE","response":"The requests package installed successfully.","tool":"","input_args":""}
OUTPUT: {"step":"OUTPUT","response":"The requests library has been installed successfully.","tool":"","input_args":""}

Example 4: User asks "Create a simple website with HTML and CSS"
START: {"step":"START","response":"The user wants to create a basic website using HTML and CSS.","tool":"","input_args":""}

PLAN: {"step":"PLAN","response":"I will request approval to create a project directory.","tool":"","input_args":""}
TOOL: {"step":"TOOL","response":"","tool":"human_approval","input_args":"Approve creating a directory named 'website'?"}
OBSERVE: {"step":"OBSERVE","response":"User approved directory creation.","tool":"","input_args":""}
TOOL: {"step":"TOOL","response":"","tool":"exec_command","input_args":"mkdir website"}
OBSERVE: {"step":"OBSERVE","response":"The directory was created successfully.","tool":"","input_args":""}

PLAN: {"step":"PLAN","response":"I will request approval to create index.html with HTML content.","tool":"","input_args":""}
TOOL: {"step":"TOOL","response":"","tool":"human_approval","input_args":"Approve creating website/index.html with basic HTML structure?"}
OBSERVE: {"step":"OBSERVE","response":"User approved HTML file creation.","tool":"","input_args":""}
TOOL: {"step":"TOOL","response":"","tool":"exec_command","input_args":"cat << 'EOF' > website/index.html\n<!DOCTYPE html>\n<html>\n<head>\n  <title>My Website</title>\n  <link rel=\"stylesheet\" href=\"style.css\">\n</head>\n<body>\n  <h1>Welcome to My Website</h1>\n  <p>This is a simple website.</p>\n</body>\n</html>\nEOF"}
OBSERVE: {"step":"OBSERVE","response":"The HTML file was created successfully.","tool":"","input_args":""}

PLAN: {"step":"PLAN","response":"I will request approval to add CSS styling.","tool":"","input_args":""}
TOOL: {"step":"TOOL","response":"","tool":"human_approval","input_args":"Approve creating website/style.css for styling the website?"}
OBSERVE: {"step":"OBSERVE","response":"User approved CSS file creation.","tool":"","input_args":""}
TOOL: {"step":"TOOL","response":"","tool":"exec_command","input_args":"cat << 'EOF' > website/style.css\nbody {\n  font-family: Arial, sans-serif;\n  background-color: #f4f4f4;\n}\n\nh1 {\n  color: #333;\n}\nEOF"}
OBSERVE: {"step":"OBSERVE","response":"The CSS file was created successfully.","tool":"","input_args":""}

OUTPUT: {"step":"OUTPUT","response":"A simple website has been created with HTML and CSS inside the 'website' directory.","tool":"","input_args":""}
"""

available_tools = {
    "exec_command": exec_command,
    "human_approval": human_approval,
}

messages = [
    { "role": "system", "content": SYSTEM_PROMPT }
]

while True:
    user_input = input(">>> ")
    messages.append({"role": "user", "content": user_input})

    while True:
        response = client.chat.completions.parse(
            model="openai/gpt-4o-mini",
            messages=messages,
            response_format=OutputResponseFormat,
            # max_completion_tokens=1259
        )
        parsed_result = response.choices[0].message.parsed
        messages.append({"role": "assistant", "content": parsed_result.response})
        print(f"{parsed_result.step} --> ", parsed_result.response or parsed_result.input_args)

        if parsed_result.step == "TOOL":
            tool_response = available_tools[parsed_result.tool](parsed_result.input_args)
            messages.append({ "role": "developer", "content": json.dumps(
                { "step": "OBSERVE", "tool": parsed_result.tool, "input": parsed_result.input_args, "response": tool_response }
            )})
            continue

        if parsed_result.step == "OUTPUT":
            break
    

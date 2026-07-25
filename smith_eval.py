import os
from dotenv import load_dotenv
from langsmith import evaluate, Client

# 强制加载 .env
load_dotenv(override=True)
from agent.react_agent import ReactAgent

from langsmith import evaluate, Client

# 1. Create and/or select your dataset
client = Client()
dataset_name = "test-agent"

def call_agent(inputs: dict) -> dict:
    agent = ReactAgent()
    question = inputs["question"]
    full_response = ""
    for chunk in agent.execute_stream(question):
        full_response += chunk
    return {"output": full_response}

# 2. Define an evaluator
def exact_match(outputs: dict, reference_outputs: dict) -> bool:
    return outputs == reference_outputs

# 3. Run an evaluation
# For more info on evaluators, see: https://docs.langchain.com/langsmith/evaluation-concepts
evaluate(
    call_agent,
    data=dataset_name,
    evaluators=[exact_match],
    experiment_prefix="test-agent experiment"
)
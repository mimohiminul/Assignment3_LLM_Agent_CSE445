# react_agent.py — Local ReAct agent (Ollama + llama3.2:3b) with self-healing tool execution
#
# Usage:
#   python -u react_agent.py                      -> default task from the assignment (breast_cancer)
#   python -u react_agent.py "your own question"   -> custom task
#   python -u react_agent.py --heal-demo           -> runs the 3 self-healing scenarios without the LLM
import re
import sys
import json
import time
import inspect
import requests
from ml_tools import AVAILABLE_TOOLS

OLLAMA_URL = "http://127.0.0.1:11434/api/generate"
MODEL_NAME = "llama3.2:3b"
MAX_RETRIES = 2            # how many times the agent may auto-correct and re-run one tool call

SYSTEM_PROMPT = """You are an expert Autonomous Machine Learning Assistant.
You solve machine learning problems by thinking step-by-step and invoking external tools.
Datasets: "iris", "wine", "breast_cancer".
You have access to the following tools:
1. load_dataset_summary(dataset_name: str) -> JSON summary of dataset.
2. train_sklearn_model(dataset_name: str, model_type: str, test_size: float = 0.2) -> JSON test/CV scores.
   model_type must be one of: "decision_tree", "logistic_regression", "random_forest".
3. train_pytorch_mlp(dataset_name: str, hidden_dim: int = 32, epochs: int = 50, lr: float = 0.01) -> JSON PyTorch metrics.
4. tune_hyperparameters(dataset_name: str, model_type: str = "svc", search: str = "grid", cv: int = 5, n_iter: int = 20) -> best hyperparameters.
   model_type: "svc" or "decision_tree". search: "grid" (GridSearchCV) or "random" (RandomizedSearchCV).
5. feature_engineering_pipeline(dataset_name: str, method: str = "pca", n_components: int = 5, cv: int = 5) -> reduced-feature model scores.
   method: "pca" (Principal Component Analysis) or "sfs" (Sequential Feature Selection).
6. train_deep_pytorch(dataset_name: str, hidden_dims: list = [64, 32], dropout: float = 0.3, epochs: int = 60, lr: float = 0.01, batch_size: int = 32, scheduler: str = "step") -> deep network metrics.
   scheduler: "step", "plateau" or "cosine". The network uses BatchNorm1d and Dropout.

To use a tool, you MUST strictly use this format:
Thought: Describe your reasoning about what to do next.
Action: tool_name
Action Input: {"param_name": "value"}

When you have gathered all necessary observations, format your output as:
Thought: I have gathered all necessary experimental data.
Final Answer: Your comprehensive analytical response.

Call only ONE tool per response, then stop and wait for the Observation.
Never invent Observation results yourself. Only report numbers that appear in an Observation.
If an Observation contains an error, fix the Action Input and try again.

Begin!
"""


# =====================================================================
# 1. Talking to the local LLM
# =====================================================================
def query_local_llm(prompt: str):
    """Sends the prompt to Ollama. Returns (text, stats) where stats holds latency numbers."""
    payload = {
        "model": MODEL_NAME,
        "prompt": prompt,
        "stream": False,
        "options": {"temperature": 0.1, "stop": ["Observation:"], "num_ctx": 8192}
    }
    start = time.time()
    response = requests.post(OLLAMA_URL, json=payload, timeout=900)
    latency = time.time() - start
    if response.status_code != 200:
        raise RuntimeError(f"Ollama error: {response.text}")
    body = response.json()
    # Ollama reports its internal timings in nanoseconds
    gen_tokens = body.get("eval_count", 0)
    gen_seconds = body.get("eval_duration", 0) / 1e9
    stats = {
        "latency_s": round(latency, 2),
        "prompt_tokens": body.get("prompt_eval_count", 0),
        "generated_tokens": gen_tokens,
        "tokens_per_s": round(gen_tokens / gen_seconds, 2) if gen_seconds > 0 else None,
        "load_s": round(body.get("load_duration", 0) / 1e9, 2),
    }
    print(f"[LLM latency: {latency:.2f} s | prompt {stats['prompt_tokens']} tok | "
          f"generated {gen_tokens} tok | {stats['tokens_per_s']} tok/s]")
    return body.get("response", ""), stats


# =====================================================================
# 2. Parsing the LLM output (Action / Action Input)
# =====================================================================
def parse_action_input(raw: str):
    """json.loads with light repair of common small-model mistakes
    (single quotes, Python True/False/None, trailing commas)."""
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        fixed = raw.replace("'", '"')
        fixed = re.sub(r"\bTrue\b", "true", fixed)
        fixed = re.sub(r"\bFalse\b", "false", fixed)
        fixed = re.sub(r"\bNone\b", "null", fixed)
        fixed = re.sub(r",\s*([}\]])", r"\1", fixed)        # remove trailing commas
        return json.loads(fixed)                              # may still raise -> caller handles


# =====================================================================
# 3. Self-healing: classify the error, propose corrected arguments, retry
# =====================================================================
MODEL_ALIASES = {
    "randomforest": "random_forest", "randomforestclassifier": "random_forest", "rf": "random_forest",
    "decisiontree": "decision_tree", "decisiontreeclassifier": "decision_tree", "dt": "decision_tree",
    "tree": "decision_tree",
    "logisticregression": "logistic_regression", "logreg": "logistic_regression",
    "svm": "svc", "supportvectormachine": "svc", "supportvectorclassifier": "svc",
}
DATASET_ALIASES = {"breastcancer": "breast_cancer", "cancer": "breast_cancer",
                   "wisconsin": "breast_cancer", "winequality": "wine"}
VALID_VALUES = {
    "train_sklearn_model": {"model_type": ["decision_tree", "logistic_regression", "random_forest"]},
    "tune_hyperparameters": {"model_type": ["svc", "decision_tree"], "search": ["grid", "random"]},
    "feature_engineering_pipeline": {"method": ["pca", "sfs"]},
    "train_deep_pytorch": {"scheduler": ["step", "plateau", "cosine"]},
}
SAFE_DEFAULTS = {"cv": 5, "dropout": 0.3, "batch_size": 32, "scheduler": "step",
                 "search": "grid", "method": "pca", "test_size": 0.2}


def classify_error(message: str) -> str:
    """Maps an error message to one of the three error families of Task 2.3."""
    msg = message.lower()
    if "nan" in msg or ("inf" in msg and "loss" in msg):
        return "nan_loss"
    if "shape" in msg or "mismatch" in msg or "n_components" in msg or "features" in msg:
        return "shape_mismatch"
    if ("unexpected keyword" in msg or "invalid" in msg or "unsupported" in msg
            or "not found" in msg or "unknown" in msg):
        return "invalid_parameter"
    return "unknown"


def propose_fix(tool_name: str, kwargs: dict, error_type: str, message: str):
    """Returns (new_kwargs, description) or None if no automatic fix is known."""
    new = dict(kwargs)

    if error_type == "nan_loss" and "lr" in new:
        new["lr"] = min(float(new["lr"]) / 10, 0.01)          # shrink the step size to a safe value
        return new, f"NaN loss -> lowered learning rate from {kwargs['lr']} to {new['lr']}"

    if error_type == "shape_mismatch":
        m = re.search(r"has only (\d+) features", message)
        if m and "n_components" in new:
            n_features = int(m.group(1))
            new["n_components"] = max(1, n_features // 2)      # keep half of the available features
            return new, (f"shape mismatch -> n_components {kwargs['n_components']} is too large "
                         f"for {n_features} features, changed to {new['n_components']}")

    if error_type == "invalid_parameter":
        # (a) keyword arguments the tool does not have -> drop them
        valid = set(inspect.signature(AVAILABLE_TOOLS[tool_name]).parameters)
        unknown = [k for k in new if k not in valid]
        if unknown:
            for k in unknown:
                new.pop(k)
            return new, f"invalid parameter(s) {unknown} -> removed (valid: {sorted(valid)})"
        # (b) model / dataset names written in a different style -> map to the official name
        for key, aliases in (("model_type", MODEL_ALIASES), ("dataset_name", DATASET_ALIASES)):
            if key in new and isinstance(new[key], str):
                norm = re.sub(r"[^a-z]", "", new[key].lower())
                if norm in aliases and aliases[norm] != new[key]:
                    new[key] = aliases[norm]
                    return new, f"invalid {key} '{kwargs[key]}' -> mapped to '{new[key]}'"
        # (c) a parameter value outside its allowed range -> use the safe default
        m = re.search(r"invalid (?:parameter )?(\w+)", message.lower())
        if m and m.group(1) in SAFE_DEFAULTS and m.group(1) in new:
            p = m.group(1)
            new[p] = SAFE_DEFAULTS[p]
            return new, f"invalid value {p}={kwargs[p]} -> reset to safe default {new[p]}"
    return None


def execute_tool_with_healing(tool_name: str, kwargs: dict):
    """Runs a tool. On failure it diagnoses the error, corrects the arguments and retries
    (up to MAX_RETRIES). Returns (observation_text, healing_log)."""
    healing_log = []
    for attempt in range(MAX_RETRIES + 1):
        try:
            result = AVAILABLE_TOOLS[tool_name](**kwargs)
            parsed = json.loads(result)
            if isinstance(parsed, dict) and "error" in parsed:     # tool returned an error JSON
                raise ValueError(parsed["error"])
            if healing_log:                                         # success after repairing
                return json.dumps({"result": parsed, "self_healing": healing_log}), healing_log
            return result, healing_log
        except Exception as e:
            message = f"{type(e).__name__}: {e}"
            error_type = classify_error(message)
            fix = propose_fix(tool_name, kwargs, error_type, message) if attempt < MAX_RETRIES else None
            if fix is None:
                hint_text = "Automatic repair failed. Correct the Action Input yourself and retry."
                if tool_name in VALID_VALUES:
                    hint_text += f" Allowed values for {tool_name}: {VALID_VALUES[tool_name]}."
                if tool_name == "train_sklearn_model" and "svc" in message.lower():
                    hint_text += " SVC is only available through tune_hyperparameters."
                hint = {"error": message, "error_type": error_type, "self_healing": healing_log,
                        "hint": hint_text}
                return json.dumps(hint), healing_log
            kwargs, description = fix
            healing_log.append({"attempt": attempt + 1, "error_type": error_type,
                                "error": message, "fix": description, "retry_args": kwargs})
            print(f"[Self-healing] attempt {attempt + 1}: {error_type} | {description}")


# =====================================================================
# 4. The ReAct loop
# =====================================================================
def run_agent_loop(user_query: str, max_iterations: int = 8):
    """Thought -> Action -> Observation loop. Returns a record of everything that happened."""
    prompt = f"{SYSTEM_PROMPT}\nUser Query: {user_query}\n"
    record = {"query": user_query, "final_answer": None, "tool_calls": [], "llm_calls": []}
    failed_calls = set()       # (tool, arguments) pairs that already failed
    t0 = time.time()

    for step in range(1, max_iterations + 1):
        print(f"\n--- Step {step} ---")
        llm_output, stats = query_local_llm(prompt)
        record["llm_calls"].append(stats)

        # Hallucination guard: keep the text only up to the end of the FIRST Action Input.
        # (The small model sometimes continues and invents its own Observations and Final Answer.)
        first_input = re.search(r"Action Input:\s*\{.*?\}", llm_output, re.DOTALL)
        if first_input:
            llm_output = llm_output[:first_input.end()]
        print(llm_output)
        prompt += llm_output

        if "Final Answer:" in llm_output:
            if not record["tool_calls"]:
                # Premature-answer guard: no tool was used, so any numbers are invented.
                observation = ("\nObservation: You have not called any tool yet. Every number must come "
                               "from a tool Observation. Call a tool first.\n")
                print(observation)
                prompt += observation
                continue
            record["final_answer"] = llm_output.split("Final Answer:", 1)[1].strip()
            print("\n>>> Task Completed Successfully!")
            break

        action_match = re.search(r"Action:\s*([a-zA-Z0-9_]+)", llm_output)
        input_match = re.search(r"Action Input:\s*(\{.*?\})", llm_output, re.DOTALL)

        if action_match and input_match:
            tool_name = action_match.group(1).strip()
            try:
                kwargs = parse_action_input(input_match.group(1).strip())
            except json.JSONDecodeError:
                observation = ("\nObservation: Error parsing Action Input as JSON. "
                               "Use double quotes, e.g. {\"dataset_name\": \"iris\"}.\n")
                print(observation)
                prompt += observation
                continue

            signature = (tool_name, json.dumps(kwargs, sort_keys=True))
            if signature in failed_calls:
                # Loop guard: the model is repeating a call that already failed.
                observation = ("\nObservation: You already tried exactly this call and it failed. "
                               "Do NOT repeat it. Use a different tool or values, or, if the earlier "
                               "Observations are enough, give the Final Answer now.\n")
                print(observation)
                prompt += observation
                continue
            if tool_name in AVAILABLE_TOOLS:
                result, healing = execute_tool_with_healing(tool_name, kwargs)
                if '"error"' in result and '"result"' not in result:
                    failed_calls.add(signature)
                observation = f"\nObservation: {result}\n"
                record["tool_calls"].append({"step": step, "tool": tool_name, "args": kwargs,
                                             "observation": result, "self_healing": healing})
            else:
                observation = (f"\nObservation: Tool '{tool_name}' not recognized. "
                               f"Available tools: {list(AVAILABLE_TOOLS)}\n")
            print(observation)
            prompt += observation
        else:
            observation = "\nObservation: Respond with Action/Action Input or Final Answer.\n"
            print(observation)
            prompt += observation
    else:
        print("\n>>> Stopped: reached max_iterations without a Final Answer.")

    record["total_time_s"] = round(time.time() - t0, 2)
    lat = [c["latency_s"] for c in record["llm_calls"]]
    if lat:
        print(f"\n[Run summary] LLM calls: {len(lat)} | mean latency {sum(lat)/len(lat):.2f} s | "
              f"total time {record['total_time_s']:.2f} s")
    return record


# =====================================================================
# 5. Deterministic self-healing demo (no LLM needed)
# =====================================================================
def heal_demo():
    scenarios = [
        ("Shape mismatch", "feature_engineering_pipeline",
         {"dataset_name": "iris", "method": "pca", "n_components": 10}),
        ("Invalid parameter", "tune_hyperparameters",
         {"dataset_name": "breast_cancer", "model_type": "SVM", "search": "grid", "kernel": "rbf"}),
        ("NaN loss", "train_deep_pytorch",
         {"dataset_name": "wine", "lr": 1e15, "epochs": 30}),
    ]
    for title, tool, args in scenarios:
        print(f"\n=== Scenario: {title} ===")
        print(f"Action: {tool}\nAction Input: {json.dumps(args)}")
        observation, _ = execute_tool_with_healing(tool, args)
        print(f"Observation: {observation}")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--heal-demo":
        heal_demo()
    else:
        if len(sys.argv) > 1:
            task = sys.argv[1]           # custom query from the command line
        else:
            task = ("Analyze the breast_cancer dataset, train a Random Forest and a PyTorch MLP on it, "
                    "compare their accuracies, and recommend the best model for clinical screening.")
        run_agent_loop(task)

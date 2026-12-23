# CSE445 Assignment 3 — Problem 2: Autonomous Local LLM ML Agent

A ReAct (Reason + Act) agent that runs fully offline: **llama3.2:3b** served by **Ollama** inside **WSL2 (Ubuntu 22.04)** decides which machine-learning tool to call, Python executes the tool, and the result is fed back to the model as an Observation.

## Files
| File | Purpose |
|---|---|
| `ml_tools.py` | 6 tools: dataset summary, scikit-learn training, PyTorch MLP (baseline) + hyperparameter tuning (GridSearchCV / RandomizedSearchCV for SVC and Decision Tree), PCA / Sequential Feature Selection pipeline, deep PyTorch classifier (BatchNorm1d, Dropout, LR scheduler) |
| `react_agent.py` | ReAct loop, output parsing, hallucination guard, self-healing retry for shape mismatch / invalid parameter / NaN loss |
| `benchmark_runner.py` | Agent benchmarks 3 algorithms x 2 datasets with 5-fold CV, writes a Markdown table, paired t-tests and latency statistics |
| `logs/` | Execution traces |
| `results/` | Benchmark outputs |

## Setup (WSL2 Ubuntu 22.04)
```bash
curl -fsSL https://ollama.com/install.sh | sh
ollama pull llama3.2:3b
python3 -m venv venv && source venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
```

## Run
```bash
python -u react_agent.py                                  # default task (breast_cancer: RF vs MLP)
python -u react_agent.py "Give me a summary of the iris dataset."
python -u react_agent.py --heal-demo                      # self-healing scenarios
python -u benchmark_runner.py                             # 3 algorithms x 2 datasets benchmark
```

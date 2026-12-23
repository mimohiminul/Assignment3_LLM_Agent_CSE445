# benchmark_runner.py — Task 2.3 benchmark: the agent evaluates 3 algorithms x 2 datasets
# with 5-fold cross-validation and writes a Markdown summary table.
#
# Usage:  python -u benchmark_runner.py | tee logs/trace5_benchmark.txt
#         python -u benchmark_runner.py --from-log logs/trace5_benchmark.txt
#           (re-analyses a saved benchmark trace without running the LLM again)
# Output: results/benchmark_results.md  (LLM table + verified table + t-tests + latency)
#         results/benchmark_raw.json    (everything the agent did, for the report)
import os
import sys
import re
import json
import itertools
import statistics
from scipy.stats import ttest_rel
from react_agent import run_agent_loop, MODEL_NAME

ALGORITHMS = ["decision_tree", "logistic_regression", "random_forest"]
DATASETS = ["wine", "breast_cancer"]

BENCHMARK_PROMPT = (
    "Benchmark three algorithms (decision_tree, logistic_regression, random_forest) on two datasets "
    "(wine and breast_cancer) using 5-fold cross-validation. Call train_sklearn_model once for every "
    "algorithm-dataset pair (6 calls in total). Then give a Final Answer containing a Markdown table "
    "with the columns: Dataset | Algorithm | CV Mean Accuracy | CV Std | Test Accuracy, "
    "and state the best algorithm for each dataset."
)


def collect_results(record):
    """Takes the real numbers from the tool Observations (not from the LLM's text)."""
    results = {}
    for call in record["tool_calls"]:
        if call["tool"] != "train_sklearn_model":
            continue
        obs = json.loads(call["observation"])
        obs = obs.get("result", obs)              # unwrap if self-healing happened
        if "error" in obs:
            continue
        results[(obs["dataset"], obs["model"])] = obs
    return results


def record_from_log(path):
    """Rebuilds the run record from a saved trace file (the text printed by run_agent_loop)."""
    record = {"query": BENCHMARK_PROMPT, "final_answer": None, "tool_calls": [], "llm_calls": []}
    lines = open(path, encoding="utf-8").read().splitlines()
    step, tool = 0, None
    for i, line in enumerate(lines):
        if line.startswith("--- Step"):
            step = int(re.findall(r"\d+", line)[0])
        m = re.match(r"\[LLM latency: ([\d.]+) s(.*)\]", line)
        if m:
            tps = re.search(r"([\d.]+) tok/s", m.group(2))
            record["llm_calls"].append({"latency_s": float(m.group(1)),
                                        "tokens_per_s": float(tps.group(1)) if tps else None,
                                        "load_s": None})
        if line.startswith("Action:"):
            tool = line.split(":", 1)[1].strip()
        if line.startswith("Observation: {") and tool:
            record["tool_calls"].append({"step": step, "tool": tool, "args": {},
                                         "observation": line[len("Observation: "):], "self_healing": []})
            tool = None
        if line.startswith("Final Answer:"):
            answer = [line[len("Final Answer:"):].strip()]
            for nxt in lines[i + 1:]:
                if nxt.startswith(">>>"):
                    break
                answer.append(nxt)
            record["final_answer"] = "\n".join(answer).strip()
    record["total_time_s"] = round(sum(c["latency_s"] for c in record["llm_calls"]), 2)
    return record


def main():
    os.makedirs("results", exist_ok=True)
    if len(sys.argv) > 2 and sys.argv[1] == "--from-log":
        print(f"Re-analysing saved trace: {sys.argv[2]}")
        record = record_from_log(sys.argv[2])
    else:
        print(f"Benchmark prompt:\n{BENCHMARK_PROMPT}\n")
        record = run_agent_loop(BENCHMARK_PROMPT, max_iterations=12)

    results = collect_results(record)
    expected = list(itertools.product(DATASETS, ALGORITHMS))
    missing = [p for p in expected if p not in results]
    coverage = f"{len(expected) - len(missing)}/{len(expected)}"

    # ---------- 1. verified table built from the tool outputs ----------
    lines = ["| Dataset | Algorithm | CV Mean Accuracy | CV Std | Test Accuracy |",
             "|---|---|---|---|---|"]
    for d, a in expected:
        if (d, a) in results:
            r = results[(d, a)]
            lines.append(f"| {d} | {a} | {r['cv_mean_accuracy']:.4f} | {r['cv_std']:.4f} | {r['test_accuracy']:.4f} |")
        else:
            lines.append(f"| {d} | {a} | not run by agent | - | - |")
    verified_table = "\n".join(lines)

    # ---------- 2. does the LLM's answer report the real numbers? ----------
    answer = record["final_answer"] or ""
    numbers_in_answer = [float(x) for x in re.findall(r"\d+\.\d+", answer)]
    checked = matched = 0
    for r in results.values():
        for key in ("cv_mean_accuracy", "test_accuracy"):
            checked += 1
            v = r[key]
            # accept 0.9543 written as 0.9543 / 0.954 or as a percentage 95.43 / 95.4
            if any(abs(x - v) < 0.0006 or abs(x - v * 100) < 0.06 for x in numbers_in_answer):
                matched += 1
    consistency = f"{matched}/{checked}" if checked else "n/a"

    # ---------- 3. paired t-tests on the 5 CV folds ----------
    # cross_val_score(cv=5) uses the same StratifiedKFold folds for every model,
    # so fold i of model A and fold i of model B are paired -> ttest_rel is valid.
    t_lines = ["| Dataset | Comparison | Mean diff | t | p-value | Significant (p<0.05) |",
               "|---|---|---|---|---|---|"]
    for d in DATASETS:
        for a, b in itertools.combinations(ALGORITHMS, 2):
            if (d, a) in results and (d, b) in results:
                fa, fb = results[(d, a)]["cv_fold_scores"], results[(d, b)]["cv_fold_scores"]
                diff = statistics.mean(fa) - statistics.mean(fb)
                if all(x == y for x, y in zip(fa, fb)):
                    t_lines.append(f"| {d} | {a} vs {b} | 0.0000 | - | 1.0000 | no |")
                    continue
                t, p = ttest_rel(fa, fb)
                t_lines.append(f"| {d} | {a} vs {b} | {diff:+.4f} | {t:.3f} | {p:.4f} | {'yes' if p < 0.05 else 'no'} |")
    t_table = "\n".join(t_lines)

    # ---------- 4. LLM latency statistics ----------
    lat = [c["latency_s"] for c in record["llm_calls"]]
    tps = [c["tokens_per_s"] for c in record["llm_calls"] if c["tokens_per_s"]]
    first_load = record["llm_calls"][0]["load_s"] if record["llm_calls"] else 0
    latency_table = "\n".join([
        "| Metric | Value |", "|---|---|",
        f"| Model | {MODEL_NAME} (4-bit quantized, Ollama, WSL2) |",
        f"| LLM calls | {len(lat)} |",
        f"| Mean latency per call (s) | {statistics.mean(lat):.2f} |" if lat else "| Mean latency | - |",
        f"| Median latency (s) | {statistics.median(lat):.2f} |" if lat else "| Median latency | - |",
        f"| Min / Max latency (s) | {min(lat):.2f} / {max(lat):.2f} |" if lat else "| Min / Max | - |",
        f"| Mean generation speed (tokens/s) | {statistics.mean(tps):.2f} |" if tps else "| Tokens/s | - |",
        f"| Model load time on first call (s) | {first_load:.2f} |" if first_load is not None else "| Model load time | not in log |",
        f"| Total LLM time in the run (s) | {record['total_time_s']:.2f} |",
    ])

    healed = [c for c in record["tool_calls"] if c["self_healing"]]
    report = f"""# Autonomous Benchmark Results

**Prompt given to the agent:** {BENCHMARK_PROMPT}

## 1. Final Answer written by the agent (LLM)
{answer if answer else "_The agent did not produce a Final Answer within the iteration limit._"}

## 2. Verified results table (built directly from tool Observations)
Pairs evaluated by the agent: **{coverage}**. Numbers in the LLM answer that match the tool outputs: **{consistency}**.

{verified_table}

## 3. Statistical significance: paired t-test over the 5 CV folds
{t_table}

## 4. LLM latency
{latency_table}

## 5. Self-healing events during the benchmark
{len(healed)} tool call(s) needed automatic repair.
""" + "".join(f"- Step {c['step']} `{c['tool']}`: " + "; ".join(h['fix'] for h in c['self_healing']) + "\n" for c in healed)

    with open("results/benchmark_results.md", "w") as f:
        f.write(report)
    with open("results/benchmark_raw.json", "w") as f:
        json.dump(record, f, indent=2)

    print("\n" + "=" * 70)
    print(report)
    print("Saved: results/benchmark_results.md and results/benchmark_raw.json")


if __name__ == "__main__":
    main()

# Autonomous Benchmark Results

**Prompt given to the agent:** Benchmark three algorithms (decision_tree, logistic_regression, random_forest) on two datasets (wine and breast_cancer) using 5-fold cross-validation. Call train_sklearn_model once for every algorithm-dataset pair (6 calls in total). Then give a Final Answer containing a Markdown table with the columns: Dataset | Algorithm | CV Mean Accuracy | CV Std | Test Accuracy, and state the best algorithm for each dataset.

## 1. Final Answer written by the agent (LLM)
| Dataset | Algorithm | CV Mean Accuracy | CV Std | Test Accuracy | Best Algorithm |
| --- | --- | --- | --- | --- | --- |
| Wine | Decision Tree | 0.8937 | 0.0472 | 0.9444 | Decision Tree |
| Wine | Logistic Regression | 0.9611 | 0.0333 | 0.9722 | Logistic Regression |
| Wine | Random Forest | 0.961 | 0.0221 | 1.0 | Random Forest |
| Breast Cancer | Decision Tree | 0.9209 | 0.0202 | 0.9386 | Random Forest |
| Breast Cancer | Logistic Regression | 0.9526 | 0.0142 | 0.9649 | Logistic Regression |
| Breast Cancer | Random Forest | 0.9543 | 0.0244 | 0.9561 | Random Forest |

Note: Random Forest is the best performing algorithm on both Wine and Breast Cancer datasets.

## 2. Verified results table (built directly from tool Observations)
Pairs evaluated by the agent: **6/6**. Numbers in the LLM answer that match the tool outputs: **12/12**.

| Dataset | Algorithm | CV Mean Accuracy | CV Std | Test Accuracy |
|---|---|---|---|---|
| wine | decision_tree | 0.8937 | 0.0472 | 0.9444 |
| wine | logistic_regression | 0.9611 | 0.0333 | 0.9722 |
| wine | random_forest | 0.9610 | 0.0221 | 1.0000 |
| breast_cancer | decision_tree | 0.9209 | 0.0202 | 0.9386 |
| breast_cancer | logistic_regression | 0.9526 | 0.0142 | 0.9649 |
| breast_cancer | random_forest | 0.9543 | 0.0244 | 0.9561 |

## 3. Statistical significance: paired t-test over the 5 CV folds
| Dataset | Comparison | Mean diff | t | p-value | Significant (p<0.05) |
|---|---|---|---|---|---|
| wine | decision_tree vs logistic_regression | -0.0674 | -2.982 | 0.0407 | yes |
| wine | decision_tree vs random_forest | -0.0672 | -3.587 | 0.0230 | yes |
| wine | logistic_regression vs random_forest | +0.0002 | 0.020 | 0.9848 | no |
| breast_cancer | decision_tree vs logistic_regression | -0.0317 | -2.968 | 0.0412 | yes |
| breast_cancer | decision_tree vs random_forest | -0.0334 | -3.270 | 0.0308 | yes |
| breast_cancer | logistic_regression vs random_forest | -0.0018 | -0.233 | 0.8269 | no |

## 4. LLM latency
| Metric | Value |
|---|---|
| Model | llama3.2:3b (4-bit quantized, Ollama, WSL2) |
| LLM calls | 7 |
| Mean latency per call (s) | 34.00 |
| Median latency (s) | 23.35 |
| Min / Max latency (s) | 20.22 / 72.57 |
| Tokens/s | - |
| Model load time | not in log |
| Total LLM time in the run (s) | 238.00 |

## 5. Self-healing events during the benchmark
0 tool call(s) needed automatic repair.

"""Run many strategy descriptions through several LLMs and tabulate how far each gets.

This is the single-turn setting of QuantCode-Bench: one attempt per task, no feedback.

Quick trial (3 tasks, 1 model):
    python batch_run.py --models openai/gpt-oss-120b --limit 3
Full run (16 tasks x 3 models), can be stopped and restarted; finished rows are skipped:
    python batch_run.py
Only print the summary table from saved results:
    python batch_run.py --summary-only
Needs:  pip install groq pandas   and   set GROQ_API_KEY=...
"""
import argparse
import csv
import json
import time
from pathlib import Path

import generate_strategy as gen
import validate_strategy as val

DEFAULT_MODELS = ["openai/gpt-oss-120b", "openai/gpt-oss-20b", "qwen/qwen3.8-27b"]
FIELDS = ["task_id", "difficulty", "model", "judge_model", "outcome", "compilation", "backtest",
          "trade", "judge", "first_failure", "failure_message", "trades_placed", "total_return_pct",
          "max_drawdown_pct", "win_rate_pct", "profit_factor", "sharpe", "code_file", "seconds"]
RETRIES = 4


class ApiProblem(Exception):
    """The API failed (not the model's fault). Such rows are left out of the rates and retried next run."""


def with_retries(fn, *args):
    import groq

    for attempt in range(RETRIES):
        try:
            return fn(*args)
        except (groq.RateLimitError, groq.APIConnectionError, groq.InternalServerError) as e:
            wait = 30 * (attempt + 1)
            print(f"    API busy ({type(e).__name__}); waiting {wait}s then retrying")
            time.sleep(wait)
        except groq.APIStatusError as e:  # e.g. model not found: retrying will not help
            raise ApiProblem(f"{type(e).__name__}: {str(e)[:150]}")
    raise ApiProblem("gave up after several rate-limit or connection errors")


def slug(model):
    return model.replace("/", "_").replace(":", "_")


def load_rows(path):
    if not path.exists():
        return []
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def save_rows(path, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def run_one(client, task, model, judge_model, csv_data, out_dir):
    started = time.time()
    row = {k: "" for k in FIELDS}
    row.update(task_id=task["id"], difficulty=task["difficulty"], model=model, judge_model=judge_model)

    try:
        try:
            answer = with_retries(gen.generate, client, task["description"], model)
        except SystemExit:  # the model returned an empty answer: that counts against the model
            answer = ""
        code = gen.extract_code(answer)

        folder = out_dir / slug(model)
        folder.mkdir(parents=True, exist_ok=True)
        code_path = folder / f"{task['id']}.py"
        code_path.write_text(code, encoding="utf-8")
        (folder / f"{task['id']}.json").write_text(
            json.dumps({"description": task["description"], "model": model, "raw_answer": answer}, indent=2),
            encoding="utf-8")

        result = with_retries(val.validate, code_path, csv_data, task["description"], True, judge_model)
    except ApiProblem as e:
        row.update(outcome="api_error", failure_message=str(e))
        row["seconds"] = round(time.time() - started, 1)
        return row

    row.update(outcome="ok", code_file=str(code_path), first_failure=result["first_failure"] or "")
    for stage in val.STAGES:
        row[stage] = result["stages"][stage]["status"]
    failed = result["first_failure"]
    row["failure_message"] = result["stages"][failed]["message"][:200] if failed else ""
    for key in ["trades_placed", "total_return_pct", "max_drawdown_pct", "win_rate_pct", "profit_factor", "sharpe"]:
        row[key] = (result["metrics"] or {}).get(key, "")
    row["seconds"] = round(time.time() - started, 1)
    return row


def print_summary(rows, out_dir):
    import pandas as pd

    df = pd.DataFrame(rows)
    if df.empty:
        print("No results yet.")
        return
    api_errors = df[df["outcome"] == "api_error"]
    df = df[df["outcome"] == "ok"]
    if df.empty:
        print("Every attempt hit an API problem. Check your key and model names.")
        return

    def rate(sub, col):
        return round(100 * (sub[col] == "pass").mean(), 1)

    table = pd.DataFrame({
        "tasks": df.groupby("model").size(),
        "compilation %": df.groupby("model").apply(lambda s: rate(s, "compilation")),
        "backtest %": df.groupby("model").apply(lambda s: rate(s, "backtest")),
        "trade %": df.groupby("model").apply(lambda s: rate(s, "trade")),
        "judge %": df.groupby("model").apply(lambda s: rate(s, "judge")),
    }).sort_values("judge %", ascending=False)
    print("\nPASS RATES (each stage includes all earlier stages; judge % is the overall score)")
    print(table.to_string())

    by_diff = df.pivot_table(index="model", columns="difficulty", values="judge",
                             aggfunc=lambda s: round(100 * (s == "pass").mean(), 1))
    print("\nJUDGE PASS % BY DIFFICULTY")
    print(by_diff.to_string())

    print("\nWHERE FAILURES HAPPEN (count of tasks whose first failure was at this stage)")
    print(df[df["first_failure"] != ""].groupby(["model", "first_failure"]).size().unstack(fill_value=0).to_string())

    failures = df[df["first_failure"] != ""]
    if len(failures):
        print("\nMOST COMMON FAILURE MESSAGES")
        common = failures["failure_message"].str.slice(0, 70).value_counts().head(8)
        print(common.to_string())

    if len(api_errors):
        print(f"\n{len(api_errors)} attempts had API problems and are NOT counted. Run the same command again to retry them.")
    table.to_csv(out_dir / "summary.csv")
    print(f"\nSaved: {out_dir / 'summary.csv'}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tasks", default="tasks.json")
    parser.add_argument("--models", nargs="+", default=DEFAULT_MODELS)
    parser.add_argument("--judge-model", default="openai/gpt-oss-120b")
    parser.add_argument("--csv", default=val.DEFAULT_CSV)
    parser.add_argument("--out", default="runs")
    parser.add_argument("--limit", type=int, help="only the first N tasks")
    parser.add_argument("--summary-only", action="store_true")
    args = parser.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(exist_ok=True)
    results_path = out_dir / "results.csv"
    rows = load_rows(results_path)

    if not args.summary_only:
        import os

        from groq import Groq

        if not os.environ.get("GROQ_API_KEY"):
            raise SystemExit("No API key. Run:  set GROQ_API_KEY=your-key")
        client = Groq()
        tasks = json.loads(Path(args.tasks).read_text(encoding="utf-8"))[: args.limit]

        rows = [r for r in rows if r["outcome"] == "ok"]  # api_error rows get retried
        done = {(r["model"], r["task_id"]) for r in rows}
        todo = [(m, t) for m in args.models for t in tasks if (m, t["id"]) not in done]
        print(f"{len(todo)} runs to do ({len(done)} already finished)")

        for i, (model, task) in enumerate(todo, 1):
            print(f"[{i}/{len(todo)}] {model}  {task['id']} ({task['difficulty']})")
            row = run_one(client, task, model, args.judge_model, args.csv, out_dir)
            rows.append(row)
            save_rows(results_path, rows)  # saved after every run, so nothing is lost if you stop
            shown = row["outcome"] if row["outcome"] != "ok" else (row["first_failure"] and f"failed at {row['first_failure']}" or "PASS")
            print(f"    -> {shown}  ({row['seconds']}s)")

    print_summary(rows, out_dir)


if __name__ == "__main__":
    main()

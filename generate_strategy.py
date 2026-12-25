"""Ask an LLM on Groq to write a Backtrader strategy from a plain-English description.

Setup (Windows):
    pip install groq
    set GROQ_API_KEY=your-key-here          (key from https://console.groq.com/keys)

Run:
    python generate_strategy.py --list-models
    python generate_strategy.py "Buy when the 20-day SMA crosses above the 50-day SMA, sell when it crosses below."
    python generate_strategy.py "..." --model openai/gpt-oss-120b
"""
import argparse
import json
import os
import re
from datetime import datetime
from pathlib import Path

DEFAULT_MODEL = os.environ.get("GROQ_MODEL", "openai/gpt-oss-120b")
OUT_DIR = Path("generated")

# The rules below target the failure types the QuantCode-Bench paper found most often
# (Table 6): signals that never fire, Line objects used without [0], wrong indicator arguments.
SYSTEM_PROMPT = """You write trading strategies for the Python library Backtrader.

Return ONE complete Python file inside a single ```python code block. No text outside the block.

Rules:
1. Start with `import backtrader as bt`. Define exactly one class named `Strategy` that inherits from `bt.Strategy`.
2. Create all indicators in `__init__`, for example `self.sma = bt.indicators.SMA(self.data.close, period=20)`.
3. In `next()`, ALWAYS read the current value with `[0]`: `self.sma[0]`, `self.data.close[0]`.
   Never use an indicator or data line directly in an `if` (wrong: `if self.sma > 5`; right: `if self.sma[0] > 5`).
4. For a crossover use `bt.indicators.CrossOver(a, b)`: it is +1 when a crosses above b, -1 when below.
5. Trade with `self.buy()`, `self.sell()`, `self.close()`. Check `self.position` before opening a new trade. Use size 1.
6. Put tunable numbers in `params = dict(...)` and read them as `self.p.name`.
7. Use only standard Backtrader indicators. Do not import any other library except `backtrader` and `math`.
8. Do not read files, use the network, or call print.
9. The data is daily futures prices (open, high, low, close, volume). Make sure the entry conditions can really
   happen on 5 years of data; do not use unrealistically strict thresholds.
10. Implement exactly what the user describes. Do not add extra filters or indicators the user did not ask for."""


def extract_code(text):
    """Take the Python code out of the model's answer."""
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL)  # some models print their thinking
    blocks = re.findall(r"```(?:python|py)?\s*\n(.*?)```", text, re.DOTALL)
    code = blocks[-1] if blocks else text  # the last block is the final answer
    return code.strip() + "\n"


def list_models(client):
    for m in client.models.list().data:
        print(m.id)


def generate(client, description, model):
    response = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": f"Strategy description:\n{description}"},
        ],
        temperature=0.2,
        max_completion_tokens=8000,
    )
    text = response.choices[0].message.content
    if not text:
        raise SystemExit("The model returned no text. Try again or use another model.")
    return text


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("description", nargs="?", help="strategy in plain English")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--list-models", action="store_true")
    args = parser.parse_args()

    from groq import Groq

    if not os.environ.get("GROQ_API_KEY"):
        raise SystemExit("No API key. Run:  set GROQ_API_KEY=your-key   (then run this again)")
    client = Groq()

    if args.list_models:
        return list_models(client)
    if not args.description:
        parser.error("give a strategy description, or use --list-models")

    answer = generate(client, args.description, args.model)
    code = extract_code(answer)

    # check right away that it is valid Python, so a broken file is never saved as 'good'
    try:
        compile(code, "<generated>", "exec")
        syntax_ok = True
    except SyntaxError as e:
        syntax_ok = False
        print("Warning: syntax error in generated code:", e)

    OUT_DIR.mkdir(exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    (OUT_DIR / f"strategy_{stamp}.py").write_text(code, encoding="utf-8")
    (OUT_DIR / f"strategy_{stamp}.json").write_text(
        json.dumps(
            {"description": args.description, "model": args.model, "time": stamp,
             "syntax_ok": syntax_ok, "raw_answer": answer},
            indent=2,
        ),
        encoding="utf-8",
    )
    print(code)
    print(f"Saved: generated/strategy_{stamp}.py  (description + raw answer in the .json next to it)")


if __name__ == "__main__":
    main()

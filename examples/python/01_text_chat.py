"""Streaming text chat with optional --thinking and --no-async-init flags."""

from __future__ import annotations

import argparse
import time

from pandora_gemma4_e2b import LanguageModel

MODEL_DIR = "models"
DEFAULT_PROMPT = "Explain in two sentences why on-device NPU inference improves privacy and latency."
THINKING_PROMPT = "A train travels 180 km in 2 hours and 15 minutes. What is its average speed in km/h?"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Text chat example for Gemma4-E2B-2B.")
    parser.add_argument("--thinking", action="store_true", help="Enable reasoning mode (thinking=True).")
    parser.add_argument(
        "--no-async-init",
        dest="async_init",
        action="store_false",
        default=True,
        help="Disable asynchronous model initialization (async_init=False; default: True).",
    )
    parser.add_argument("--prompt", default=None, help="Override the default prompt.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    prompt = args.prompt or (THINKING_PROMPT if args.thinking else DEFAULT_PROMPT)

    t0 = time.perf_counter()
    # Asynchronous multi-shard initialization is enabled by default (pass --no-async-init to disable).
    with LanguageModel.from_pretrained(MODEL_DIR, async_init=args.async_init) as model:
        load_s = time.perf_counter() - t0
        print(f"Loaded in {load_s:.2f} s (async_init={model.capabilities.get('async_init')})")

        messages = [{"role": "user", "content": prompt}]
        if args.thinking:
            result = model.generate(
                messages,
                thinking=True,
                do_sample=True,
                temperature=1.0,
                top_p=0.95,
                top_k=64,
            )
            print("=== Thinking ===")
            print(result.thinking)
            print("=== Answer ===")
            print(result.text)
        else:
            with model.generate_stream(
                messages,
                do_sample=True,
                temperature=1.0,
                top_p=0.95,
                top_k=64,
            ) as stream:
                for update in stream:
                    if update.delta:
                        print(update.delta, end="", flush=True)
                print()
                result = stream.result

        print("finish_reason:", result.finish_reason)
        print("statistics:", result.statistics)


if __name__ == "__main__":
    main()

"""Multi-turn DynamicCache reuse, snapshot save/load, cache.query(), and cache.reset()."""

from __future__ import annotations

import tempfile
from pathlib import Path

from pandora_gemma4_e2b import DynamicCache, LanguageModel

MODEL_DIR = "models"


def main() -> None:
    with LanguageModel.from_pretrained(MODEL_DIR) as model:
        history: list[dict[str, str]] = []
        with DynamicCache() as cache:
            p1 = "Remember this project code: ORION-42. Reply OK."
            r1 = model.generate(
                [{"role": "user", "content": p1}],
                past_key_values=cache,
                do_sample=True,
                temperature=1.0,
                top_p=0.95,
                top_k=64,
            )
            history.extend([{"role": "user", "content": p1}, {"role": "assistant", "content": r1.text}])
            print("Turn 1:", r1.text)
            print("Turn 1 cached_tokens:", r1.statistics["cached_tokens"])

            p2 = "My secret number is 739. What project code did I ask you to remember?"
            r2 = model.generate(
                [{"role": "user", "content": p2}],
                past_key_values=cache,
                do_sample=True,
                temperature=1.0,
                top_p=0.95,
                top_k=64,
            )
            history.extend([{"role": "user", "content": p2}, {"role": "assistant", "content": r2.text}])
            print("Turn 2:", r2.text)
            print("Turn 2 cached_tokens:", r2.statistics["cached_tokens"])

            # Save and restore a KV-cache snapshot on disk
            with tempfile.TemporaryDirectory() as tmp:
                snap_dir = Path(tmp) / "session_snap"
                cache.save(snap_dir)
                with DynamicCache.load(snap_dir, model) as restored:
                    r3 = model.generate(
                        [{"role": "user", "content": "Repeat the project code one more time."}],
                        past_key_values=restored,
                        do_sample=True,
                        temperature=1.0,
                        top_p=0.95,
                        top_k=64,
                    )
                    print("Restored Turn 3:", r3.text)
                    print("Restored cached_tokens:", r3.statistics["cached_tokens"])

            # Inspect context budget, reset KV immediately, and re-seed trimmed history
            state = cache.query()
            print("Before reset:", state)
            assert state["system_tokens"] + sum(state["turn_tokens"]) == state["logical_history_tokens"]

            cache.reset()
            print("After reset:", cache.query())

            trimmed = history[2:] + [{"role": "user", "content": "What is my secret number?"}]
            r4 = model.generate(
                trimmed,
                past_key_values=cache,
                do_sample=True,
                temperature=1.0,
                top_p=0.95,
                top_k=64,
            )
            print("After reset + re-seed:", r4.text)
            print("Final cache query:", cache.query())


if __name__ == "__main__":
    main()

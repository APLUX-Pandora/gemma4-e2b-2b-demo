"""Multi-turn conversation with previous_response_id, persistent conversations, /context, and /reset.

Usage:
  python openai/examples/python/05_multi_turn.py                 # full multi-turn + /context + /reset demo
  python openai/examples/python/05_multi_turn.py <conv_id>       # resume the printed saved conversation
  python openai/examples/python/05_multi_turn.py --delete <id>   # delete a saved conversation
"""

from __future__ import annotations

import argparse
import json
import os
import urllib.request

from openai import OpenAI

BASE_URL = os.environ.get("OPENAI_BASE_URL", "http://127.0.0.1:7860/v1").rstrip("/")
API_KEY = os.environ.get("OPENAI_API_KEY", "local")


def http_json(method: str, path: str) -> dict:
    headers = {}
    if API_KEY and API_KEY != "local":
        headers["Authorization"] = f"Bearer {API_KEY}"
    req = urllib.request.Request(f"{BASE_URL}{path}", headers=headers, method=method)
    with urllib.request.urlopen(req) as resp:
        return json.loads(resp.read().decode("utf-8"))


def main() -> None:
    parser = argparse.ArgumentParser(description="Multi-turn conversation and KV reset demo.")
    parser.add_argument("conversation_id", nargs="?", default=None)
    parser.add_argument("--delete", action="store_true")
    args = parser.parse_args()

    client = OpenAI(base_url=BASE_URL, api_key=API_KEY)

    if args.delete:
        if not args.conversation_id:
            parser.error("--delete requires a conversation_id")
        client.conversations.delete(args.conversation_id)
        print("Deleted:", args.conversation_id)
        return

    if args.conversation_id:
        resp = client.responses.create(
            model="Gemma4-E2B-2B",
            conversation=args.conversation_id,
            input="Repeat the project code I told you earlier.",
            temperature=1.0,
            top_p=0.95,
            extra_body={"top_k": 64},
        )
        print("Resumed reply:", resp.output_text)
        print("cached_tokens:", resp.usage.input_tokens_details.cached_tokens)
        return

    # 1. Chained turns using previous_response_id
    p1 = client.responses.create(
        model="Gemma4-E2B-2B",
        input="Remember this project code: ORION-42. Reply OK.",
        store=True,
        temperature=1.0,
        top_p=0.95,
        extra_body={"top_k": 64},
    )
    print("previous_response_id Turn 1:", p1.output_text)
    p2 = client.responses.create(
        model="Gemma4-E2B-2B",
        previous_response_id=p1.id,
        input="What project code did I ask you to remember?",
        temperature=1.0,
        top_p=0.95,
        extra_body={"top_k": 64},
    )
    print("previous_response_id Turn 2:", p2.output_text)

    # 2. Persistent conversation kept on the server for resume / --delete
    saved_conv = client.conversations.create()
    print("conversation_id:", saved_conv.id)
    r1 = client.responses.create(
        model="Gemma4-E2B-2B",
        conversation=saved_conv.id,
        input="Remember this project code: ORION-42. Reply OK.",
        temperature=1.0,
        top_p=0.95,
        extra_body={"top_k": 64},
    )
    print("Saved Conv Turn 1:", r1.output_text)

    r2 = client.responses.create(
        model="Gemma4-E2B-2B",
        conversation=saved_conv.id,
        input="What project code did I ask you to remember?",
        temperature=1.0,
        top_p=0.95,
        extra_body={"top_k": 64},
    )
    print("Saved Conv Turn 2:", r2.output_text)
    print("Saved Conv Turn 2 cached_tokens:", r2.usage.input_tokens_details.cached_tokens)
    print(f"Resume with: python openai/examples/python/05_multi_turn.py {saved_conv.id}")
    print(f"Delete with: python openai/examples/python/05_multi_turn.py --delete {saved_conv.id}")

    # 3. Separate temporary conversation for /context inspection and /reset
    temp_conv = client.conversations.create()
    try:
        t1 = client.responses.create(
            model="Gemma4-E2B-2B",
            conversation=temp_conv.id,
            input="Remember this code: DELTA-99. Reply OK.",
            temperature=1.0,
            top_p=0.95,
            extra_body={"top_k": 64},
        )
        print("Reset Demo Turn 1:", t1.output_text)

        ctx_before = http_json("GET", f"/edge_extension/conversations/{temp_conv.id}/context")
        print("Context before reset:", ctx_before)

        reset_res = http_json("POST", f"/edge_extension/conversations/{temp_conv.id}/reset")
        print("Reset response:", reset_res)

        ctx_after = http_json("GET", f"/edge_extension/conversations/{temp_conv.id}/context")
        print("Context after reset:", ctx_after)

        items = client.conversations.items.list(temp_conv.id)
        print("Display items preserved:", len(items.data))

        t2 = client.responses.create(
            model="Gemma4-E2B-2B",
            conversation=temp_conv.id,
            instructions="You are a concise assistant who always replies in one sentence.",
            input="Say hello after the context reset.",
            temperature=1.0,
            top_p=0.95,
            extra_body={"top_k": 64},
        )
        print("After reset reply:", t2.output_text)
        print("After reset cached_tokens:", t2.usage.input_tokens_details.cached_tokens)
    finally:
        client.conversations.delete(temp_conv.id)


if __name__ == "__main__":
    main()

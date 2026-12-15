# Examples

## Overview

| Example | What it shows |
| --- | --- |
| [python/01_text_chat.py](python/01_text_chat.py) | Streaming text chat with optional `--thinking` reasoning mode and `--no-async-init` flag |
| [python/02_image_chat.py](python/02_image_chat.py) | Single-image multimodal understanding using the 5-bucket Vision Encoder |
| [python/03_audio_chat.py](python/03_audio_chat.py) | Audio understanding (up to 30 s WAV/FLAC/MP3) using the Audio Encoder |
| [python/04_video_chat.py](python/04_video_chat.py) | Local video understanding, `inspect_video`, `preprocess_video`, `[start_s, end_s]` slicing, `count_tokens`, and `video_options` |
| [python/05_multi_turn.py](python/05_multi_turn.py) | Multi-turn `DynamicCache` reuse, disk snapshot save/load, `cache.query()` context budget, and `cache.reset()` |
| [python/06_concurrency.py](python/06_concurrency.py) | Single-instance multi-stream concurrency (`max_concurrency=2`) for text and video with isolated `DynamicCache` sessions |
| [python/07_tool_calling.py](python/07_tool_calling.py) | Native tool calling (two-turn `DynamicCache` KV reuse loop) and grammar-constrained `json_schema` structured output |

## Before you run

Complete [Install](../README.md#1-install) and [Get the model](../README.md#2-get-the-model). Run every command from the Demo root in the activated environment. Stop the Web Demo first; examples and the Web Demo share the NPU.

## Python examples

### 01_text_chat.py

Streaming text chat with recommended sampling parameters, optional `--thinking` reasoning mode, and asynchronous model loading enabled by default (`--no-async-init` to disable).

```bash
python examples/python/01_text_chat.py
python examples/python/01_text_chat.py --thinking
```

| Option | Default | Purpose |
| --- | --- | --- |
| `--thinking` | off | Enable reasoning mode (`thinking=True`) and print thinking and answer sections separately |
| `--no-async-init` | off (`async_init=True`) | Disable asynchronous multi-shard model initialization (`async_init=False`) |
| `--prompt` | built-in | Override the default user prompt |

Output:

```text
On-device NPU inference improves privacy by keeping sensitive data localized, preventing it from being transmitted to external servers. It reduces latency because processing happens locally, eliminating the network delay associated with cloud-based inference.
finish_reason: stop
statistics: {'cached_tokens': 0, 'context_tokens': 36, 'decode_tokens_per_second': 32.3, 'generated_tokens': 42, 'lm_ttft_ms': 109.2, 'new_prefill_tokens': 36, 'total_native_request_ms': 1410.3}
```

### 02_image_chat.py

Single-image understanding using the bundled asset `examples/assets/sample_image.png` with recommended sampling parameters.

```bash
python examples/python/02_image_chat.py
```

Output:

```text
Answer: The image displays a solid red circle centered on a white background.
finish_reason: stop
statistics: {'cached_tokens': 0, 'context_tokens': 230, 'decode_tokens_per_second': 31.0, 'generated_tokens': 13, 'lm_ttft_ms': 172.7, 'new_prefill_tokens': 230, 'total_native_request_ms': 640.6, 'vision_ms': 334.1}
```

### 03_audio_chat.py

Audio speech transcription using the bundled asset `examples/assets/sample_audio.wav` with recommended sampling parameters.

```bash
python examples/python/03_audio_chat.py
```

Output:

```text
Answer: Hello, welcome to OnDevice AI.
finish_reason: stop
statistics: {'audio_encode_ms': 174.3, 'cached_tokens': 0, 'context_tokens': 82, 'decode_tokens_per_second': 30.5, 'generated_tokens': 8, 'lm_ttft_ms': 126.9, 'new_prefill_tokens': 82, 'total_native_request_ms': 440.7}
```

### 04_video_chat.py

Local video understanding using `examples/assets/sample_video.mp4`, covering `inspect_video`, `preprocess_video(..., include_frames=True)`, `[start_s, end_s]` time slicing, `count_tokens`, and `video_options`.

```bash
python examples/python/04_video_chat.py
```

Output:

```text
inspect_video: {'codec': 'h264', 'duration_s': 4.0, 'format': 'mp4', 'fps': 10.0, 'frame_count': 40, 'has_audio': False, 'height': 240, 'keyframe_count': 4, 'path': 'examples/assets/sample_video.mp4', 'size_bytes': 8564, 'tokens_per_frame': 192, 'vit_bucket': 'landscape_4_3', 'width': 320}
preprocess_video: frames=2, bucket=landscape_4_3 (768x576), est_tokens=388, timestamps=[2.0, 3.9], timings={'decode_ms': 2.41, 'probe_ms': 0.0, 'scale_ms': 3.87, 'total_ms': 7.0}
decoded RGB frame bytes per frame: 1327104
count_tokens: {'fits': True, 'input_tokens': 809, 'cached_tokens': 0, 'new_prefill_tokens': 809, 'context_capacity': 8192, 'context_usable_tokens': 8158, 'reserved_output_tokens': 0}
Full video answer: Here are the shapes and colors shown in the images, in the order they appear:

1.  **Red Circle:** A solid red circle on a white background.
2.  **Blue Square:** A solid blue square on a white background.
3.  **Green Diamond:** A solid green diamond shape on a white background.
4.  **Yellow Rectangle:** A solid yellow rectangular shape on a dark blue background.
finish_reason: stop
statistics: {'cached_tokens': 0, 'context_tokens': 809, 'decode_tokens_per_second': 30.8, 'generated_tokens': 88, 'lm_ttft_ms': 379.6, 'new_prefill_tokens': 809, 'total_native_request_ms': 3293.0, 'video_preprocess_ms': 11.2, 'vision_ms': 982.3}
Sliced video answer: Based on the image you provided, the second half of the video clip (which is the image displayed) contains a **green diamond** shape on a white background.
sliced video_preprocess_ms: 7.26
```

### 05_multi_turn.py

Multi-turn conversation reusing `DynamicCache`, saving and restoring a disk snapshot, inspecting context usage with `cache.query()`, resetting KV immediately with `cache.reset()`, and re-seeding trimmed history.

```bash
python examples/python/05_multi_turn.py
```

Output:

```text
Turn 1: OK
Turn 1 cached_tokens: 0
Turn 2: You asked me to remember the project code **ORION-42**.
Turn 2 cached_tokens: 37
Restored Turn 3: ORION-42
Restored cached_tokens: 81
Before reset: {'context_capacity': 8192, 'context_usable_tokens': 8158, 'logical_history_tokens': 81, 'remaining_tokens': 8077, 'system_tokens': 12, 'turn_tokens': [25, 44], 'turns': 2, 'valid': True}
After reset: {'context_capacity': 8192, 'context_usable_tokens': 8158, 'logical_history_tokens': 0, 'remaining_tokens': 8158, 'system_tokens': 0, 'turn_tokens': [], 'turns': 0, 'valid': True}
After reset + re-seed: Your secret number is **739**.
Final cache query: {'context_capacity': 8192, 'context_usable_tokens': 8158, 'logical_history_tokens': 81, 'remaining_tokens': 8077, 'system_tokens': 12, 'turn_tokens': [44, 25], 'turns': 2, 'valid': True}
```

### 06_concurrency.py

Single-instance concurrency (`max_concurrency=2`) running concurrent text streams and concurrent sliced video clips (`[0.0, 2.0]` and `[2.0, 4.0]`) with isolated `DynamicCache` sessions.

```bash
python examples/python/06_concurrency.py
```

Output:

```text
=== Concurrent text sessions ===
[Alice] Turn 1 streaming started...
[Bob] Turn 1 streaming started...
[Alice] Turn 2 streaming started...
[Bob] Turn 2 streaming started...
[Alice] Turn 1 (10 chunks): Cobalt blue is a stunning and captivating color.
[Alice] Turn 2 (9 chunks): You said your favorite color is cobalt blue.
[Bob] Turn 1 (10 chunks): Kyoto is a truly beautiful and historic city.
[Bob] Turn 2 (8 chunks): You said your favorite city is Kyoto.
=== Concurrent video sessions ===
[Clip-FirstHalf] video_preprocess_ms=11.5 ms
[Clip-FirstHalf] Turn 1: The image contains a red circle on a white background and a green diamond shape on a white background.
[Clip-FirstHalf] Turn 2: The two colors I just saw in the clip are **red** and **green**.
[Clip-SecondHalf] video_preprocess_ms=13.8 ms
[Clip-SecondHalf] Turn 1: The image contains a green diamond shape on a white background and a yellow rectangle on a dark blue background.
[Clip-SecondHalf] Turn 2: I just saw green and yellow in the first image, and yellow and dark blue in the second image.
```

### 07_tool_calling.py

Native tool calling (two-turn `DynamicCache` KV reuse loop with `tools` and `tool_choice="auto"`) and grammar-constrained `json_schema` structured output with recommended sampling parameters.

```bash
python examples/python/07_tool_calling.py
```

Output:

```text
Capabilities: {'tools': True, 'parallel_tool_calls': True, 'tool_format': 'gemma4', 'response_format': ['text', 'json_object', 'json_schema']}

[Turn 1] finish_reason=tool_calls tool_calls=[{'arguments': '{"city":"Tokyo","unit":"celsius"}', 'id': 'call_90a1b2c30001', 'name': 'get_weather'}]
[Turn 2] cached_tokens=129 finish_reason=stop
[Turn 2] answer: The current weather in Tokyo is sunny with a temperature of 22 degrees Celsius.

[Structured Output] finish_reason=stop
{
  "city": "Tokyo",
  "country": "Japan",
  "population_millions": 13.9
}
```

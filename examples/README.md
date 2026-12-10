# Examples

## Overview

| Example | What it shows |
| --- | --- |
| [python/01_text_chat.py](python/01_text_chat.py) | Streaming text chat with optional `--thinking` reasoning mode and `--async-init` initialization |
| [python/02_image_chat.py](python/02_image_chat.py) | Single-image multimodal understanding using the 5-bucket Vision Encoder |
| [python/03_audio_chat.py](python/03_audio_chat.py) | Audio understanding (up to 30 s WAV/FLAC/MP3) using the Audio Encoder |
| [python/04_video_chat.py](python/04_video_chat.py) | Local video understanding, `inspect_video`, `preprocess_video`, `[start_s, end_s]` slicing, `count_tokens`, and `video_options` |
| [python/05_multi_turn.py](python/05_multi_turn.py) | Multi-turn `DynamicCache` reuse, disk snapshot save/load, `cache.query()` context budget, and `cache.reset()` |
| [python/06_concurrency.py](python/06_concurrency.py) | Single-instance multi-stream concurrency (`max_concurrency=2`) for text and video with isolated `DynamicCache` sessions |

## Before you run

Complete [Install](../README.md#1-install) and [Get the model](../README.md#2-get-the-model). Run every command from the Demo root in the activated environment. Stop the Web Demo first; examples and the Web Demo share the NPU.

## Python examples

### 01_text_chat.py

Streaming text chat with recommended sampling parameters, optional `--thinking` reasoning mode, and optional `--async-init` model loading.

```bash
python examples/python/01_text_chat.py
python examples/python/01_text_chat.py --thinking
```

| Option | Default | Purpose |
| --- | --- | --- |
| `--thinking` | off | Enable reasoning mode (`thinking=True`) and print thinking and answer sections separately |
| `--async-init` | off | Enable optional asynchronous multi-shard model initialization (`async_init=True`) |
| `--prompt` | built-in | Override the default user prompt |

Output:

```text
On-device NPU (Neural Processing Unit) inference improves privacy by processing data locally without sending it to the cloud, thus protecting sensitive information from being exposed. It also reduces latency by offloading computationally intensive tasks directly on the device, enabling faster real-time processing.
finish_reason: stop
statistics: {'cached_tokens': 1, 'context_tokens': 39, 'decode_tokens_per_second': 39.0, 'generated_tokens': 54, 'lm_ttft_ms': 84.3, 'new_prefill_tokens': 38, 'total_native_request_ms': 1437.8}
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
statistics: {'cached_tokens': 0, 'context_tokens': 230, 'decode_tokens_per_second': 28.2, 'generated_tokens': 13, 'lm_ttft_ms': 216.5, 'new_prefill_tokens': 230, 'total_native_request_ms': 723.3, 'vision_ms': 298.0}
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
statistics: {'audio_encode_ms': 164.6, 'cached_tokens': 0, 'context_tokens': 82, 'decode_tokens_per_second': 29.3, 'generated_tokens': 8, 'lm_ttft_ms': 118.4, 'new_prefill_tokens': 82, 'total_native_request_ms': 437.9}
```

### 04_video_chat.py

Local video understanding using `examples/assets/sample_video.mp4`, covering `inspect_video`, `preprocess_video(..., include_frames=True)`, `[start_s, end_s]` time slicing, `count_tokens`, and `video_options`.

```bash
python examples/python/04_video_chat.py
```

Output:

```text
inspect_video: {'codec': 'h264', 'duration_s': 4.0, 'format': 'mp4', 'fps': 10.0, 'frame_count': 40, 'has_audio': False, 'height': 240, 'keyframe_count': 4, 'path': 'examples/assets/sample_video.mp4', 'size_bytes': 8564, 'tokens_per_frame': 192, 'vit_bucket': 'landscape_4_3', 'width': 320}
preprocess_video: frames=2, bucket=landscape_4_3 (768x576), est_tokens=388, timestamps=[2.0, 3.9], timings={'decode_ms': 4.03, 'probe_ms': 0.0, 'scale_ms': 3.01, 'total_ms': 7.88}
decoded RGB frame bytes per frame: 1327104
count_tokens: {'fits': True, 'input_tokens': 809, 'cached_tokens': 0, 'new_prefill_tokens': 809, 'context_capacity': 8192, 'context_usable_tokens': 8158, 'reserved_output_tokens': 0}
Full video answer: Here are the shapes and colors shown in the video, in order:
1. Red circle on a white background.
2. Blue square on a white background.
3. Green diamond on a white background.
4. Yellow rectangle on a dark blue background.
finish_reason: stop
Sliced video answer: The second half of the video clip shows a yellow rectangle on a dark blue background.
```

### 05_multi_turn.py

Multi-turn conversation reusing `DynamicCache`, saving and restoring a disk snapshot, inspecting context usage with `cache.query()`, resetting KV immediately with `cache.reset()`, and re-seeding trimmed history.

```bash
python examples/python/05_multi_turn.py
```

Output:

```text
Turn 1: OK.
Turn 1 cached_tokens: 1
Turn 2: ORION-42
Turn 2 cached_tokens: 41
Restored Turn 3: ORION-42
Restored cached_tokens: 71
Before reset: {'context_capacity': 8192, 'context_usable_tokens': 8158, 'logical_history_tokens': 75, 'remaining_tokens': 8083, 'system_tokens': 11, 'turn_tokens': [35, 29], 'turns': 2, 'valid': True}
After reset: {'context_capacity': 8192, 'context_usable_tokens': 8158, 'logical_history_tokens': 0, 'remaining_tokens': 8158, 'system_tokens': 0, 'turn_tokens': [], 'turns': 0, 'valid': False}
After reset + re-seed: Your secret number is 739.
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
[Alice] Turn 1: Cobalt blue is a vibrant and calming color.
[Alice] Turn 2: You said your favorite color is cobalt blue.
[Bob] Turn 1: Kyoto is known for its temples and serene atmosphere.
[Bob] Turn 2: You said your favorite city is Kyoto.
=== Concurrent video sessions ===
[Clip-FirstHalf] Turn 1: The clip shows a red circle and a green diamond on a white background.
[Clip-FirstHalf] Turn 2: The two colors are red and green.
[Clip-SecondHalf] Turn 1: The clip shows a green diamond and a yellow rectangle on a dark blue background.
[Clip-SecondHalf] Turn 2: The two colors are green and yellow.
```

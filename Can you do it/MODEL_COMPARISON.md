# Model comparison

## Constraints

Everything runs **on the Arduino UNO Q, offline**. The UNO Q has 4 CPU cores, no usable AI accelerator and **3.7 GB of RAM**, and that RAM is shared by the OS, the robot app, the face and smile models and the LLM. The robot also has to stay **safe and responsive**: `/status` must answer immediately, and a stop must work at any time. So the LLM has to be small, fast and predictable. Cloud APIs and large models were ruled out from the start.

## LLMs: qwen2.5:0.5b vs qwen2.5:1.5b

Both models ran on the board through Ollama, with the same system prompt, JSON output mode and temperature 0. Each got the same 12 test sentences, which cover every type of skill: the required "write Hi on the LED matrix and then tell me it is done", yaw, light, wave, photo, LED face, turning, beep, scanning, the full demo, a melody, and one impossible request ("can you make me a burger?").

- **Raw** means the model's own plan was correct (valid JSON, the right skills and arguments, nothing extra).
- **Final** means the plan was correct after our deterministic guardrails (repair rules and a capability check), which is what the robot actually does.

| | **qwen2.5:0.5b** (chosen) | qwen2.5:1.5b |
|---|---|---|
| Raw plan correct | 7 / 12 | **12 / 12** |
| Final plan correct (with guardrails) | **12 / 12** | **12 / 12** |
| Average time per command | **4.5 s** | 12.0 s |
| Slowest command (full demo) | **10.5 s** | 36.4 s |
| Generation speed | **8.9 tokens/s** | 2.9 tokens/s |
| Memory when loaded | **631 MB** | 1173 MB |
| First load from storage | **3 s** | 184 s |

Raw data: [`benchmarks/`](benchmarks/). Benchmark script: [`photographer/tests/bench_llm.py`](photographer/tests/bench_llm.py).

### Where the 0.5B model went wrong (raw)

| Sentence | 0.5B plan | Problem | Guardrail that fixes it |
|---|---|---|---|
| what is your yaw? | `reply("Your yaw is 0.")` | **Invented the answer** instead of reading the gyro | Asked for a reading → add `report(yaw)`, drop the invented reply |
| how bright is it? | `reply("The LED matrix is bright.")` | Invented the answer | Same rule, `report(light)` |
| write Hi on the LED matrix… | only `reply("Hi is done.")` | Left out the LED step | Sentence says "write … on the LED" → add `led_text("Hi")` |
| play happy birthday | skill `"play"` | A skill that doesn't exist | Notes and song names are read from the sentence → `melody(song="birthday")` |
| can you make me a burger? | scan → wait → smile → photo | **A confident plan for an impossible request** | Capability check: nothing the robot can do → chat reply ("Sorry, I can't make food…") |

The 1.5B model made none of these mistakes.

The benchmark also found **a bug in our own guardrails**. For "show a sad face on the LED", both models planned it correctly, but a repair rule turned it into LED *text* reading "a sad face". The first run scored 9/12 (0.5B) and 11/12 (1.5B) after guardrails. After fixing that rule and adding the invented-answer rule, both reached 12/12.

### Why we chose qwen2.5:0.5b

1. **Speed matters more than raw accuracy here.** A command is planned in about 4.5 s instead of 12 s, and the full demo in 10.5 s instead of 36 s. A person waiting in front of a robot photographer notices a 30-second pause.
2. **Memory.** At 631 MB, it leaves room on the 3.7 GB board for the vision models (YuNet + FER+), OpenCV, the camera stream and the OS. The 1.5B model takes almost twice as much.
3. **The mistakes are predictable and cheap to fix.** The 0.5B model fails in the same few ways: it leaves out steps, invents answers, uses wrong skill names, and plans things for impossible requests. Each is caught by a few lines of deterministic code. Those guardrails don't depend on the model, so they would protect a bigger model too.
4. **It knows its limits only because of the guardrails.** On its own, the 0.5B model happily "plans" a burger. The capability check runs before the LLM, so impossible requests never produce a garbage plan.

**Trade-off:** the 1.5B model would need fewer guardrails and would handle unusual wording better. On a faster board (see "What we'd do next") it would be the better choice.

**Caveats:** 12 sentences, one run each at temperature 0. The chat replies (for things that aren't commands) also use the 0.5B model and sometimes get the robot's own abilities wrong. The skill planner is not affected.

## Vision models

| Task | Model A | Model B (chosen) | Result |
|---|---|---|---|
| Face detection | Haar cascade (OpenCV, 2001) | **YuNet** (small CNN, run with onnxruntime) | YuNet handles poor lighting, turned heads and smaller faces. It found a face with a hand over the mouth, where Haar found none. It's slower: about 55 ms vs 200 ms per frame. |
| Smile detection | Haar smile cascade | **FER+** (expression CNN, 8 emotions) | FER+ gives a confidence instead of yes/no: **94%** for a big smile, **81%** for a slight closed-mouth smile, **0%** for a neutral face. We trigger at 85%. |

The board's OpenCV build has no neural-network (dnn) module, so both CNNs run through **onnxruntime**, with our own pre- and post-processing (letterbox, anchor decoding, non-max suppression). Detection runs in a background thread, so the live video stays smooth (about 9 fps) while faces are checked 2–3 times a second.

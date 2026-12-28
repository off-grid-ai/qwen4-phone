# Turn the old phone in your drawer into your own private AI

![Qwen4-35B-A3B on a 2020 OnePlus Nord](docs/img/hero.jpg)

Run Qwen4-35B, a 35-billion-parameter model, on an Android phone you already own, and use it from your laptop or anywhere else.
No subscription and no per-token bill.

**On a 2020 OnePlus Nord it runs the full 8 experts at <!-- n:bench.rows.1.tok_s -->7.7-8.8<!-- /n --> tokens a second on code, or <!-- n:bench.rows.2.tok_s -->10.7-11.3<!-- /n --> in the 4-expert fast mode.**
All of it runs on the phone's own chip, with no GPU and no cloud, in about <!-- n:headline.ram_gb -->8<!-- /n --> GB of RAM.

It's built on NVQ2, our 2-bit expert format, and that's part of [OGAI-E](https://github.com/off-grid-ai/ogai-e), our open-source
engine for running AI on every device you own. If you want AI inside your own app, start there.

## Is 2-bit lobotomized? The benchmarks

![Benchmarks vs full Qwen4 Q8](docs/img/bench.jpg)

![Repetition loops](docs/img/loops.jpg)

![Speed vs quality by expert count](docs/img/speedq.jpg)

Same prompts, greedy decoding, against the full Qwen4-35B-A3B Q8_0:

<!-- numbers:bench -->
| | GSM8K | MMLU | HumanEval | MBPP | IFEval (strict) | Code tok/s on the Nord |
|---|---|---|---|---|---|---|
| Full Q8_0, 8 experts | 97.2 | 86.1 | 92.7 | 86.0 | 80.0 | PC only |
| **Phone build, 8 experts (default)** | **93.0** | **85.7** | **88.4** | **79.8** | **76.7** | **7.7-8.8** |
| Phone build, 4 experts (fast mode) | 80.6 | 77.9 | 76.8 | 70.0 | 50.8 | 10.7-11.3 |
| Full Q8_0, 4 experts | 83.2 | 82.5 | 81.7 | 74.7 | 55.6 | PC only |
<!-- /numbers:bench -->

- At 8 experts the 2-bit phone build is within 3-6 points of the full model, and level on MMLU (85.7 vs 86.1).
- Repetition loops across <!-- n:loops.total -->1,462<!-- /n --> answers: full Q8_0 <!-- n:loops.bars.0.1 -->0<!-- /n -->, phone build at 8 experts <!-- n:loops.phone8 -->7<!-- /n -->, at 4 experts <!-- n:loops.bars.3.1 -->87<!-- /n -->.
- 4 experts is the fast mode, and it is what costs quality: the full model at 4 experts drops almost as much.
- The phone runs 8 experts by default. For speed, set `NORD_TOPK=4` in `engine.args` on the phone.

Every question, answer and score is in [bench/results](bench/results), with the method in [BENCHMARKS.md](docs/BENCHMARKS.md).

You don't set any of it up by hand. Open your coding agent in this repo, plug in your phone and say:

> This is my phone. Get Qwen4 running on it.

## What your agent does for you

![Set it up with one sentence](docs/img/setup.jpg)

Any coding agent that can run a shell works, like Claude Code or Codex. It follows [AGENTS.md](AGENTS.md) and takes you
from a phone in a drawer to an AI you can talk to from anywhere:

1. **Checks your phone.** It reads the chip, RAM and free space, and tells you straight away if your phone can run it.
2. **Walks you through rooting.** It finds the cleanest route for your exact model and tells you what to tap on the phone.
   Unlocking the bootloader wipes the phone, so it asks before it starts.
3. **Downloads the model.** It's about 24 GB, and every file gets checked so a broken download never makes it onto the phone.
4. **Fits it to your phone.** It works out how many experts your RAM can keep in memory, picks the fastest cores and
   sets the phone up to run flat out.
5. **Starts your chat server.** The phone turns its screen off and serves the model over Wi-Fi.
6. **Sets up Tailscale with you.** You install Tailscale on the phone and sign in with the same account as your laptop,
   and the agent checks the connection works. After that you can reach your phone from anywhere.
7. **Tests it.** It runs the same eight prompts we check every release on, confirms the answers match ours word for
   word and measures your speed.

You end up with your own chat page at `http://<your-phone>:8080`, plus an OpenAI-compatible address at
`http://<your-phone>:8080/v1`, so any app that speaks the OpenAI API can run on your phone instead.

What it handles:
- **Photos.** Send a picture the OpenAI way and it answers about it. On the Nord a photo takes about 17 seconds to read,
  and a full answer comes back in about 33 seconds. See [engine/vision](engine/vision/README.md).
- **Tool calls.** Pass OpenAI `tools` and it calls them, so apps can let it read a web page or search.
- **Long chats.** Context grows with your phone's RAM, with no 32K cap. A 28,559-token prompt on the Nord gives the same answer as the full model.
- **Thinking.** Turn it on per request with `chat_template_kwargs: {"enable_thinking": true}`, and the reasoning comes back in `reasoning_content`.
- **Hang-ups.** Close the app mid-answer and the phone stops writing straight away, so it's free for your next question.

You'll need:
- An Android phone from about 2019 on, with 10 GB of RAM or more and about 30 GB free. 12 GB of RAM gets you the Nord numbers above.
- Root. You'll unlock the bootloader and root the phone (the agent walks you through it), because the engine pins
  memory and cores the way a normal app can't, and that's where the speed comes from.
- Tailscale on the phone and on your laptop, so you can reach it from anywhere.

The model files come ready-made, and how we built them is in [PIPELINE.md](docs/PIPELINE.md) if you want to rebuild them.

## What's in here

| Folder | What it does |
|---|---|
| `engine/nord` | The engine: a small C program that runs the model on the phone's CPU, with speculative decoding built in. [OGAI-E](https://github.com/off-grid-ai/ogai-e) carries this repo as `engines/nvq2` |
| `engine/vision` | Photos: the helper that runs Qwen4's vision tower on the phone, and how fast it is |
| `quant` | How the model gets small enough to fit: 2-bit experts, tuned against the full model so quality holds up |
| `phone` | The scripts that run on the phone: chat server, start and stop, file push |
| `engine/gate` | The speed test we ship by: same prompts, two runs, and it stops if the phone gets hot |
| `calib` | Text we test quality on |
| `docs` | Every headline number lives in [numbers.json](docs/numbers.json): change it there and run `python3 docs/cards/build.py` to rebuild the README tables and cards. How every model file was made ([PIPELINE.md](docs/PIPELINE.md)) and what we tried along the way ([HISTORY.md](docs/HISTORY.md)) |
| `devices` | One profile per phone. Your agent adds yours |
| `bench` | The benchmark harness and every per-question result |
| `results` | Logs from every run, so you can check our numbers |

## How it gets this fast

![How a 35B model fits on a phone](docs/img/fits.jpg)

![3 to 4 words every pass](docs/img/speed.jpg)

![Where each token's time goes](docs/img/time.jpg)

Qwen4-35B-A3B only uses a few billion parameters for each word it writes, so a phone can keep up if the right parts
are in memory when they're needed.
- **Small experts.** Each of the 256 experts per layer is squeezed to about 2 bits and tuned so its answers stay close to the full model.
- **Hot experts in RAM.** The ones that fire most stay in memory, and the rest load from storage when they're called. Your
  phone's RAM decides how many stay in, and the agent sets that for you. At the default that's about <!-- n:headline.ram_gb -->8<!-- /n --> GB, and the
  memory table is in [BENCHMARKS.md](docs/BENCHMARKS.md).
- **Guessing ahead.** A small head guesses the next several words and the big model checks them all in one pass, so
  each pass usually gives you three or four words instead of one.
- **Shipped only when it wins.** Every change has to be faster on the phone and match the full model on held-out text before it goes live.

## How we got here

![From 3.8 to 11.9 tokens a second](docs/img/climb.jpg)

![What we tried and ruled out](docs/img/ruled.jpg)

The full log is in [HISTORY.md](docs/HISTORY.md).

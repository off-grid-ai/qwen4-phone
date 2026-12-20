# Playbook: get Qwen4 running on this phone

You're a coding agent. The person you're working with has an Android phone on USB and wants Qwen4 running on it,
reachable from anywhere. Work through the steps in order. Each step says what done looks like. Talk to them in plain,
short sentences, and ask before anything that wipes or changes their phone.

There are two kinds of files here:
- **The model pack** is the same for every phone: Qwen4-35B-A3B squeezed to fit, plus the engine binary. You download it.
  You never rebuild it on the person's machine. How it's made is in `docs/PIPELINE.md`, and that's for maintainers only.
- **The device profile** (`devices/<phone>.yaml`) is what fits the pack to this phone. You write it with the probe.

## 1. Probe the phone
Turn on USB debugging (Settings, About phone, tap Build number seven times, then Developer options, USB debugging).
```bash
probe/probe.sh
```
Done when `devices/<phone>.yaml` exists. Read it with them:
- `isa` must include `dotprod`. Most phones from 2019 on have it (Snapdragon 730/765/855 and newer, Dimensity, Tensor,
  Exynos 9820 and newer). If it's missing, stop here and tell them: their chip predates the instructions the engine uses.
- `ram_kb`: 12 GB is what we've tested end to end, and `phone/mkargs.py` stops below about 10 GB.
- `data_free_gb`: the pack takes about 24 GB, so ask for 30 GB free.

## 2. Root the phone
The engine pins memory and cores, sets the CPU to full speed and keeps Android from swapping it out. All of that needs root.
- Find this phone's route with its `model` and `id` from the profile: the LineageOS wiki page for the codename is the
  cleanest (unlock the bootloader, flash LineageOS, then Magisk). If there's no LineageOS build, use Magisk on the stock firmware.
- Unlocking the bootloader **wipes the phone**. Tell them that in one line and wait for a yes before you start.
- They'll need to tap through prompts on the phone, so say exactly what to tap.
Done when `probe/probe.sh` shows `root: yes`.

## 3. Get the pack
```bash
pack/fetch.sh ~/qwen4-pack
```
Done when every file in `pack/manifest.json` is there and its sha256 matches (fetch.sh checks).

The runtime (`PACK_DIR/runtime/SHA256SUMS`: the engine, chat server, tokenizer exports and web
vocabulary) is distributed alongside the pack; it is not one of the model files listed in the
manifest. Check that it exists and verify it:

```bash
(cd ~/qwen4-pack/runtime && sha256sum -c SHA256SUMS)
```

If the downloaded pack has no `runtime/`, stop before pushing and ask the maintainers for the
prepared runtime. A maintainer with Android NDK and `gguf==0.19.0` can produce it using
`phone/RUNTIME.md`. The phone user must not need an NDK or Python packages.

## 4. Put it on the phone
```bash
phone/push.sh devices/<phone>.yaml ~/qwen4-pack
adb shell su -c 'sh /data/local/tmp/nord/tune.sh'
```
push.sh copies the pack (it resumes if the cable drops), writes `engine.args` for this phone with `phone/mkargs.py`
and shows it. Check the lines at the top: how many experts stay in RAM, which cores run the engine, and the context
(`CTX=`, in tokens). mkargs keeps the experts the phone needs for its speed and gives the rest of the RAM to context.
If they want more context than that, run `CTX=65536 phone/push.sh devices/<phone>.yaml ~/qwen4-pack` (or
`phone/mkargs.py devices/<phone>.yaml --ctx 65536`): fewer experts stay in RAM, so answers get a little slower.
nordchat and the engine both take the context from that `CTX=` line.
tune.sh sets the CPU governor to performance and turns swap off. It's safe to run again after every reboot.

## 5. Start it
```bash
adb shell su -c 'sh /data/local/tmp/chat/chat.sh server'
curl http://<wifi_ip>:8080/health
```
`server` mode frees RAM, turns the screen off and keeps Wi-Fi awake. Done when health says `{"status":"ok"}`.
The first answer takes a minute while the model loads.

## 6. Reach it from anywhere
Ask them to install Tailscale on the phone (Play Store or F-Droid), sign in with the same account as their laptop,
and turn on Always-on VPN for it (Settings, Network, VPN, Tailscale, Always-on).
Run `probe/probe.sh` again. Done when the profile has a `tailscale_ip` and `curl http://<tailscale_ip>:8080/health`
works from their laptop. Give them their chat page, `http://<tailscale_ip>:8080`, and tell them any app that speaks
the OpenAI API can use `http://<tailscale_ip>:8080/v1`.

## 7. Check it
```bash
gate/check.sh devices/<phone>.yaml
```
This runs the same eight prompts we test every release on. It checks the answers match ours word for word (the
engine is exact, so any difference means something's broken) and measures speed. It stops if the phone gets hotter
than 46 °C. Add the result to `notes` in the profile, and give them the numbers and their address.

## If something goes wrong
- `E engine busy`: another run is still going. `chat.sh stop`, then start again.
- Slow, and `storage_read_mbs` is low: fewer experts fit in RAM than the pack wants, so more come off flash. Close
  everything else on the phone and use `server` mode.
- Too hot: the phone throttles past about 45 °C. Take the case off, keep it off the charger pad, and give it air.

## Older phones (no dot-product)
The engine's kernels need ARMv8.2 dot-product. Phones without it (Snapdragon 835 and older, Cortex-A53/A73 only)
need a fallback kernel that isn't written yet.

# accelerator-npu

Intel NPU execution backend for the FlossWare accelerator contracts:
OpenVINO GenAI `LLMPipeline` on the NPU via NPUW, behind the
[vendor-neutral contract layer](https://github.com/FlossWare/accelerator).

Design issue: [thinkpad-p1-gen8 #30](https://github.com/FlossWare/thinkpad-p1-gen8/issues/30).
The machine-specific configuration and validation for the ThinkPad P1 Gen 8
stay in [thinkpad-p1-gen8](https://github.com/FlossWare/thinkpad-p1-gen8);
this repo carries no ThinkPad-only assumptions.

## What it enforces

- **The KV window is `MAX_PROMPT_LEN + MIN_RESPONSE_LEN` tokens** (prompt +
  generated combined). The NPU *silently truncates* beyond it — so this
  backend refuses such requests at admission with the exact numbers
  instead of letting generation die quietly
  ([docs/npu-early-stop-investigation.md](docs/npu-early-stop-investigation.md)).
- **Discovery ≠ readiness ≠ execution.** `NpuDeviceProvider` reports PCI
  presence, driver binding, and the `/dev/accel` node as *separate facts*
  with reasons; only a completed result's `executed_on` claims execution.
- **No silent fallback.** An unavailable NPU raises `DEVICE_UNAVAILABLE`;
  an NPU request never runs on CPU or GPU.
- **Truthful results.** Token counts come from the model's tokenizer, and
  `finish_reason` is inferred conservatively from counts (GenAI's
  `generate()` exposes no stop reason): `LENGTH` at the KV boundary,
  `MAX_TOKENS` at the request limit, else `END_TURN`.

## Layout

```
accelerator_npu/
  backend.py       OpenVinoNpuBackend (NPUW props, KV-window admission,
                   truthful finish reasons; pipeline_factory/token_counter
                   injection points for stub tests)
  devices.py       NpuDeviceProvider (sysfs discovery vs readiness)
docs/              npuw-tuning, npu-early-stop investigation,
                   driver-compiler (moved from thinkpad-p1-gen8, history kept)
tests/
  test_npu_conformance.py   shared backend conformance suite vs stub pipeline
  test_devices.py           device provider vs fixture sysfs trees
```

## Testing

CI runs everything stub-based — no OpenVINO, no NPU, stdlib-only besides
the contracts package:

```
python3 -m pip install pytest git+https://github.com/FlossWare/accelerator.git
python3 -m pytest tests/ -v
```

On a machine with a real NPU, hardware runs additionally require the
OpenVINO 2026.5 + GenAI `releases/2026/5` stack and
`IE_NPU_COMPILER_TYPE=PLUGIN` (platform 3720) — see
[docs/driver-compiler.md](docs/driver-compiler.md) and the
[thinkpad environment doc](https://github.com/FlossWare/thinkpad-p1-gen8/blob/main/docs/environment.md).

## Status

- [x] `OpenVinoNpuBackend` implementing the accelerator contracts
- [x] KV-window admission checks with exact-number refusals (#30)
- [x] `NpuDeviceProvider` discovery/readiness with reasons
- [x] Shared conformance suite passing against a stub pipeline
- [x] NPU docs moved from thinkpad-p1-gen8 (history preserved)
- [ ] Hardware-gated execution tests on the P1 Gen 8 (run on the machine)
- [ ] Serving prototype consuming this backend (with the adapter migration, #28)

## License

[MIT](LICENSE) — FlossWare.

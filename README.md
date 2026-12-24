# accelerator-serving

The reference HTTP serving stack on the
[FlossWare accelerator contracts](https://github.com/FlossWare/accelerator):
one persistent OpenVINO pipeline per worker, bounded FIFO admission,
session isolation, graceful shutdown — and protocol endpoints translated
by `accelerator.adapters` (honest usage, reported stop reasons, no fake
streaming; thinkpad-p1-gen8 issue #24).

Extracted from [thinkpad-p1-gen8](https://github.com/FlossWare/thinkpad-p1-gen8)
with git history.  Design issues:
[#26–#28](https://github.com/FlossWare/thinkpad-p1-gen8/issues/26).  The
machine-specific environment (OpenVINO install layout,
`IE_NPU_COMPILER_TYPE=PLUGIN`, model store) lives in the
[machine repo](https://github.com/FlossWare/thinkpad-p1-gen8) — this repo
carries no ThinkPad-only assumptions.

## Endpoints

| Endpoint | Protocol | Notes |
|---|---|---|
| `POST /v1/messages` | Anthropic Messages (text-only) | tokenizer-true usage, reported `stop_reason`, `stream` refused |
| `POST /v1/chat/completions` | OpenAI Chat Completions (text-only) | same honesty rules |
| `POST /generate`, `POST /reset` | native REST | explicit sessions, bounded history |
| `GET /health`, `POST /shutdown` | ops | queue/session/worker telemetry, orderly drain |

Full semantics: [docs/serving.md](docs/serving.md).  The contract
authority is [accelerator's docs/contracts.md](https://github.com/FlossWare/accelerator/blob/main/docs/contracts.md).

## Layout

```
serving/
  server.py             the server: workers, sessions, protocol handlers
  bench_serving.py      benchmark client (sequential/concurrent modes)
  m1_server_probe.py    M1 probe: sustained load + thermal context
  npu-ollama-shim.py    Ollama-API shim onto an OpenVINO NPU pipeline
  test_server.py        behaviour tests over a stub pipeline (no hardware)
  test_bench_client.py  benchmark-client tests
  results/              measured results (historical record)
docs/
  serving.md            design + reproduction
```

## Testing

CI runs everything stub-based — no OpenVINO, no NPU/GPU:

```
python3 -m pip install pytest git+https://github.com/FlossWare/accelerator.git
python3 -m pytest serving/ -v
```

On the machine: `source /path/to/thinkpad-p1-gen8/scripts/env.sh` first
(see [docs/serving.md](docs/serving.md) "Reproduce").

## Status

- [x] Protocol endpoints via `accelerator.adapters` (#28, thinkpad #24)
- [x] Execution path on the contracts: each Worker lane is an
      accelerator-npu / accelerator-gpu backend behind a
      `BoundedFifoScheduler` — admission, dispatch, expiry, and
      cancellation are the scheduler's; execution is the backend's;
      deadlines span queue wait AND execution (#27, #28)
- [x] The full stub-based behaviour suite passes unchanged (48 tests:
      sessions, races, shutdown drain, protocol honesty)

## License

[MIT](LICENSE) — FlossWare.

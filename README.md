# ai-fit

[![CI](https://github.com/stacked-gg/ai-fit/actions/workflows/ci.yml/badge.svg)](https://github.com/stacked-gg/ai-fit/actions/workflows/ci.yml)
![License: MIT OR Apache-2.0](https://img.shields.io/badge/license-MIT%20OR%20Apache--2.0-blue)

**Which local LLM fits on this machine right now, without making it lag?**

One command, about 40 ms, one JSON answer. A 0.3 MB binary with zero crate dependencies.

A model that fits on paper can still freeze a PC when a game and a browser already hold half the VRAM. `ai-fit` looks at what is free at this moment, keeps a safety margin, and tells your app where to run the model: on the GPU, split between GPU and RAM, on the CPU, or in the cloud.

This is a real result from a desktop with an RTX 2060 6 GB and 16 GB of RAM, with everyday apps open and 3.7 GiB of VRAM free (Q4_K_M, 8k context):

| Model | Answer | Layers on GPU |
|---|---|---|
| 1B | `gpu` | 29 of 29 |
| 3B | `partial_offload` | 33 of 37 |
| 8B and larger | `cloud` | not enough free memory |

Close or open something heavy, run it again, and the answer can change, because it depends on what is free right now.

## Why use it

- **Live numbers.** Free VRAM comes from NVML or the operating system, not from a table of GPU specs.
- **Ready for llama.cpp.** `gpu_layers` is the value to pass to `-ngl`.
- **Easy to embed.** Call the binary from Tauri, Electron or Python, or use it as a Rust crate.
- **Battery aware.** It avoids draining a laptop with CPU inference.
- **Private.** It makes no network requests.

## Install

```
cargo install --git https://github.com/stacked-gg/ai-fit
```

## Usage

```
ai-fit                                   check common sizes from 1B to 70B
ai-fit --params 8B --quant Q4_K_M        check one model
ai-fit --params 8B --context 32k --pretty
```

The default output is one line of JSON on stdout. Errors go to stderr with a non-zero exit code. `--pretty` indents the same JSON for reading. Run `ai-fit --help` for every option.

Shortened output of `ai-fit --params 3B --pretty`:

```json
{
  "fit": {
    "placement": "partial_offload",
    "reason": "fits",
    "gpu_index": 0,
    "gpu_layers": 34,
    "total_layers": 37
  }
}
```

A `cloud` answer is a normal result, so the exit code is still 0. Its `reason` is one of `not_enough_memory`, `too_slow_on_host`, `cpu_too_old`, `on_battery` or `battery_low`.

### Python

```python
import json, subprocess

report = json.loads(subprocess.check_output(["ai-fit", "--params", "8B"]))
print(report["fit"]["placement"])
```

### Electron / Node

```js
const { execFileSync } = require("node:child_process");

const report = JSON.parse(execFileSync("ai-fit", ["--params", "8B"]));
console.log(report.fit.placement);
```

### Rust / Tauri

```rust
use ai_fit::{Model, Policy, Quant, check, probe};

let hardware = probe().expect("system memory is readable");
let model = Model::new(8_000_000_000, Quant::find("Q4_K_M").unwrap(), 8192);
let fit = check(&hardware, &model, &Policy::default());
println!("{:?}", fit.placement);
```

## How it decides

- Memory need is weights, plus an f16 KV cache, plus a runtime allowance. It is an estimate. Pass `--layers` and `--kv-width` for a closer one.
- 10% of VRAM (at least 512 MiB) and 10% of RAM (at least 1.5 GiB) stay free for the rest of the system.
- At most 6 GiB of weights may run from system RAM. Above that, it answers `cloud` because generation would be slow.
- On battery it avoids CPU inference. At 20% charge or in battery saver mode it always answers `cloud`.

## Support

| Platform | GPU source | Status |
|---|---|---|
| Windows, NVIDIA | NVML | Tested on an RTX 2060, matches `nvidia-smi` |
| Windows, AMD and Intel | DXGI and WDDM statistics | Written, not tested on real hardware |
| Linux, NVIDIA | NVML | Written, not tested on real hardware |
| Linux, AMD | sysfs | Written, not tested on real hardware |
| Linux, Intel integrated | sysfs | Written, not tested on real hardware |
| macOS | none | Not supported yet |

CI runs the tests on Windows and Linux, but its machines have no GPU.

## Roadmap / Contributions Welcome

- **macOS and Apple Silicon.** Unified memory maps well to the existing integrated GPU path. The work is a new `src/platform/macos.rs` that provides `ram`, `gpus`, `power` and `Library`.
- **AMD and Intel reports.** Run `ai-fit --pretty`, compare it with Task Manager or `rocm-smi`, and open an issue with both, even when they agree.
- **Laptops.** Battery and hybrid graphics results from real machines.
- **Real model loads.** Measured memory use from llama.cpp, to check the estimates against.
- **Multiple GPUs.** Today the best single GPU is chosen. Splitting a model across cards is not supported.

Before a pull request, run `cargo test` and `cargo clippy --all-targets -- -D warnings`.

## License

Licensed under either of [MIT](LICENSE-MIT) or [Apache-2.0](LICENSE-APACHE), at your option.

Unless you state otherwise, any contribution you submit for inclusion is dual licensed as above, without additional terms.

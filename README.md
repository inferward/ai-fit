# ai-fit

[![CI](https://github.com/nandor-gulyas/ai-fit/actions/workflows/ci.yml/badge.svg)](https://github.com/nandor-gulyas/ai-fit/actions/workflows/ci.yml)
![License: MIT OR Apache-2.0](https://img.shields.io/badge/license-MIT%20OR%20Apache--2.0-blue)

Tells you which local LLM fits in the VRAM and RAM you have free right now, and what to pass to `-ngl`.

Free VRAM on a desktop is never what the box says. A 6 GB RTX 2060 has about 4.5 GB left with a browser and Discord open, so ai-fit asks the driver instead of assuming an empty card.

```
$ ai-fit check --model qwen2.5-7b --ctx 16384 --kv-quant q8_0
Qwen 2.5 7B  Q4_K_M  context 16384  KV cache q8_0

PARTIAL OFFLOAD  22 of 28 layers on the GPU, 6 in RAM

  Weights (file size)              4461 MiB
  KV cache (all layers)             476 MiB

VRAM   NVIDIA GeForce RTX 2060
  Free now                         4561 MiB
  WDDM reserve                     -450 MiB
  Driver context                   -150 MiB
  Compute buffer                   -225 MiB
  Output layer                     -426 MiB
  Weights, 22 layers              -2934 MiB
  KV cache, 22 layers              -374 MiB
  Left over                           1 MiB

RAM
  Available now                    7685 MiB
  Kept free                       -1024 MiB
  Server process                   -512 MiB
  Weights in RAM                  -1101 MiB
  KV cache in RAM                  -102 MiB
  Left over                        4946 MiB

Warning: Layers in RAM run on the CPU. Expect far lower speed than full GPU

llama-server -m qwen2.5-7b-Q4_K_M.gguf -ngl 23 -c 16384 -np 1 -fa on --cache-type-k q8_0 --cache-type-v q8_0 --cache-ram 0
```

Offline, no telemetry, one 0.6 MB binary.

## Install

```
cargo install --git https://github.com/nandor-gulyas/ai-fit
```

## Usage

```
ai-fit scan                                     all built-in models
ai-fit scan --ctx 32768 --quant Q4_K_M,Q8_0
ai-fit check --model llama3.1-8b --ctx 16384    breakdown and llama-server command
ai-fit hardware                                 GPU and RAM state
```

`scan` picks the most precise quant that runs fully on the GPU (Q3_K_M or better) and falls back to Q4_K_M.

For a model that isn't built in, take these from its `config.json`:

```
ai-fit check --params-b 8.03 --layers 32 --kv-heads 8 --head-dim 128
```

`--simulate-vram-mb` and `--simulate-ram-mb` plan for a different machine. Sizes are in MiB.

Exit codes: 0 fits, 1 error, 2 does not fit, 3 not fully on the GPU (only with `--strict-gpu`).

### JSON

Add `--json` to any command. Shortened:

```json
{
  "schema_version": "2.0",
  "tool_version": "2.0.0",
  "timestamp_unix": 1798376100,
  "hardware": { "os": "windows", "backend": "cuda", "gpus": [], "ram": {} },
  "constraints": {
    "ctx_len": 8192,
    "kv_quant": "f16",
    "vram_reserve_bytes": 471859200,
    "ram_reserve_bytes": 1073741824
  },
  "results": [
    {
      "quant": "Q4_K_M",
      "verdict": "full_gpu",
      "recommended_gpu_layers": 28,
      "total_layers": 28,
      "ngl": 29,
      "gpu": { "total_bytes": 3195174794, "headroom_bytes": 1115521142 },
      "ram": { "total_bytes": 868489265, "shortfall_bytes": 0 }
    }
  ]
}
```

`verdict` is one of `full_gpu`, `partial_offload`, `cpu_only`, `does_not_fit`.

### Library

```rust
use ai_fit::{FitPlanner, FitRequest, HardwareProvider, Quant, SystemHardware, registry};

fn main() -> ai_fit::Result<()> {
    let hardware = SystemHardware.snapshot()?;
    let planner = FitPlanner::new(&hardware, FitRequest::default())?;
    let report = planner.plan(registry::find("llama3.1-8b")?, Quant::Q4KM)?;
    println!("{:?}, -ngl {}", report.verdict, report.ngl);
    Ok(())
}
```

`default-features = false` drops clap.

## How it works

Weights use separate bits per weight for the embeddings, the output layer and the rest, since llama.cpp quantizes them differently. Compared with 32 published GGUF files the size is off by 1.7% at worst.

KV cache is `2 * layers * kv_heads * head_dim * ctx * bytes`, where bytes is 2 for f16, 34/32 for q8_0 and 18/32 for q4_0. Gemma is summed per layer because of its sliding window.

`-ngl` counts the output layer, so a full offload of 32 layers is `-ngl 33`.

On Windows 450 MiB of VRAM stays free by default. When VRAM runs out, WDDM moves things to shared memory instead of failing. On the 6 GB test card that started at about 5.8 GB in use: other programs lost their VRAM first, then shared memory grew. Change the margin with `--vram-reserve-mb`.

The command includes `-np 1 --cache-ram 0`, because by default the server opens 4 slots and can cache up to 8 GiB of prompts in RAM.

## Hardware support

| Hardware | How it is read | State |
|---|---|---|
| NVIDIA on Windows | Live VRAM from NVML | Tested on an RTX 2060 |
| NVIDIA on Linux and WSL2 | Live VRAM from NVML | Builds, not tested on real hardware |
| CPU and RAM | Live available RAM from the OS | Tested on Windows |
| Apple Silicon | Live RAM, GPU limit estimated at 75% of it | Builds, not tested on real hardware |
| AMD and Intel GPUs | Not read, planned as CPU only | Next step: live VRAM |

## Accuracy

VRAM of the `llama-server` process (llama.cpp b13731, RTX 2060) next to the plan, in MiB:

| Model | Context | KV | `-ngl` | Plan | Measured |
|---|---|---|---|---|---|
| Llama 3.1 8B | 8192 | f16 | 22 | 4043 | 3947 |
| Llama 3.1 8B | 32768 | f16 | 14 | 4132 | 4085 |
| Llama 3.1 8B | 32768 | q8_0 | 18 | 4123 | 4079 |
| Qwen 2.5 7B | 16384 | q8_0 | 23 | 4110 | 4021 |
| Mistral 7B | 16384 | f16 | 20 | 4063 | 3937 |
| Llama 3.2 3B | 8192 | f16 | 29 | 3047 | 2969 |
| Qwen 3 4B | 8192 | f16 | 37 | 3761 | 3685 |
| Gemma 3 4B | 8192 | f16 | 35 | 2921 | 2863 |
| Gemma 4 E4B | 8192 | f16 | 43 | 3229 | 3353 |

Gemma 4 E4B is the one that goes over, by less than the reserve. Only the 8B runs used real weights. The others used files with the real header and zeroed tensors, which allocate the same buffers.

## Limitations

- Calibrated on one machine only: Windows 11, RTX 2060, driver 610.88. Other GPUs and drivers may need more or less.
- `-ngl` and `-fa on` follow llama.cpp as of December 2026. Older builds may count layers differently.
- One GPU per model, no splitting. mmproj, draft models and LoRA are not counted.
- Small Macs may give the GPU less than 75% of RAM.

If you have numbers from a `llama-server` log that disagree with `ai-fit check`, please open an issue.

## Upgrading from 1.0

Everything changed: output is a table unless you pass `--json`, the JSON layout and Rust API are new, `--params 8B` is now `check --model` or `--params-b`, and bad arguments exit with 1. AMD/Intel detection, battery rules, the `cloud` answer and the less common quants were removed.

## License

Licensed under either of [MIT](LICENSE-MIT) or [Apache-2.0](LICENSE-APACHE), at your option.

Unless you state otherwise, any contribution you submit for inclusion is dual licensed as above, without additional terms.

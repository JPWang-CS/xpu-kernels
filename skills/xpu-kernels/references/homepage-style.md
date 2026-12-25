# Homepage structure and charts

Place the performance chart directly below the banner, platform badges and navigation. Keep operator and sample counts out of the README and page header. Use counts only in interactive filters and input selectors. Group results by native and composed baselines. Put speedup beside the operator, include dtype with the typical input, and show baseline → XPU times in microseconds. Use the same four columns for both groups and omit msprof task counts from README tables and the interactive page. Keep `kernel_sequence` in benchmark records to validate the baseline. Follow with platform setup and a runnable example. Expand the operator name for summary details and the API link, and link the optimization guide and interactive Pages `#<api>` anchor from the speedup cell. Use one representative workload per API, selected from real model sizes before comparing performance. Preserve small boundary tests as regression evidence. Show every measured ratio for the selected operators without warning badges. Set `"homepage": false` in `tools/operator_catalog.json` to omit an operator from the README, animation and interactive page while keeping its API and complete measurements in the documentation. Use measured device kernel durations for both sides and prefer a matching CANN operator. Only use a composition of individual device operators when no equivalent native API covers the workload. Identify the actual execution path in the table. Never turn the winning baseline into a library timing.

## Performance figures

### RMSNorm

`docs/assets/benchmark-rmsnorm.png` compares CANN native and optimized RMSNorm on Ascend 950DT. It reports msprof kernel latency for BF16 2048×20480 and 4096×20480; both implementations allocate Y/rstd per call. The current figure uses accepted current-contract measurements. Historical GPU comparisons remain in the detailed performance documents under their original numerical convention.

### mHC Post Backward

`docs/assets/benchmark-mhc.png` compares NPU CANN native and xpu-kernels optimized kernel duration with GPU TileLang kernel duration. NPU values use msprof `Task Duration(us)`; GPU values use Nsight Compute `gpu__time_duration.sum`. The charts use the same four shapes, dtype and input distribution on each device, with independently generated device inputs.

The README pairs two horizontal charts on a dark background. Each panel has its own zero-based scale. The detail pages show shape panels in two columns. Both layouts come from `tools/render_homepage_charts.py`. Run its `--check` mode to verify the chart data and PNG metadata.

### Fixed-capacity MoE path

`docs/assets/benchmark-moe.png` shows four selected historical deployment
comparisons from `moe-fixed-capacity-historical.jsonl`. Values are absolute
seconds for the slower rank's whole-model device business interval, one formal
window per arm, on two Ascend 910B3 cards. The candidate combines communication,
three fused kernels, a dedicated EP group and graph adaptation.
The chart shows whole-model device execution intervals; individual-kernel and
migrated JIT measurements use their own records. The full validation record
stays in the operator design document.

Keep this historical chart off the README. Use the three independent 950DT traces for the MoE rows.

## Reading order and references

The README presents a featured comparison and one row per measured API. Link the detailed model matrix with separate GPU columns. Keep the complete API directory in the operator index.

References reviewed:

- [DeepGEMM](https://github.com/deepseek-ai/DeepGEMM): concise library scope, clear requirements and implementation interfaces.
- [FlashInfer](https://github.com/flashinfer-ai/flashinfer): direct installation and executable API examples, with detailed documentation linked separately.
- [TileLang](https://github.com/tile-ai/tilelang): benchmark figures grouped by workload and hardware, backed by detailed benchmark sources.

See [visual asset notes](visual-assets.md) for the masthead and chart production record, and [Benchmark and Profiler](../../../docs/benchmarking.md) for reproduction commands.

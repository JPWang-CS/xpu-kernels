# Homepage structure and charts

## README order

1. Project name, one sentence on scope, platform badges and navigation.
2. Performance animation linked to Pages, followed by the optional two-operator comparison.
3. **⚡ 算子优化** and **🔥 融合算子**. Use the same four columns in both tables. Link to the full measurements and reproduction guide.
4. Quick start with backend-specific installation and one runnable example.
5. Kernel notes with concise implementation details and links to the operator guides.
6. Source, issues, license and back-to-top links.

Keep counts in filters and input selectors. Omit totals, warning badges, task counts and marketing copy. Use direct statements and keep the measured ratios visible.

## Adding an operator

Set `category` in `tools/operator_catalog.json` to `optimization` for 算子优化 (cyan circle) or `fusion` for 融合算子 (purple diamond). README, GIF and Pages use this field. Keep `baseline_label` and `kernel_sequence` tied to the executed reference. Prefer an equivalent CANN operator, otherwise use a composition of device operators. Show that reference in the selected operator's timing details and in the full measurements.

Publish one representative model input per API. Choose the input before comparing implementations. Include the dtype with the shape and report baseline → XPU latency in microseconds. The operator name expands to show its API link. The speedup links to the optimization guide, and ↗ opens the interactive view at `#<api>`. Use `"homepage": false` to keep an operator in the complete records only.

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

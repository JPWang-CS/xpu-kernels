# Visual assets

## Brand masthead

The README uses the full-width `xpu-kernels-banner.png` generated with ImageGen. The dark background and aqua and violet accents match the featured comparison. Keep all measurements in the generated chart.

## Performance charts

Performance charts use the shared Python/Matplotlib renderer `tools/render_homepage_charts.py`. The user selected this route to keep a fixed style across operators. All figures use the same font, colors, panel dimensions, zero-based axes, labels and two-decimal number format. The renderer saves exact benchmark values and style in `performance-chart-data.json` and PNG metadata. Its `--check` mode checks the data and saved image metadata; visual review checks spacing and readability.

`benchmark-rmsnorm.png` uses two vertical-bar panels: gray native and teal optimized. Ascend 950DT BF16 kernel medians come from `rms_norm-msprof.jsonl`. Both implementations allocate Y/rstd per call. Historical GPU values use the prior numerical contract and are retained in detailed historical tables.

`benchmark-mhc.png` uses four panels from the same renderer and preserves its exact source data. It shows GPU TileLang NCU kernel duration alongside NPU CANN native and optimized msprof `Task Duration(us)`. It compares the same four selected shapes, dtype and input distribution on each device; each device generates its own inputs. Event call intervals and kernel duration remain distinct metrics.

[Rendering and validation](../../../docs/benchmarking.md#5-记录与图表) · [Homepage structure and chart design](homepage-style.md)


`benchmark-moe.png` uses the same four-panel bar-chart style, with seconds
rather than microseconds. It displays archived whole-model combined-deployment
intervals; individual-kernel and new JIT measurements use separate records. The
source JSONL preserves the original decimal microseconds, one-window sampling
and precision status. Case labels show input/output token counts and the chart
states the communication, fused-kernel, EP and graph-adaptation components.

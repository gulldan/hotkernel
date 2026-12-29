# hotkernel

**把模型拆开，找出最耗时的 kernel，把它们变快，并在你的 GPU 上证明确实变快了。**

[English](README.md) · [Русский](README.ru.md) · **中文**

hotkernel 是一个 MCP server 加一个 skill（`kernel-speedrun`），给 Claude Code、Codex 这类编程 agent 用。它让 agent 在你 Linux 机器里的 NVIDIA GPU 上加速 PyTorch 或 TensorRT 工作负载：agent 剖析模型，挑出最耗时的 kernel，每次只改一处，只有严格的基准测试判定它更快且结果仍然正确时才保留改动。

从仓库运行 `uv sync --frozen` 准备环境。依赖已缓存时也可使用 `uv sync --offline --frozen`。随后执行 `.venv/bin/hotkernel --offline explain results/energy/search.json --summary` 即可离线查看瓶颈，无需重新运行程序。也可读取 `cpu-profile`、`cpu-verify` 或 `analyze` 保存的 JSON。MCP 提供 `explain_result` 和 `bottleneck` 提示模板。离线模式禁用 Hub，外部脚本和客户端仍需自行控制网络访问。

终端和 HTML 报告中的图表使用英文标签。在交互式终端中，`analyze`、`cpu-profile`、`cpu-verify`、`cpu-search` 和 `explain` 默认显示图表，`report` 和 `cpu-report` 显示生成的报告路径。将标准输出重定向到文件或管道时默认输出 JSON。用 `--visual` 或 `--json` 指定格式，设置 `NO_COLOR=1` 关闭颜色。前五条命令也支持 `--summary` 文本摘要。

`analyze`、`cpu-profile` 和 `cpu-verify` 可加 `--html PATH` 在测量时保存图表。`cpu-search` 自动保存 `report.html` 和 `search.json`。完成下文的 CPU 搜索后，可将模型和 CPU 结果放在同一个离线 HTML 中，通过侧栏或菜单切换。

```sh
.venv/bin/hotkernel --offline analyze examples/swiglu_model.py --html results/model.html > model.json
.venv/bin/hotkernel --offline suggest model.json --summary
.venv/bin/hotkernel --offline report model.json results/energy/search.json --output results/overview.html
```

MCP 客户端可调用 `report_results(results=["model.json", "results/energy/search.json"], output="results/review.html")`。向用户说明结果时，先给出主要结论和 `report` 指向的本地图表链接，再用通俗的语言说明测量的局限和下一步要测什么。请选择尚不存在的 `.html` 文件。报告内含原始测量数据、命令和路径。

Linux CPU 工具无需 GPU。用 `cpu-info` 查看可用的逻辑处理器，用 `cpu-profile` 通过 perf 查找热点，再用 `cpu-verify` 交替运行两条命令并核对每次的完整标准输出。参见[测量方法](docs/reference.md#compare-linux-cpu-programs)和[音频示例](examples/cpu/README.md)。

编译音频示例后，在仓库根目录运行 `uv run hotkernel cpu-search examples/cpu/energy.json --out-dir results/energy`。只运行可信的[计划](examples/cpu/energy.json)，每组参数的第一项构成基线。先在 `screen` 上筛选，再对一个候选在 `holdout` 上验证三次。三次加速比的 95% 置信区间下限都必须超过 1.01。如果启用 `audit`，完整输出必须一致，两对计时的中位加速比也必须大于 1.01。示例只改变同一段音频的重复次数，实际任务请使用独立的验证数据。

运行 `uv run hotkernel cpu-report results/*/search.json --output results/cpu.html` 合并结果，离线打开 HTML 即可切换任务。若计划设置 `"stages": true`，程序应在 `HK_STAGES=1` 时将各阶段耗时（如 `{"read_ms":1,"model_ms":32}`）作为单行 JSON 写入标准错误。可用计划中的 `stage_labels` 和 `tips` 字典为每个 `*_ms` 字段指定名称和优化建议。点击阶段查看建议，滑块仅预测可能节省的时间。[详细说明](docs/reference.md#search-cpu-settings-and-read-the-report)

<picture><source media="(prefers-color-scheme: dark)" srcset="docs/how-it-works-dark.svg"><img alt="hotkernel 的工作流程：分析模型，隔离一个热点算子，了解这块 GPU，然后观察、修改、验证、保留或回滚，最后把胜出的版本放回模型" src="docs/how-it-works.svg"></picture>

## 对比 FP32、FP16、FP8 和 INT8

通过 MCP 调用 `optimize_model`，传入提供 `prepare_optimization()` 的可信脚本。工具分析基准模型，
在相同批次上筛选候选实现，然后用独立的留出数据验证一个候选。
默认测试 FP32，以及运行模型的 GPU 的 Tensor Core 原生支持的 FP16、FP8 和 INT8 路径。例如，Ampere 跳过 FP8，而 Ada 会测试 FP8。可用 `precisions` 指定测试列表。
`max_loss=0` 要求每项平均分均不下降。
可另设 `min_agreement` 限制搜索结果顺序的变化。只有 `status="confirmed"` 才表示加速通过验证。
[LFM2.5 生成示例](docs/model-optimization.md#check-lfm2-generation-offline) 使用带缓存的 Transformers BF16
作为基准，对比 CUDA Graph 回放和融合解码内核。首个词元的延迟与完整请求的吞吐量分开测量。
只要有一个输出词元不同，就会拒绝该候选方案。

先用 `analyze_serving` 离线估算可复用的输入词元数。还可以导入不同推理引擎的兼容记录，
逐轮核对输出校验值，无需 GPU。
对于并发请求，可用 `optimize_serving` [调优 vLLM 和 SGLang](docs/serving.md)。
工具以列表中的首个引擎为基准，在相同的提示词和输出长度上限下比较吞吐量、P95 延迟和逐词元一致性。
对于 vLLM，[`adaptive` 模式](docs/serving.md#choose-trials-for-the-gpu) 会根据 GPU 能力、首个词元的等待时间和后续生成耗时选择实验。

详见 [E5 示例与自定义模型接口](docs/model-optimization.md)。

## 离线查看 Nsight 报告

前三条命令直接读取仓库中的样例文件，无需 GPU 或 NVIDIA 工具。最后一条命令中的 `run.sqlite` 请换成自己的 Nsight Systems 导出文件。

```sh
source .venv/bin/activate
hotkernel --offline explain tests/fixtures/nsys_cuda_gpu_kern_sum.csv --summary
hotkernel --offline nsight tests/fixtures/ncu_raw.csv --view kernels --kernel transpose --order-by dram
hotkernel --offline report tests/fixtures/nsys_cuda_gpu_kern_sum.csv tests/fixtures/ncu_raw.csv --output report.html
hotkernel --offline nsight run.sqlite --view timeline --device 0 --start-us 100 --end-us 600
```

支持 MCP 工具 `profile`、`top_kernels` 返回的原始 JSON，Nsight Compute 的 raw（基本单位）和 details CSV，Systems 的 `cuda_gpu_kern_sum` 和 `nvtx_kern_sum`（选取 `hotkernel:timed` 区间）CSV，以及 Systems 的 SQLite。读取 `.nsys-rep` 需要本机的 `nsys`，读取 `.ncu-rep` 和 `.ncu-repz` 需要 `ncu`。

时间轴从所选 GPU 的首个事件开始，以微秒计。重叠时间表示 kernel 和拷贝同时运行的时长。空白区间表示没有记录到 kernel、拷贝或内存填充，GPU 仍可能在做其他工作。`--baseline-file before.sqlite` 可比较两次记录中匹配的 kernel 组。请核对输入和采集条件，再测量完整模型的耗时。

用 `report --device 0 --start-us 100 --end-us 600` 可生成同一时间段的 HTML。分页时请复用 `profile` 返回的 `sqlite_file`，将 `next_offset` 作为下一次请求的 `offset`。

采集时设置 `tool="ncu", ncu_source=True`，把完整的 `profile` 结果保存为 `profile.json`。使用 `hotkernel --offline nsight profile.json --view instructions --summary`，或在 HTML 的 **Instruction stalls** 中查看每条指令的停顿样本。占比以该 kernel 首次启动时记录的停顿样本为分母。读取原生 Compute 报告时，可在装有 `ncu` 的机器上给 `report` 加上 `--include-source`。

MCP 支持 `bottleneck(kind="nsight", target="run.sqlite")` 和 `inspect_nsight(result_file="run.sqlite", view="timeline")`。在 GPU 主机上调用 `profile(cmd=["python", "examples/profile_swiglu.py"], tool="nsys", capture_range=True)` 可采集新数据。[示例](examples/profile_swiglu.py)在预热后调用 `cudaProfilerStart()`，同步后调用 `cudaProfilerStop()`。

### 选择一项优化实验

可以在没有 GPU 的机器上离线分析 Systems 导出的 SQLite 文件。

```sh
hotkernel --offline nsight run.sqlite --view opportunities --reduction-pct 25
hotkernel --offline nsight run.sqlite --view gaps
hotkernel --offline nsight run.sqlite --view patterns
hotkernel --offline nsight run.sqlite --view pipeline --summary
```

| 视图 | 检查内容 |
| --- | --- |
| `opportunities` | 最多列出三项实验，分别说明依据、改动和验证方法。也支持 Compute 报告。 |
| `gaps` | 最长的五段 GPU 活动空白期。若有记录，可查看下一次启动、与空白期重叠的同步调用及 NVTX 区间。仅凭时间重叠无法确定原因。 |
| `patterns` | 按名称推断的 kernel 类别、各条流的耗时、NCCL 与计算重叠的时长、未与 kernel 重叠的拷贝时间，以及同一条流中反复出现的 2–4 个短 kernel 序列（每个不超过 10 µs）。 |
| `pipeline` | 重复拷贝提示应检查输入和输出的数据量。同一条流中相邻的 kernel 可能适合融合。请先在模型代码中确认数据依赖。 |

通过 MCP 调用 `inspect_nsight(result_file="run.sqlite", view="opportunities", reduction_pct=25)`。若能单独确定目标区间，工具会估算只缩短该区间的效果。例如，1 ms 内有 200 µs 的空白期。其他工作耗时不变时，空白期缩短 25% 可节省 50 µs，即总时长的 5%。**各项估算不能相加**，因为不同实验可能针对同一段时间。

**验证完整流程。** 在 MCP 中调用 `inspect_nsight(result_file="run.sqlite", view="pipeline")`。在 CUDA 主机上，[图像分类示例](examples/pipeline_model.py)将 CPU 归一化和类别选择与 GPU 方案进行比较。后者只上传原始像素，只下载预测类别的索引。

```sh
mkdir -p results
hotkernel --offline analyze examples/pipeline_model.py --json > results/pipeline.json
hotkernel --offline report results/pipeline.json --output results/pipeline.html
```

在自己的模型中，用 `with torch.profiler.record_function("preprocess"):` 标记 CPU 预处理，用单独的 `"postprocess"` 区间标记 CPU 后处理。若中间结果从 GPU 传到 CPU 再传回 GPU，用同一个 `"roundtrip"` 区间覆盖两次拷贝。查看 `diagnosis.pipeline`，核对输出并比较端到端配对耗时。

**选择下一项实验。** 使用 `suggest` 或 MCP 调用 `suggest_optimizations(result_file="model.json", variant="auto", limit=3)` 读取已保存的 GPU 报告，无需重新运行负载。`--variant auto` 优先选取通过输出检查的 `candidate`，其次为 `compile`，最后为 `baseline`。也可直接指定其中一项。`--limit` 可设为 1–5，默认 3。

```sh
hotkernel --offline analyze examples/batched_output.py --json > results/labels.json
hotkernel --offline suggest results/labels.json --variant baseline --limit 1 --summary
```

[示例](examples/batched_output.py)对比 64 次单独的 `.item()` 读取与一次批量下载。HotKernel 仅统计触发 GPU 下载的标量读取。`roundtrip` 要求同一次标记调用中先从 GPU 下载再上传至同一 GPU。请核实两次拷贝的数据是否相关。若阶段标签是唯一的字符串字面量，建议中可显示标记所在的文件和行号。

`diagnosis.pipeline` 提供实验建议，`diagnosis.trials` 记录通过输出检查的实测对比。整模型的结论依据调用耗时的**均值**和噪声阈值。对于 6–1000 对计时，`median_saved_ci95_ms` 表示配对耗时差（基线减去测试版本，单位为毫秒）**中位数**的 95% 置信区间。正差值表示节省了时间。

在离线报告中，**Pairs** 显示每组的两次计时，**Saved** 显示两者的差值。按方向键查看每一组。若脚本提供 `prepare_candidate()` 且启用了 `--try-compile`，可在 **Candidate** 和 **torch.compile** 间切换。每组实验都有独立的基线。**Agent brief** 可复制与 `suggest` 一致的建议。

`assert_output(actual, expected)` 可在不匹配时抛出异常，成功时返回 `None`，也可返回 Python 布尔值。若返回 `False` 或不明确的值，程序会在计时前停止该项比较。

Systems 的 `exposed_us` 不含内核运行时间。估算单方向传输的改善时使用 `exclusive_us`，进一步排除其他传输和内存填充。融合建议中的 `epilogue_us` 仅统计匹配到的矩阵乘法或卷积之后的操作。若占比很小，替换高效的矩阵乘法可能得不偿失。请测量完整步骤。

**验证 CUDA Graph 回放。** 在 GPU 主机上，将 `HOTKERNEL_PYTHON` 设为装有 CUDA 版 PyTorch 的 Python 路径。关闭性能分析器后运行 `"$HOTKERNEL_PYTHON" examples/launch_overhead.py --mode compare`。[示例](examples/launch_overhead.py)先更换输入检查输出是否一致，再以固定形状进行 21 组配对计时。若要分别采集轨迹，调用 `profile(cmd=["python", "examples/launch_overhead.py", "--mode", "eager"], tool="nsys", capture_range=True)`，然后将 `"eager"` 换成 `"graph"` 再采集一次。使用 `patterns` 查看两个 `sqlite_file`。

## 工作流程

1. **分析模型。** `analyze_model` 运行你的脚本，报告 p50/p95 延迟、峰值显存、CPU 和 GPU 热点、最耗时的 kernel 和算子、已剖析算子的计算下限、可以替换某个算子的 Hugging Face kernel，并为每个仅凭形状就能重建的热点算子给出现成的 `hotkernel new` 命令。`--try-compile` 额外对比 `torch.compile`。TensorRT 引擎用 `profile_tensorrt` 做同样的事。
2. **隔离一个热点算子。** `new_target` 把任意 PyTorch 函数变成一个目标：固定的基线、要修改的候选，以及两者共同导入的契约。对 `silu_and_mul` 和 `rmsnorm`，`compare_hub` 先试现成的 Hub kernel。
3. **了解这块 GPU。** `gpu_info` 给出架构、tensor core 支持的类型，以及 tile 必须满足的上限。`calibrate` 用 SM 上的 kernel 实测读、写和拷贝带宽，并按类型实测库 GEMM 峰值，`roofline` 把它们作为规格表之外更现实的参考：一次调用读和写的字节各按自己的实测速率计算。这是参考值，不是硬性下限：调得好的 kernel 可以超过它。
4. **按 NVIDIA 的顺序观察。** `torch_trace` 或 `profile`（nsys）找出占主导的 kernel。先确认数字可信（`gpu_state`、`launch_bound`），再看 grid 能否占满 GPU（`waves_per_sm`）。然后用 `roofline` 和 `profile` 里 ncu 的分诊（`triage.decision`、最主要的 warp 停顿原因）找出唯一的瓶颈。受访存限制的 kernel 依次看合并访问、在途字节数、L2 复用和 tile 遍历顺序，最后是融合；受算力限制的依次看最忙的流水线、tile 大小和流水级数，最后是 persistent 或 stream-K，以及在基线容差内降低精度（`precisions`）。只有 warp 发射不足时才调 occupancy。`disasm` 读 SASS：tensor core 类型、拷贝、local memory。每次保留改动后都要重新观察：瓶颈会转移。
5. **只改一处**候选代码。
6. **验证。** `verify` 交替运行基线和候选，给出 `faster`、`slower`、`inconclusive`、`incorrect` 或 `invalid`。
7. **保留或回滚。** `record` 记录每一次结果，并说明它是否超过目前最好的版本；保留的改动还要再复现两次。连续三次改动都没超过最好版本，或最好版本已经在实测参考值的 10% 以内时，循环停止。然后把胜出的版本放回模型：在 `prepare_profile()` 旁边导出 `prepare_candidate()`，`analyze_model` 会检查它的输出，并对整个模型给出同样的裁决。

## 安装

Claude Code 2.1.292 及以上版本把 server 和 skill 作为一个插件安装：

```bash
claude plugin install hotkernel --marketplace gulldan/hotkernel
```

旧版本先运行 `claude plugin marketplace add gulldan/hotkernel`，再运行 `claude plugin install hotkernel@hotkernel`。在安装命令后加 `--config hotkernel_python=$HOME/venvs/mytorch/bin/python`，指定装有你 PyTorch 的 Python。

其他 MCP 客户端可使用本地服务器，并把 [`skills/kernel-speedrun/`](./skills/kernel-speedrun) 复制到 agent 的 skills 目录。Codex 示例：

```bash
codex mcp add --env HOTKERNEL_PYTHON="$HOME/venvs/mytorch/bin/python" hotkernel -- "$PWD/.venv/bin/hotkernel" --offline
```

`HOTKERNEL_PYTHON` 是装有你 PyTorch 的解释器（kernel 用 Triton 的话，Triton 也装在这里）。server 本身不需要 torch，所有 GPU 任务都在这个解释器里运行。变量为空时，hotkernel 使用 PATH 上第一个能 `import torch` 的 `python`。

## 快速上手

```bash
# 在本仓库的克隆目录里，先设置好 HOTKERNEL_PYTHON
# 1. 测量模型，找出热点 kernel
uv run hotkernel analyze examples/swiglu_model.py --summary
# 2. 把一个热点算子变成目标：targets/silu_baseline.py、silu_candidate.py、_hotkernel_contract.py
uv run hotkernel new silu --from torch.nn.functional:silu --shape 512x4096 --dtype bf16 --out targets
```

3. 对 agent 说：*"对 targets/silu_candidate.py 运行 kernel-speedrun，基线是 targets/silu_baseline.py。"* 它先测基线，再循环调用 `verify` 和 `record`，每次结果都记在 `results/silu/` 下。

用于你自己的模型和 kernel：

- 模型脚本需要 `prepare_profile()`：以 eval 模式加载模型，在一块 GPU 上准备有代表性的输入，返回一个无参函数，每次调用跑一次推理（[示例](./examples/swiglu_model.py)）。`--json` 输出 JSON，`--summary` 在本地打印文本报告，无需连接 agent。
- `ROOFLINE = {"dtype": "bf16"}` 指定用于比较整模型 p50 有效吞吐量的硬件精度。默认估算涵盖 PyTorch 能统计的 GPU 运算。后端不提供运算计数时，可以指定每次推理的 `flops`，已知流量时可指定 `bytes` 来估算有效带宽。`hotkernel calibrate` 提供实测参考值。`--try-compile` 可用 `assert_output(actual, expected)` 检查精度。
- 要测量一处改动对整个模型的效果，加上 `prepare_candidate()`：同一个工作负载，但已换上改动，返回它自己的无参函数。报告里会多出 `candidate`：与 `prepare_profile()` 的工作负载对比输出（定义了 `assert_output` 就用它），并交替计时两者，给出裁决。两个模型同时在 GPU 上，显存紧张时请共享权重。
- `hotkernel new` 也接受你自己的函数：`--from ./mykernels.py:fused --extra w:4096`。结果必须逐位一致时加 `--exact`。
- 在自带示例上无人值守地跑循环：`scripts/run_agent_loop.sh --target rmsnorm`（无界面的 Claude Code，限定时间和 `verify` 次数）。

## 工具

| 工具 | 命令行 | 做什么 |
|---|---|---|
| `cpu_info` | `hotkernel cpu-info` | 查看 CPU 特性、可用逻辑处理器和同核线程 |
| `profile_cpu` | `hotkernel cpu-profile` | 用 Linux perf 查找热点函数并读取硬件计数器 |
| `verify_cpu` | `hotkernel cpu-verify` | 比较两条命令的耗时并逐次核对完整输出 |
| `search_cpu(plan_file, out_dir)` | `hotkernel cpu-search` | 自动筛选 CPU 参数，在独立输入上复核一个候选，保存 JSON 和 HTML |
| `report_cpu(results, output)` | `hotkernel cpu-report` | 将一个或多个 `search.json` 整理为离线 HTML 报告 |
| `explain_result(result_file)` | `hotkernel explain` | 解读已保存的 CPU、模型或 Nsight 测量结果 |
| `suggest_optimizations` | `hotkernel suggest` | 从已保存的模型或 Nsight 报告中选择优化实验 |
| `analyze_serving(workload)` | `hotkernel analyze-serving` | 离线估算前缀复用量，比较兼容的本地推理记录。 |
| `optimize_serving(model, workload)` | `hotkernel optimize-serving` | 在并发负载下调优 vLLM 和 SGLang，并核对每条回复 |
| `report_results(results, output)` | `hotkernel report` | 将 CPU、模型、推理服务和 Nsight 结果整理为离线 HTML 报告 |
| `inspect_nsight` | `hotkernel nsight` | 查找 kernel，查看时间轴或比较两次采集结果 |
| `analyze_model` | `hotkernel analyze` | 测量完整模型调用，剖析 CPU 和 CUDA 活动，并将有效吞吐量与 GPU 峰值对比。为热点算子给出现成的 `new_target` 参数，对 `prepare_candidate()` 相对原模型给出裁决，可选文本摘要和 `torch.compile` 对比 |
| `profile_tensorrt` | `hotkernel tensorrt` | 用 `trtexec` 测 TensorRT 引擎并按耗时排列各层，或重读已保存的导出文件 |
| `compare_hub` | `hotkernel hub` | 针对你的基线，核对并计时固定版本的 Hugging Face `silu_and_mul` 和 `rmsnorm` kernel |
| `new_target` | `hotkernel new` | 从任意 PyTorch 函数生成基线、候选和契约 |
| `gpu_info` | | 架构、tensor core 类型、共享内存、寄存器和线程上限、L2 |
| `calibrate` | `hotkernel calibrate` | 实测这块 GPU 的读、写、拷贝带宽和 torch 能跑的每种类型的 GEMM 峰值，附带测量期间的 GPU 状态，并缓存 |
| `roofline` | | 给定 flops 和 bytes 时的瓶颈和可达时间；`precisions` 对每种 tensor core 类型重复计算 |
| `bench` | | 把目标跑 n 次：均值、标准差、最小值、实测 TFLOPS、有效 GB/s 及其占实测带宽的比例，以及 GPU 状态（是否降频、其他进程） |
| `torch_trace` | | 用 `torch.profiler` 按设备时间列出最耗时的 CUDA kernel 和算子 |
| `profile` | | 在 Nsight Systems 或 Nsight Compute 下运行命令并解析结果。nsys：也列出 CUDA Graph 里的 kernel，并单独给出计时循环（`timed`）。ncu：`ncu_triage` 给出每个 kernel 的 warp 停顿、访存检查和 NVIDIA 的分诊结论，`ncu_source` 给出最热的 SASS 指令。ncu 没有 DRAM 指标时，由 kernel 占实测带宽的比例（`memory_share_measured_pct`）判断是访存受限还是延迟受限 |
| `top_kernels` | | 重读已保存的 nsys 或 ncu CSV |
| `memory_transfers` | `hotkernel transfers` | 从 nsys SQLite 导出里按 GPU 和方向统计 CUDA 拷贝量和耗时 |
| `disasm` | | 二进制文件，或 Triton、CuTe DSL、TileLang、cuTile、torch 扩展缓存里某个 kernel 的 PTX 或 SASS；`sass_summary` 列出 tensor core 类型、TMA 与 cp.async 的使用、访存宽度、local memory、每个 kernel 的资源和指令最多的源码行 |
| `verify` | | 交替运行基线和候选：加速比和裁决、每一侧的 `launch_bound` 和有效 GB/s、GPU 状态，以及两个脚本的路径和 SHA-256；出现 `stream_escape`，或任何一次计时运行偏离基线的契约时，返回 `invalid` |
| `record` | | 把结果和候选文件的副本写到 `results/<target>/`，重建 `LEADERBOARD.md`，并说明是否保留这次改动，或该退回到哪个已保存的文件 |

## 为什么这些数字可信

- **契约在基线里。** shape、dtype、种子、参考实现、容差、输入轮换和计时器都写在基线和它的 `_hotkernel_contract.py` 里。候选只提供一个函数，结果只由 `record` 写入。
- **容差是锁定的。** 候选在 shape、dtype、迭代次数、种子、rtol/atol、精确模式、参考实现、计时协议或 GPU 上与基线不同时，`verify` 返回 `invalid`。想试更低精度，就在创建目标时设定你能接受的容差（`--rtol`、`--atol`），或从量化后的输入开始（`--derive`、`--reference`）。
- **计时的输出也要检查。** 第一次调用、每个额外测试用例，以及计时结束时仍在显存里的每个输出，都会和参考结果比较：先比 dtype 和 shape，再比数值。只要一次不符，裁决就是 `incorrect`，不报告加速比。脚本打印结果后又报错退出，算一次失败的运行，不算样本。
- **每次运行都受契约约束。** 基线的结果列出它的契约字段，`verify` 在两个脚本的每一次计时运行里比较这些字段，而不只是第一次。候选可以往结果行里加字段，但不能替换结果行自己的字段。
- **每一行都能重跑。** `record` 把 `verify` 实际运行的候选文件保存在日志旁边，所以即使从未提交，数字背后的代码也在磁盘上，退回最好版本只需复制文件。
- **更快必须超出噪声。** 基线和候选在同一块 GPU 上交替各跑 n 次。只有差距超过 `2 * sqrt(std_b²/n + std_c²/n)` 才算 `faster`，差距更小就是 `inconclusive`。`record` 判断新的最好成绩时，对比之前的最好成绩用同一条规则。
- **没有热缓存。** 计时器轮换使用总量超过两倍 L2 且不少于 512 MiB 的输入和输出缓冲区，每次调用都读冷数据，并为自己的显存流量付费。
- **没有隐藏的工作。** 计时循环同时用主机时钟计时。在计时器看不到的流上运行的工作会让主机等待的时间超过 CUDA 事件测得的时间；此时目标输出 `stream_escape`，`verify` 返回 `invalid`。

## 环境要求

- 带 NVIDIA GPU 的 Linux（不支持 Windows 和 WSL2）、运行 server 用的 `uv`，以及 `HOTKERNEL_PYTHON` 里的 PyTorch。
- 可选：`profile` 需要 `nsys` 和 `ncu`（在 PATH、`/opt/nvidia`、`~/opt/nvidia` 或 `HOTKERNEL_TOOL_DIRS` 中查找）；`disasm` 需要 `cuobjdump`（Triton 的 wheel 自带）；`profile_tensorrt` 需要 `trtexec`；`compare_hub` 需要在 `HOTKERNEL_PYTHON` 里装 `kernels>=0.19.3`。`ncu` 需要 GPU 性能计数器权限：驱动 R610 起，先往 `/proc/driver/nvidia/capabilities/` 下对应文件写入 `DeviceFileModify: 0`（否则 CUDA 启动时 `nvidia-modprobe` 会重置节点权限），再给用户 `/dev/nvidia-caps` 下 profiler 节点的读权限（R565 起也可以用 `CAP_PERFMON`；不生效时用 root 运行 `ncu`）；旧办法是在 `/etc/modprobe.d/` 里写 `options nvidia NVreg_RestrictProfilingToAdminUsers=0`，重建 initrd 后重启，这个办法将被移除。见 [NVIDIA 的 ERR_NVGPUCTRPERM 页面](https://developer.nvidia.com/nvidia-development-tools-solutions-err_nvgpuctrperm-permission-issue-performance-counters)。
- 多人共用一块 GPU：把 `HOTKERNEL_LOCK` 指向同一个锁文件，每个计时或剖析 GPU 的任务都会等其他任务结束。GPU 在另一台机器上：server 通过 stdio 讲 MCP，ssh 就能转发：`claude mcp add hotkernel -- ssh <gpu-host> env HOTKERNEL_PYTHON=<python> <path>/hotkernel`。

## 代码结构

`src/hotkernel/` 按领域划分，每组工具一个目录：`models/`、`tensorrt/`、`hub/`、`targets/`、`device/`、`roofline/`、`profiling/` 和 `measurement/`。`server.py` 是 MCP server，`cli.py` 是 `hotkernel` 命令。`runtime/` 负责运行命令、持有 GPU 锁和查找工具；`workers/` 放在你的 torch 解释器里运行的脚本。`tests/` 按同样方式划分。

## 开发检查

在项目根目录运行以下命令。只有开发报告时才需要 Bun。Ruff 检查并格式化 Python，ty 检查类型，Biome 检查并格式化 JavaScript 和 CSS。检查还会覆盖报告合并后的脚本，以发现跨文件引用错误。

```sh
uv sync --locked --extra dev
bun install --frozen-lockfile --ignore-scripts
bun run format
bun run check
uv run --locked --extra dev pytest -q
```

## 许可证

Apache-2.0，见 [LICENSE](./LICENSE)。

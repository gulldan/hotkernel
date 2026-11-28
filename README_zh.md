<div align="center">

# hotkernel

**找到最耗时的 kernel，把它变快。**

一个 MCP server：让你的编程 agent 能读 Nsight 和 SASS，给它一套它没法作弊的"验证并记录"协议，再配一个它能在你桌上那张显卡上自己跑的 kernel 速通循环。

[![License](https://img.shields.io/badge/license-Apache--2.0-blue)](./LICENSE)
![MCP](https://img.shields.io/badge/MCP-Claude%20Code%20·%20Codex%20·%20any%20MCP%20client-black)

[English](./README.md) | 中文

</div>

今天你让 Claude"把这个 kernel 跑快点"，它只能靠猜：它看不到 Nsight 的报告，不知道哪个 kernel 吃掉了一步的 60%，没读过编译器生成的 SASS，也没法在你的卡上测自己改的版本。hotkernel 就是它缺的那双手。十二个工具包住 `nsys`、`ncu`、`cuobjdump`、`torch.profiler` 和一套严格的验证与记录协议；一个 skill 把它们串成循环：剖析、选最耗时的 kernel、读它的 SASS、对照 roofline、用 Triton 重写、对着基线验证、记录裁决、保留或回滚、再来。

## 安装

Claude Code 一条命令（Claude Code 2.1.275 及以上）：把本仓库加为插件市场并装上插件，插件 = MCP server + kernel-speedrun skill。

```bash
claude plugin install hotkernel --marketplace gulldan/hotkernel
```

在会话里等价于先 `/plugin marketplace add gulldan/hotkernel` 再 `/plugin install hotkernel@hotkernel`。插件只有一个选项：装了你 PyTorch 和 Triton 的那个 Python。用 `/plugin configure hotkernel@hotkernel` 设置，或者安装时直接给：`claude plugin install hotkernel@hotkernel --config hotkernel_python=$HOME/venvs/mytorch/bin/python`。留空时 hotkernel 用 PATH 上第一个能 `import torch` 的 `python`，一个都没有就明确报错。server 本身不依赖 torch，以 `uvx --from git+https://github.com/gulldan/hotkernel.git@main hotkernel` 运行。

Codex 和其他 MCP 客户端（Cursor、DSH）仍按普通 MCP 方式配置：

```bash
codex mcp add --env HOTKERNEL_PYTHON=$HOME/venvs/mytorch/bin/python hotkernel -- uvx --from git+https://github.com/gulldan/hotkernel.git@main hotkernel
```

或者在客户端的 MCP 配置里写 `{"command": "uvx", "args": ["--from", "git+https://github.com/gulldan/hotkernel.git@main", "hotkernel"], "env": {"HOTKERNEL_PYTHON": "..."}}`，再把 [`skills/kernel-speedrun/`](./skills/kernel-speedrun) 复制到 agent 的 skills 目录。不装插件的 Claude Code 也一样：`claude mcp add -e HOTKERNEL_PYTHON=... hotkernel -- uvx --from git+https://github.com/gulldan/hotkernel.git@main hotkernel`。

## 对准你自己的 kernel

`hotkernel new` 把任意一个 PyTorch 函数变成和示例同一契约的目标：这个函数就是基线，它的 fp32 结果是参考实现，容差按 dtype 给默认值，协议 3 的计时器以文件形式放在脚本旁边，所以脚本在你的 torch 解释器里就能跑，那里装没装 hotkernel 都行。

```bash
hotkernel new gelu --from torch.nn.functional:gelu --shape 4096x8192 --dtype bf16 --out targets
```

会生成 `targets/gelu_baseline.py`、`targets/gelu_candidate.py`（一开始就是基线本身，循环改的就是这个文件）和 `targets/_hotkernel_contract.py`。自己写的函数同样用法，额外输入按调用顺序给：`--from ./mykernels.py:fused --extra w:8192`。然后对基线 `bench` 得到要打败的数字，再把没改过的候选 `verify` 一次，改动之前它必须是 `inconclusive`。agent 用 `new_target` 工具做同样的事。

## agent 拿到的工具

| 工具 | 做什么 | 依赖 |
|---|---|---|
| `gpu_info` | 显卡、驱动、显存、功耗墙、计算能力，以及 tile 必须满足的上限：每 block 可申请的共享内存、每 SM 的共享内存和寄存器、每 block 寄存器、每 SM 线程数、L2 | `nvidia-smi` |
| `roofline` | 这张卡的拐点；给定 flops 和 bytes，判断带宽瓶颈还是算力瓶颈并给出可达时间，可对照规格或实测带宽；`precisions` 对这张卡 tensor core 支持的每种类型给出同样的地板 | 无 |
| `calibrate` | 用同一个计时器实测这张卡的流式拷贝带宽，以及 torch 在这张卡上能跑的每种类型的 GEMM TFLOPS/TOPS（fp64、fp32、tf32、fp16、bf16、int8、fp8、mxfp8、nvfp4、mxfp4），每种都对照 fp32 参考检查，结果缓存给 `roofline` 用 | 你的 torch |
| `torch_trace` | 用 `torch.profiler` 列出脚本里按设备时间排序的 CUDA kernel | 你的 torch |
| `profile` | 在 Nsight Systems 或 Nsight Compute 下跑命令，返回解析后的报告 | `nsys` / `ncu` |
| `top_kernels` | 从已保存的报告里取最重的 n 个 kernel，附 ncu 吞吐和占用率 | 无 |
| `disasm` | 给 cubin、.so，或 Triton（含 Gluon、Helion）、CuTe DSL、TileLang、cuTile、torch 扩展缓存里最新的同名 kernel 出 PTX 或 SASS，并标出每个匹配的缓存、时间和 Triton 配置；`sass_summary` 按操作码和输入类型统计 tensor core 指令，并统计本地内存溢出 | `cuobjdump` |
| `bench` | 把脚本跑 n 次，收集它打印的 `{"ms": …, "ok": …}`，返回均值、标准差、最小值；若该行给出 `flops`，还返回实测 TFLOPS | 你的 torch |
| `verify` | 基线和候选交替各跑 n 次；给出两边的均值、标准差（目标给出 `flops` 时还有 TFLOPS）、加速比和裁决：`faster`、`slower`、`inconclusive`、`incorrect`（任一次 `ok=false`，不报加速比）、`invalid`（shape、dtype、种子或计时协议被改） | 你的 torch |
| `analyze_model` | 测量单卡模型推理延迟、显存和 CPU/GPU 热点，可选对比 `torch.compile` | 你的 torch |
| `compare_hub` | 核对并测量固定版本的 Hub kernel，比较预热后的 CUDA trace | 你的 torch + kernels |
| `record` | 把 verify 结果写到 `results/<目标>/`，从日志重新生成排行榜，并告诉 agent 这次改动是否超过本轮最好成绩 | 无 |
| `new_target` | 用你自己的函数生成目标：基线、空白候选和随附的契约文件，与 `hotkernel new` 相同 | 无 |

`torch_trace`、`bench`、`verify`、`record` 在任何装了 PyTorch 的机器上都能用。Nsight 是可选的，只是让图更清楚。

## 对比 Hugging Face Hub 的 kernel

在运行 PyTorch 样例的 Python 环境里安装 `kernels>=0.19.1`，再运行
`uv run hotkernel hub examples/silu_and_mul_baseline.py -n 7`。也可以调用 MCP 工具
`compare_hub`。当前支持 `silu_and_mul` 与 `rmsnorm`。工具使用固定的 Hub revision，
按基准的规则检查正确性并交错计时，再比较预热后的 CUDA trace。

## 循环

[`skills/kernel-speedrun/SKILL.md`](./skills/kernel-speedrun/SKILL.md) 就是全部方法：

1. 每台设备先跑一次 `calibrate`：用同一个计时器测流式带宽和 GEMM 峰值，按 GPU、驱动、torch 和功耗上限缓存。
2. `bench` 基线，这是要打败的数字。如果 `roofline` 显示它已在实测地板的 10% 以内，就停：没有可赢的空间。
3. `torch_trace` 或 `profile` 找到真正占大头的 kernel。
4. 用 kernel 的 flops 和 bytes 调 `roofline`：带宽瓶颈的要融合，算力瓶颈的要上 tensor core、加大分块。它的 `precisions` 行给出同样的工作换成 fp8、int8、nvfp4 或这张卡支持的其他类型需要多久。
5. kernel 第一次编译后 `disasm('cache', kernel=...)`：`sass_summary` 说明 tensor core 是否跑了预期的类型、寄存器是否溢出；访存不合并和长依赖链在 SASS 里看得见。
6. 一个假设、一处改动，然后 `verify(candidate, baseline, n=7)`。只有差距超过 `2 * sqrt(std_b²/n + std_c²/n)` 且候选每次都通过正确性检查，才返回 `faster`。
7. 无论输赢都 `record()`。它写日志和排行榜，agent 从不改排行榜。只有 `record()` 说这次超过了本轮最好成绩，并且再跑两次 `verify()` 仍是 `faster`，才保留，否则回滚。
8. 连续三次改动都没超过最好成绩，或 kernel 已在实测地板（`attainable_ms_measured`）的 10% 以内，就停。

它就是把 [autoresearch](https://github.com/karpathy/autoresearch) 的指标从训练 loss 换成 kernel 墙钟时间。

### 更低精度

目标是极限速度时，用更少的位数计算和其他假设一样合理。`gpu_info` 列出这张卡 tensor core 支持的类型（`tensor_types`，按架构取自 PTX ISA：nvfp4 和 mxfp4 从 Blackwell 开始，fp8 从 Ada 开始，int4 只到 Ada），`roofline(flops=..., bytes=..., dtype="bf16")["precisions"]` 给出每种类型的峰值、来源（`spec`、`measured` 或 `manual`）和 `attainable_ms`，流量按元素位宽缩放并计入块缩放（nvfp4 为 4.5 位，mx 格式为 4.25/6.25/8.25 位）。裁决仍由基线的容差决定：改了 rtol/atol 的候选，`verify` 会返回 `invalid`；所以要按结果必须满足的容差生成目标（`hotkernel new ... --rtol 0.05 --atol 0.05`），或者用量化后的输入和参考（`--derive`、`--reference`）。

## 实测，不是宣称

让 LLM 写 CUDA kernel 这件事有信誉问题：2025 年 AI CUDA Engineer 宣称 10 到 100 倍，后来被发现绕过了自己的正确性检查；KernelBench 之所以存在，就是因为"编译通过"和"又对又快"是两回事。hotkernel 的回答是结构性的：

- **协议写在基线里。** shape、dtype、种子、参考实现、容差和计时器都在 agent 不能改的基线文件里，候选只提供一个函数。协议里任何一项不一致，`verify` 就返回 `invalid`。
- **计时器错过两次，都是公开改正的。** 第一版复用同一个输入，L2 在两次调用之间留住了一部分数据，冒充了显存带宽。第二版每次调用前清零一个缓冲区来清 L2，这些脏数据的写回落进了下一次计时的调用里。第三版轮换总量超过 L2 两倍的输入和输出缓冲区：每次调用读冷输入，只付它自己那份显存流量，也就是真实流水线的稳态成本。基线和候选报告的协议不同时，`verify` 返回 `invalid`。
- **错了会很响。** `ok` 为假的运行 `verify` 不报加速比，每一行都带 n 和标准差，基线就在仓库里，谁都能重跑。

## 平台

- **CUDA 架构。** PyTorch 和 Triton 使用当前 CUDA 设备。`gpu_info()` 会报告 `sm_89`、`sm_121` 等架构。只要运行环境支持该架构，未收录在规格表里的型号也可以计时和分析。
- **Roofline 估算。** `roofline()` 默认检测设备。规格表里的卡（5090、4090、3090、H100）用规格书数字；其他卡的带宽和 FP32 峰值从 CUDA 驱动属性算出。每个设备先跑一次 `calibrate`（或 `hotkernel calibrate`）：它实测拷贝带宽和 GEMM 峰值，`roofline` 和 `analyze_model` 以 `*_measured` 字段给出，`sources` 说明每个数字的来源。离线估算可传 `arch="sm_121"`，可选的 `peak_tflops` 和 `mem_gbs` 来自具体型号。
- **仅支持 Linux。** 不支持 Windows 和 WSL2。`nsys` 和 `ncu` 来自 NVIDIA 的 CUDA apt 源；用 `dpkg-deb -x` 把 .deb 解包到 `~/opt/nvidia` 不需要 sudo，server 会自己在那里找到它们。Triton 的 wheel 自带 `cuobjdump` 和 `nvdisasm`，读 SASS 不需要装 CUDA toolkit。`ncu` 需要一次性开放 GPU 性能计数器权限：在 `/etc/modprobe.d/` 里写入 `options nvidia NVreg_RestrictProfilingToAdminUsers=0` 后重启，或以 root 运行 `ncu`。

## 代码结构

`src/hotkernel/` 按领域划分，每个 MCP 工具都在它所属领域的目录里：

| 目录 | 内容 |
|------|------|
| `server.py`、`cli.py` | 接口：注册工具的 MCP 服务器（`hotkernel.server:mcp`）和 `hotkernel` 命令 |
| `runtime/` | 运行命令、GPU 锁（`HOTKERNEL_LOCK`）、找带 torch 的解释器、找 nsys、ncu、cuobjdump 和 trtexec |
| `workers/` | 在带 torch 的解释器里按路径启动的脚本：torch.profiler 与校准 worker，以及 `profile` 用的脚本运行器 |
| `device/` | `gpu_info`、`calibrate`：nvidia-smi、驱动属性、规格表、各架构的 tensor core 类型、校准缓存 |
| `roofline/` | `roofline`：各精度的地板、瓶颈判断和可达时间 |
| `measurement/` | `bench`、`verify`、`record`：裁决规则、`results/` 日志和 `LEADERBOARD.md` |
| `profiling/` | `torch_trace`、`profile`、`top_kernels`、`memory_transfers`、`disasm` |
| `targets/` | `new_target` 和 `templates/contract.py`，即每个目标随附的契约 |
| `hub/`、`models/`、`tensorrt/` | `compare_hub`、`analyze_model`、`profile_tensorrt` |

依赖只有一个方向：接口导入各领域，各领域导入 `runtime/`，没有任何模块导入 `server.py` 或 `cli.py`。`tests/` 里的测试也按同样方式划分。

## 许可证

Apache-2.0。

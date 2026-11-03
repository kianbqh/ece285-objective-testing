# ECE285 · Objective Testing

**Practical Objective Testing for VAE and Diffusion Training**  
面向 VAE 与 Diffusion 训练代码的目标一致性测试。

两人课程项目：比较常规检查、数值梯度检查、可复用数学参考和目标性质（contracts），分析覆盖边界及跨实现接入成本。数学参考是最终工具的一部分，不预设 contracts 必须胜出。

## 从这里开始

- [项目总述](outputs/ECE285_PROJECT_PROPOSAL.md)：问题、方法、预期与七周工作安排。
- [实验计划](refine-logs/EXPERIMENT_PLAN.md)：数据、模型、指标、预算和执行顺序。
- [任务状态](refine-logs/EXPERIMENT_TRACKER.md)：已有结果、必做与选做。
- [第一周结果](outputs/candidate2_week1_results_2026-10-21.md)：原始结果及限制。
- [协作约定](CONTRIBUTING.md) · [适配成本记录](refine-logs/ADAPTATION_COST_LOG.csv) · [来源与历史说明](docs/PROVENANCE.md)

## 已测结果与当前状态

| 检查 | 检出错误类型 / 8 |
|---|---:|
| 普通 loss/梯度健康检查 | 1 |
| 8方向 gradcheck | 2 |
| 两条冻结 contracts | 4 |
| 数学 reference | 8 |

8种正确变体在这些检查上均无误报。16种语义case × 2个本地实现 × 3种子 = 96次探针，不能当成96个独立错误。4次本地coder输出也已全部保存。

截至本仓库整理日 **2026-11-02**，后续 P201–P208 仍为计划，未因创建仓库而开始运行。2026-10-21文档中的周数是工作安排，不是已重新核实的课程deadline。

## 仓库内容

- `outputs/`：当前项目文档与第一周报告。
- `refine-logs/`：实验计划、tracker、空工时模板及版本历史。
- `pilot-week1/`：冻结源码、轻量JSON/CSV结果、原始coder回答、审查记录、第三方源码及许可证。
- `archive/`：原文档字节快照与原manifest，供核对历史hash。
- `scripts/`：协作环境的数据准备与只读检查入口。

数据、模型权重、缓存、虚拟环境和新运行产物默认不进入Git。新成果完成后，请明确选择需要提交的轻量结果，不要整体强制添加缓存目录。

## 新成员的环境

建议 Python 3.10；原pilot使用 Python3.10.11、PyTorch2.6.0+cu124、torchvision0.21.0+cu124。以下从仓库根目录执行，示例为PowerShell：

```powershell
git clone https://github.com/kianbqh/ece285-objective-testing.git
cd ece285-objective-testing
python -m venv .venv
$env:PIP_CACHE_DIR = Join-Path $PWD 'pilot-week1/cache/pip'
$env:TEMP = Join-Path $PWD 'pilot-week1/tmp'
$env:TMP = $env:TEMP
New-Item -ItemType Directory -Force $env:PIP_CACHE_DIR, $env:TEMP | Out-Null
.\.venv\Scripts\python.exe -m pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe scripts/check_setup.py
.\.venv\Scripts\python.exe scripts/prepare_assets.py
```

请把clone、环境和缓存放到自己的数据盘。Linux使用 `.venv/bin/python`；CUDA检查需要可用的NVIDIA GPU。安装说明沿用已知依赖版本，本次整理未在另一台干净机器上重新安装验证。

`prepare_assets.py`下载MNIST与固定revision的CIFAR-10镜像，核对CIFAR源文件hash，只转换前2048张。它写本地 `.local/` 清单，不覆盖历史实验inventory。已有本地数据可只检查：

```powershell
.\.venv\Scripts\python.exe scripts/prepare_assets.py --check
```

## 运行新的pilot

使用新的唯一ID，已有结果目录不可覆盖：

```powershell
.\.venv\Scripts\python.exe pilot-week1/runner.py --mode all --run-id teammate_20261102_01
```

输出在 `pilot-week1/results/<run-id>/`，默认被Git忽略。先核验结果，再显式纳入要共享的轻量文件。

原始 `pilot-week1/setup_environment.ps1`、下载脚本和环境inventory保留历史机器路径；原coder脚本还依赖当时的模型清单。不要把这些历史路径当成队友的环境设置，也不要直接运行会覆盖历史inventory的旧脚本。四份coder输出已在仓库中，重新生成不是查看结果的前提。

## 本机资源

本机专属目录为 `G:/CodexData/ECE285-Objective-Testing`。其中 `pilot-week1/.venv`、`data`、`cache` 使用本地目录联接复用原G盘资源，不上传Git；原工作目录保留。当前机器可用 `pilot-week1/.venv/Scripts/python.exe` 运行上述Python入口，无需再次下载大文件。详情见忽略的 `local-settings.json`。

## 第三方代码

`pilot-week1/sources/external_vae/` 来自 AntixK/PyTorch-VAE，原commit、hash、版权和 Apache-2.0许可证已保留。仓库其余内容未额外指定开源许可证；当前为私有课程协作仓库。

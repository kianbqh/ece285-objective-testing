# 复现实验

[返回项目首页](../README.md) · [最终论文与编译](../report/README.md) · [早期图表与数据出处](../outputs/final/README.md)

## 查看存档结果

在仓库根目录运行，只需 Python 标准库。

```sh
python outputs/final/demo.py
python phase2/extensions/audit_extensions.py
python phase2/e2/audit_external.py phase2/results/e2/external_20261123
```

第一条列出四份模型生成的代码，并展示两个已知错误如何改变梯度。第二条重算三点偏移估计，核对采样对照、图像哈希和修复评分。第三条按库、目标版本和随机种子核对外部实现测试。

## 安装训练环境

历史 RTX 3080 实验使用 Python 3.10、PyTorch 2.6.0+cu124 和 torchvision 0.21.0+cu124。下面的命令适用于 Windows PowerShell。请在数据盘运行。

```powershell
git clone https://github.com/kianbqh/ece285-objective-testing.git
cd ece285-objective-testing
python -m venv .venv
$env:PIP_CACHE_DIR = Join-Path $PWD 'pilot-week1/cache/pip'
$env:TEMP = Join-Path $PWD 'pilot-week1/tmp'
$env:TMP = $env:TEMP
New-Item -ItemType Directory -Force $env:PIP_CACHE_DIR, $env:TEMP | Out-Null
.\.venv\Scripts\python.exe -m pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124
.\.venv\Scripts\python.exe -m pip install -r requirements-phase2.txt
.\.venv\Scripts\python.exe scripts/check_setup.py
.\.venv\Scripts\python.exe scripts/prepare_assets.py
```

数据准备脚本下载 MNIST，并校验固定版本的 CIFAR-10 镜像，转换其中前 2,048 张。已有数据可用 `python scripts/prepare_assets.py --check` 核验。此处以及下文的 `python` 均指虚拟环境中的解释器；Linux 上位于 `.venv/bin/python`。

## 重新运行

- `python outputs/final/demo.py --live` 现场计算两个案例的梯度诊断。
- 外部库实验使用固定版本的 Pythae 和 lucidrains；采样实验使用仓库内已归档的权重、预先确定的偏移估计和相同的初始噪声。[外部库实验](../phase2/e2/README.md) · [三点诊断与采样](../phase2/extensions/README.md) · [本机预实验和测速](../phase2/results/extensions/pilot)
- 运行首周 pilot 时，为每次运行选择新的名称，例如 `python pilot-week1/runner.py --mode all --run-id my_pilot_01`。结果保存在 `pilot-week1/results/<run-id>/`。原始 coder 脚本使用历史模型清单和本机路径，重跑时请指向自己的模型缓存和输出目录。

## 实验档案

首页封面取自[同一批 VAE 样本](../phase2/results/e3/e3_cpu_01/images)的前四个位置，训练种子为 17。两行都采用相同的反色映射；右上角的网点来自第一张无 KL 先验样本的局部放大。

[DDIM 动图](readme/denoising.gif)使用训练种子 17、初始噪声种子 5050，展示正式序列中的前四张图。从第 0 步到第 100 步，每四步截取一次采样器状态。三组最终输出的前 64 张浮点图像已分别匹配归档的 SHA-256。[正常模型](../phase2/results/extensions/sampling/rows/s17_clean.json) · [偏移模型](../phase2/results/extensions/sampling/rows/s17_0.03_biased.json) · [逐步校正](../phase2/results/extensions/sampling/rows/s17_0.03_diagnosed_minus.json)

| 想查的内容 | 实验与记录 |
| --- | --- |
| 训练目标的八类受控错误 | [检查方法与逐项结果](../phase2/results/followup/followup_01/a1_ablation.md) · [八种错误的测试矩阵](../phase2/results/e1/e1_cuda_01/coverage_table.md) |
| 固定版本开源库上的复用 | [110 次正式探针](../phase2/results/e2/external_20261123/audited_table.md) · [独立复现](../phase2/results/e2/external_20261123/reproduction.md) · [AI 辅助适配协议](../phase2/e2/AI_ASSISTED_PROTOCOL.md) · [实际工时记录](../phase2/e2/TIMELOG.md) |
| 错误对模型训练的影响 | [MLP VAE](../phase2/results/e3/e3_cpu_01/e3_report.md) · [卷积 VAE](../phase2/results/e3/e3_convb_cpu_01/e3_report.md) · [DDPM 配对训练](../phase2/results/e3d/e3d_01/e3d_report.md) · [按优化器对齐的告警复核](../phase2/results/e3d/e3d_01_matched_monitor/e3d_report.md) |
| 三次 loss 计算能测出什么 | [60 个本地探针](../phase2/results/extensions/challenge/summary.md) · [70 个外部探针](../phase2/results/extensions/diagnostic/upstream.md) · [逐种子采样数据](../phase2/results/extensions/sampling/paired.csv) |
| 把诊断反馈给写代码的模型 | [12 份自然生成程序](../phase2/results/extensions/repair/report.md) · [6 份可运行的植错程序](../phase2/results/extensions/repair/controlled/report.md) |
| 项目过程与来源 | [首周实测](../outputs/candidate2_week1_results_2026-10-21.md) · [项目提案](../outputs/ECE285_PROJECT_PROPOSAL.md) · [实验计划](../refine-logs/EXPERIMENT_PLAN.md) · [进度与证据](../refine-logs/EXPERIMENT_TRACKER.md) · [协作约定](../CONTRIBUTING.md) · [项目来源](PROVENANCE.md) · [第三方 VAE 代码许可](../pilot-week1/sources/external_vae/LICENSE.md) |

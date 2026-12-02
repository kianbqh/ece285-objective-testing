# ECE285 · Objective Testing

**Practical Objective Testing for VAE and Diffusion Training**  
面向 VAE 与 Diffusion 训练代码的目标一致性测试。

两人课程项目：比较常规检查、数值梯度检查、可复用数学参考和目标性质（contracts），分析覆盖边界及跨实现接入成本。

## 最终交付 · 2026-11-23

[英文报告 PDF](outputs/final/report.pdf) · [课堂演示 PDF](outputs/final/slides.pdf) · [离线演示 HTML](outputs/final/slides.html) · [逐项实验状态](refine-logs/EXPERIMENT_TRACKER.md)

先看 DDPM 的小偏置案例。MNIST 上把噪声目标加 0.01 后，验证噪声 MSE 从 0.0210–0.0211 变成 0.0211–0.0212。在训练代码上查询三次标量 loss 可以估回这个偏置。在 RTX 3080 上用同样的初始噪声生成图像，按估计值逐步修正后，MNIST 分类器特征距离回到 20.73–25.34；带偏置模型原样采样为 51.92–64.22，仅调整最终亮度为 50.52–62.83。范围来自三个配对训练种子。数值越低，生成图像越接近真实图像的特征分布。[原训练实验](phase2/results/e3d/e3d_01/e3d_report.md) · [采样干预](phase2/results/extensions/sampling/report.md)

| 实验 | 已测结果 | 证据 |
|---|---|---|
| E1 本地目标检查 | 8 类受控错误，数学参考 M 检出 8 类，原性质规则 C0 检出 4 类，加入 encoder β 响应的 C1 检出 6 类 | [主表](phase2/results/e1/e1_cuda_01/coverage_table.md) |
| E2 外部代码 | 两个固定版本各 1 个正确版本和 4 种错误，在 10 个种子上检查。数学参考检出 8/8。Pythae C1 检出 3/4。lucidrains 严格输入容差下 50 次均无法判定，预登记的宽容差检出 3/4。另有 10 次 Pythae 正确 BCE 对照 | [完整结果](phase2/results/e2/external_20261123/audited_table.md) · [适配工作](phase2/e2/TIMELOG.md) |
| E3 训练后果 | MLP 与卷积 VAE 各 33 个运行，DDPM 共 27 个运行，包含 3 个第 4 步发散的 SGD 错误版本 | [MLP](phase2/results/e3/e3_cpu_01/e3_report.md) · [卷积 VAE](phase2/results/e3/e3_convb_cpu_01/e3_report.md) · [DDPM](phase2/results/e3d/e3d_01/e3d_report.md) |
| E4 诊断演示 | 4 个真实 coder 输出的存档结果，两个可现场重算梯度系数的例子 | [演示脚本](outputs/final/demo.py) |
| 三次 loss 估偏置 | 60 个匿名本地探针、70 个外部库探针。三次损失可以读出均匀目标偏移的方向与大小；空间正负偏置会抵消，梯度截断也可能保留相同的极小点 | [匿名测量](phase2/results/extensions/challenge/summary.md) · [外部库对照](phase2/results/extensions/diagnostic/upstream.md) |
| DDIM 配对干预 | 在 0.01 和 0.03 两档偏置、三个种子上比较正常模型、推理时注入、原样错误模型、已知值／盲估值校正，以及对最终图像的亮度匹配 | [逐种子结果](phase2/results/extensions/sampling/paired.csv) · [同噪声图片](phase2/results/extensions/sampling/paired_samples.png) |
| 诊断反馈与代码修复 | 66 次本地模型调用。12 份自然生成程序和 6 份可运行植错程序中，三组均未交付符合指定格式且通过隐藏测试的修复。事后统一提取唯一完整函数，详细诊断组有 1/6 份植错程序修正了 velocity 目标的符号 | [自然生成](phase2/results/extensions/repair/report.md) · [受控修复](phase2/results/extensions/repair/controlled/report.md) |

**快速复核**（在仓库根目录运行，只需 Python 标准库）

```text
python outputs/final/demo.py
python phase2/e2/audit_external.py phase2/results/e2/external_20261123
python phase2/extensions/audit_extensions.py
```

完成下方环境和数据准备后，运行 `python outputs/final/demo.py --live` 现场重算两个诊断，或按 [E2 复现说明](phase2/e2/README.md) 运行两个外部库。第一周的历史数据见[首周报告](outputs/candidate2_week1_results_2026-10-21.md)，原定范围见[项目提案](outputs/ECE285_PROJECT_PROPOSAL.md)和[实验计划](refine-logs/EXPERIMENT_PLAN.md)。两人协作方式见[协作说明](CONTRIBUTING.md)。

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
.\.venv\Scripts\python.exe -m pip install -r requirements-phase2.txt
.\.venv\Scripts\python.exe scripts/check_setup.py
.\.venv\Scripts\python.exe scripts/prepare_assets.py
```

请把clone、环境和缓存放到自己的数据盘。Linux使用 `.venv/bin/python`；CUDA检查需要可用的NVIDIA GPU。本次 E2 使用 Windows、Python 3.10.11、PyTorch 2.6.0+cu124 和 RTX 3080。复核使用本机已安装的依赖和缓存数据。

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

原始 `pilot-week1/setup_environment.ps1`、下载脚本和环境inventory保留历史机器路径；原coder脚本还依赖当时的模型清单。


## 第三方代码

`pilot-week1/sources/external_vae/` 来自 AntixK/PyTorch-VAE，原commit、hash、版权和 Apache-2.0许可证已保留。仓库其余内容未额外指定开源许可证；当前为私有课程协作仓库。

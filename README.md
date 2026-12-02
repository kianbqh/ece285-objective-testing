# Practical Objective Testing for VAE and Diffusion Training

*ECE285 · Deep Generative Models*

把扩散模型的噪声目标从 `ε` 写成 `ε + 0.01`，验证误差依然接近 0.021，生成的手写数字却明显变样了。在第一次更新参数之前，怎样知道代码优化的就是我们写下的公式？

**[课程报告（PDF）](outputs/final/report.pdf)**　·　**[八分钟演示（PDF）](outputs/final/slides.pdf)**　·　**[复核实验结果](#在本机复核)**

## 一个偏移怎样改变生成结果？

![同一组初始噪声生成的 MNIST 数字。正常模型的特征距离为 20.65，噪声目标偏移后升至 54.19。只匹配最终亮度为 53.10，每步减去测得的偏移后为 20.73。](docs/readme/ddpm-offset.png)

图中各组使用相同初始噪声和训练种子 17。数字是生成样本与真实 MNIST 在分类器特征空间中的 Fréchet 距离（FD），越低越好。我们用三次损失计算估出偏移，再在冻结模型的每一步去噪中减去它。三个训练种子上，偏置模型的 FD 从 **51.92–64.22** 回到 **20.73–25.34**；只调最终亮度仅收回 **3.3–4.8%** 的差距。[逐种子数据](phase2/results/extensions/sampling/paired.csv) · [采样对照与完整图表](phase2/results/extensions/sampling/report.md)

## 从检出错误到验证生成后果

| 研究问题 | 实验发现 | 查看证据 |
| --- | --- | --- |
| 训练前能发现哪些错误？ | 在 4 类 VAE 和 4 类 DDPM 受控错误中，梯度健康检查检出 **1/8**，数值梯度检查 **2/8**。两条性质规则检出 **4/8**，加入 encoder 对 β 的梯度响应后为 **6/8**。独立比较公式值和参数梯度检出 **8/8**。 | [八类错误逐项对照](phase2/results/followup/followup_01/a1_ablation.md) |
| 换到开源实现还成立吗？ | 在 Pythae 和 lucidrains 两个固定版本上，独立公式检出 **8/8** 类植入错误，**30/30** 次正确对照通过。lucidrains 使用 float32 的调度系数，严格容差下性质测试给出“证据不足”。 | [110 次外部探针](phase2/results/e2/external_20261123/audited_table.md) · [复现记录](phase2/results/e2/external_20261123/reproduction.md) |
| 重构正常，能保证生成正常吗？ | MNIST 上的 MLP VAE 去掉 KL 后，重构损失依然接近；从标准正态先验生成的数字明显退化，FD 从 **259–284** 升到 **817–895**。 | [输入、重构与先验样本](outputs/final/figures/vae-samples.png) · [配对训练](phase2/results/e3/e3_cpu_01/e3_report.md) |
| 扩散目标偏了多少，能测出来吗？ | 对已知噪声及其两侧的试探预测计算平方损失，可以估出统一偏移的方向和大小。正负空间偏差可能相互抵消。 | [60 个本地探针](phase2/results/extensions/challenge/summary.md) · [70 个外部探针](phase2/results/extensions/diagnostic/upstream.md) |

<details>
<summary><strong>更多实验与研究边界</strong></summary>

- **训练与监测。** MLP VAE 和卷积 VAE 各有 33 次训练，DDPM 有 27 次，包括 3 次在第 4 步发散的 SGD 训练。[卷积 VAE](phase2/results/e3/e3_convb_cpu_01/e3_report.md) · [DDPM 损失曲线与样本](phase2/results/e3d/e3d_01/e3d_report.md) · [按优化器配对的告警复核](phase2/results/e3d/e3d_01_matched_monitor/e3d_report.md)
- **跨库移植。** Pythae 的性质检查检出 3/4 类错误；lucidrains 在预先规定的较宽容差下也检出 3/4。两个适配器均由 AI 辅助实现，人工移植用时没有测量。[适配协议](phase2/e2/AI_ASSISTED_PROTOCOL.md) · [执行记录](phase2/e2/TIMELOG.md)
- **用诊断反馈修复代码。** 66 次本地模型调用覆盖 12 份自然生成程序和 6 份可运行的植错程序。三种反馈条件下，符合原定格式且通过全部隐藏测试的修复均为零。事后统一抽取完整函数，详细诊断组在植错程序中修复了 1/6。[自然生成程序](phase2/results/extensions/repair/report.md) · [受控修复](phase2/results/extensions/repair/controlled/report.md)
- **本机预实验。** RTX 3080 上保留了早期偏移实验、128 张样本的亮度对照和独立的万张图采样测速。[原始测量](phase2/results/extensions/pilot)

</details>

## 在本机复核

从仓库根目录运行下面的命令，只需 Python 标准库。第一条展示四份模型生成的代码及两个梯度诊断案例。后两条分别核对采样与修复结果、外部库的实验记录。

```sh
python outputs/final/demo.py
python phase2/extensions/audit_extensions.py
python phase2/e2/audit_external.py phase2/results/e2/external_20261123
```

<details>
<summary><strong>安装训练环境，重新运行模型或探针</strong></summary>

项目使用 Python 3.10。RTX 3080 实验环境为 PyTorch 2.6.0+cu124 和 torchvision 0.21.0+cu124。下面是 Windows PowerShell 示例，请在数据盘运行。Linux 用户可通过 `.venv/bin/python` 调用环境中的 Python。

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

- 数据准备脚本下载 MNIST、校验固定版本的 CIFAR-10 镜像，并转换前 2,048 张。已有数据可以用 `python scripts/prepare_assets.py --check` 核验。
- `python outputs/final/demo.py --live` 可现场重算两个梯度诊断。新的首周试跑请使用独立的运行 ID，例如 `python pilot-week1/runner.py --mode all --run-id my_pilot_01`。输出位于 `pilot-week1/results/<run-id>/`。
- 原始 coder 脚本读取历史模型清单和本机路径；复跑时请使用自己的模型缓存和输出目录。[外部库复现](phase2/e2/README.md) · [偏移诊断与采样复现](phase2/extensions/README.md)

</details>

**研究记录**　[第一周实测](outputs/candidate2_week1_results_2026-10-21.md) · [项目提案](outputs/ECE285_PROJECT_PROPOSAL.md) · [实验计划](refine-logs/EXPERIMENT_PLAN.md) · [进度与证据](refine-logs/EXPERIMENT_TRACKER.md)

**仓库协作**　[协作说明](CONTRIBUTING.md) · [数据与代码来源](docs/PROVENANCE.md) · [第三方 VAE 代码许可](pilot-week1/sources/external_vae/LICENSE.md)

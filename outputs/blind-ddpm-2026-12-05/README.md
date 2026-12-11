# 一次原版 DDPM 的盲测

测试对象为 OpenAI 的 improved-diffusion，固定提交 `1bc7bbbdc414d83d4abf2ad8cc1446dc36c4e4d5`。epsilon 预测、固定小方差、逐样本均方误差这组配置下，五批输入的主检查全部通过。揭晓源码前，探针还定位到了加噪系数的 float32 舍入。结果支持保留原训练目标。[目标提交](https://github.com/openai/improved-diffusion/tree/1bc7bbbdc414d83d4abf2ad8cc1446dc36c4e4d5)

## 怎么保持盲测顺序

1. 核对课程项目已有结果和本地 Git 历史，固定取材提交。取材阶段只开放文件名、配置项、符号和接口签名。原库保持干净，未注入错误。独立参考根据线性高斯过程推导，并通过手算两步后验自检。[取材记录](acquisition.json) · [独立数学参考](blind_ref.py)
2. 在运行目标前固定种子、主容差和三点探针阈值。主容差逐元素为 `2e-6 + 2e-5 × |参考值|`，另设 `1e-10` 绝对与相对容差追踪精度。真实网络补测单列。[事前方案](01-protocol.md) · [方案摘要](01-protocol-lock.json)
3. 先跑三批，封存发现集结果与留出集预测，再跑两批新的种子、时间组合和图片尺寸。单位是每批 16 项检查。五批共 20 个合成样例。[发现集](02-discovery.json) · [开留出集前的判断](02-discovery-lock.json) · [留出集](03-holdout.json)
4. 发现集触发了更严格的精度诊断，增加两个隔离系数的输入，用于解释已观察到的差异。原先的通过标准不变。把观察、脚本和最后判断的哈希保存在本地，再查看源代码。[精度探针](precision.json) · [揭晓前判断](04-blind-verdict.json) · [揭晓后的源码核对](05-source-review.md)

## 查到了哪一步

| 原库中的行为 | 实测结果 |
|---|---|
| 加入已知噪声，捕获实际送进预测器的图片与时间步 | 时间步完全匹配。输入与双精度独立公式的最大绝对差为 `7.41e-8`。 |
| 提交真实噪声，再给每个像素都多报 0.1 | 满分答案的 loss 为零，偏移答案逐例为 0.01，最大绝对差小于 `7e-18`。三点估计在五批均为零。 |
| 提交各像素不同的预测，独立核对梯度 | 预测梯度最大绝对差 `3.47e-18`。从逐像素梯度反推的训练目标与噪声最多相差 `2.22e-16`。简单可学习预测器的参数梯度最大绝对差 `6.94e-8`。 |
| 把已知噪声交给原库反向一步 | DDPM 后验均值、方差及未裁剪干净图通过。DDIM 确定性一步的最大绝对差为 `1.47e-6`。含首末时间步。 |
| 换用原库随机初始化的真实 U-Net | 同一批输入重放一致。对 651,041 个参数，更新前后逐一比较梯度，主阈值违规均为 0。做一次 SGD 后有非零梯度的参数张量从 2 个升至 38 个，梯度最大绝对差两次均为 `1.19e-7`。这一步用于检查训练连接。 [原生 U-Net 记录](native_unet.json) |

五个批次共享同一配置。48 个发现集检查与 32 个留出集检查是重复测量的通过数。真实 U-Net、额外 200 个系数读数单列。

### 双精度输入留下了什么线索

给出全 1 图像和全 0 噪声，原库直接返回信号系数；对调两种输入，就能单独读取噪声系数。100 个噪声等级、两类系数，共 200 个双精度输出。200 个读数都逐位等于对应双精度参考值舍入成 float32 再升回 float64 后的数。与未经舍入的对应值均存在差异。例如第一个信号系数的独立值是 `0.9997499687421851`，实际读数是 `0.9997499585151672`。

源码显示，调度表最初采用 NumPy float64，按时间步提取并转为 PyTorch 张量的辅助函数显式调用了 `.float()`。这解释了孤立加噪系数的读数，主阈值下无需作常数补偿。对其他计算的全部微小残差，实验没有逐处归因。[调度表的构造](https://github.com/openai/improved-diffusion/blob/1bc7bbbdc414d83d4abf2ad8cc1446dc36c4e4d5/improved_diffusion/gaussian_diffusion.py#L132-L151) · [系数提取处](https://github.com/openai/improved-diffusion/blob/1bc7bbbdc414d83d4abf2ad8cc1446dc36c4e4d5/improved_diffusion/gaussian_diffusion.py#L828-L841)

## 适用范围

这次检验覆盖指定配置、可控的合成输入、一步反向公式与一小步真实网络优化。没有长训练、生成样本质量评价、学习方差分支或其他预测目标的证据。结果给出了一次新上游实现的无故障判定和一个成功的内部精度预测。单例不能估计自然缺陷检出率或总体误报率。本地哈希与时间记录可检查存档是否一致，未进行第三方时间认证。

## 核验与复跑

在课程仓库根目录运行。检查已有记录只需 Python 标准库。

```powershell
python outputs/blind-ddpm-2026-12-05/check_evidence.py
```

重新测量用 CPU，实测环境为 Python 3.10.11、PyTorch 2.6.0+cpu、NumPy 1.26.4。使用取材记录中的官方提交。下方输出放入单独目录，保留原有记录。

```powershell
$study = 'outputs/blind-ddpm-2026-12-05'
$upstream = '.local/blind-ddpm-20261205/raw'
$rerun = Join-Path '.local' ('ddpm-replay-' + [guid]::NewGuid().ToString('N'))
New-Item -ItemType Directory -Path $rerun | Out-Null
python "$study/run_blind.py" --upstream $upstream --stage discovery --out "$rerun/discovery.json"
python "$study/run_blind.py" --upstream $upstream --stage holdout --out "$rerun/holdout.json"
python "$study/native_unet_probe.py" --upstream $upstream --out "$rerun/native_unet.json"
python "$study/precision_probe.py" --upstream $upstream --out "$rerun/precision.json"
```

新机器可先用 `git clone https://github.com/openai/improved-diffusion.git .local/blind-ddpm-20261205/raw` 取材，再在该目录运行 `git checkout --detach 1bc7bbbdc414d83d4abf2ad8cc1446dc36c4e4d5`。主运行器逐次检查目标提交及已跟踪文件，并直接调用课程仓库的三点估计器。

# ECE285 候选二：第一周 GPU 实测报告

日期：2026-10-21。题目：Beyond Gradcheck: Reusable Objective Contracts for Generative Training。

**结论：第一周工程流程跑通，RTX 3080 12GB足够当前规模；但两条固定contract没有体现出相对直接数学unit tests的检出优势。** 它们能补充数值梯度检查，却仍会遗漏目标公式错误。此次结果支持继续研究“测试覆盖和跨实现成本”，不支持宣称已有新的、更强的通用验证方法。

全部环境、模型、数据、缓存、日志和产物位于 `G:/CodexData/2026-10-15/new-chat-3/pilot-week1`。没有付费API调用。相关目录逻辑文件大小约10.1 GiB，包含隔离环境和下载缓存；不是GPU显存占用。

## 1. 实际完成的范围

| 项目 | 已执行内容 | 边界 |
|---|---|---|
| GPU环境 | Python3.10.11，torch2.6.0+cu124，torchvision0.21.0+cu124；独立代理按文档成功执行CUDA前向/反向核验 | 原基础解释器的CPU torch未修改 |
| 受控错误 | VAE/DDPM共8错误＋8正确变体，2个模型实现，3个种子；96次完整GPU评估 | 16种语义case；不是96个独立错误；两个本地实现共享目标函数代码 |
| 基线 | 普通finite/梯度健康检查、8方向数值gradcheck、独立公式loss和梯度参考 | 参考基线知道指定目标，使用候选模型输出；不是完整可信训练系统 |
| 固定规则 | VAE改变β不改变decoder梯度；DDPM保持实际xt不变时，改变噪声标签满足指定梯度响应 | 必要条件，不是正确性证明；没有根据结果补规则 |
| 外部迁移 | 固定commit的AntixK/PyTorch-VAE，保留原始BetaVAE和loss；GPU迁移通过 | 一个正确实现的非盲适配，不是外部错误检出benchmark；未测人工成本 |
| 自然生成流程 | 本地Qwen2.5-Coder-1.5B-Instruct生成4个loss函数，全部保留、0修复 | 单函数任务；非完整agent训练程序；非前沿coder代表样本 |
| 短训练 | MNIST VAE与CIFAR-10 DDPM各200步、batch32 | 仅正确实现；无收敛、测试集或生成质量结论 |

第一周原方案中的“8困难错误”实际包括6个通过方向gradcheck的语义错误及2个断梯度对照。不能把8个都称作gradcheck无法发现的错误。

## 2. 受控检出结果

| 检查方式 | 检出错误类型 / 8 | 误报正确类型 / 8 |
|---|---:|---:|
| 普通finite loss＋梯度健康检查 | 1 | 0 |
| 8个密集随机方向的数值gradcheck | 2 | 0 |
| 两条冻结的contracts | 4 | 0 |
| gradcheck与contracts任一报警 | 5 | 0 |
| 直接按目标公式写的数学baseline | 8 | 0 |

每一类型在2个本地实现×3种子的6次探针中结果一致。0误报只描述8种设计正确变体，不是普遍0误报率。没有对重复种子伪造独立样本置信区间。

| 错误 | 普通检查 | gradcheck | contract | 数学baseline |
|---|---|---|---|---|
| VAE：β错误地乘到整个loss | 漏检 | 漏检 | 检出 | 检出 |
| VAE：省略KL | 漏检 | 漏检 | 漏检 | 检出 |
| VAE：KL符号错误 | 漏检 | 漏检 | 漏检 | 检出 |
| VAE：重建项detach | 漏检 | 检出 | 漏检，零梯度平凡成立 | 检出 |
| DDPM：把x0当作epsilon目标 | 漏检 | 漏检 | 检出 | 检出 |
| DDPM：sum替代规定的mean | 漏检 | 漏检 | 检出 | 检出 |
| DDPM：目标加固定偏置 | 漏检 | 漏检 | 漏检 | 检出 |
| DDPM：预测值detach | 检出 | 检出 | 检出 | 检出 |

6个gradcheck通过的错误中，contract补抓3个。它们对数学baseline没有新增覆盖。VAE decoder规则无法约束KL内容；DDPM差分规则会抵消常量目标偏置，漏检符合其数学边界。

原始记录：`pilot-week1/results/controlled_20261021/controlled.jsonl`；汇总：同目录`controlled_summary.json`、`controlled.csv`。所有96条记录完整，无error/inconclusive；独立聚合审查见`pilot-week1/notes/final_controlled_audit.md`。

## 3. 四次本地代码生成：保留失败和所有分母

4次请求在生成前固定，种子101–104，temperature0.4、top_p0.95、每次最多1000个新token、修复次数0。实际生成609 tokens，总生成时间14.88秒，不含加载模型。源代码先检查，再在实际小模型输出上执行。主要fixture为B=4，另测B=1；这两个fixture在生成后选定，属于开发性检查，不是预注册盲测。

| 请求 | 主要fixture结果 | 普通检查 / gradcheck / contract | 数学baseline |
|---|---|---|---|
| C001 VAE | 单通道softmax导致log(0)，loss非有限 | 均报警 | 报警 |
| C002 VAE | 能运行且loss有限，但重建项符号、batch归一化和KL归约错误 | 均通过，漏检 | 报警 |
| C003 weighted DDPM | `[B]`权重直接乘`[B,3,H,W]`，B=4时报形状错误 | 无法完成检查；记录运行错误 | 无法完成检查 |
| C004 DDPM | 符合给定目标，所测fixture均通过 | 均通过 | 通过 |

C003在B=1时能运行且通过全部检查，说明只试batch1会掩盖广播问题。

4次中：3次能执行到loss（1个非有限值），2次产生有限scalar loss（其中1个语义错误、1个正确），1次运行时报错。不能把运行异常算作contract成功识别语义错误；也不能用1个有限语义错误估计普遍检出率。对这唯一有限语义错误，数学baseline检出，当前contract漏检。

原始prompts、回答、耗时和评估在`pilot-week1/results/coder_pilot/`。独立源码标注见`notes/coder_source_review.md`，标注者未读取detector结果；它仍是同模型家族AI审查，不是两人独立人工标注。

## 4. 外部实现迁移与工程修订

来源：AntixK/PyTorch-VAE，commit `a6896b944c918dd7030e7d795a8c13e5c6345ec7`。原始class、BaseVAE和loss代码的SHA256均核对；使用其允许的较小hidden_dims，但保留decoder要求的末层512。没有重写其损失，也没有注入错误。

首次GPU运行中，contract本身通过，但附加的前向输出`torch.equal`逐位一致性检查失败。原结果完整保留为`results/external_vae_gpu_initial.json`。适配器随后补齐CUDA确定性设置，保持种子285、容差和逐位相等标准不变。重跑结果为：前向输出逐位一致，decoder梯度差0，decoder梯度范数约0.1344，encoder梯度随β变化，非零响应控制通过。见`results/external_vae_gpu_deterministic.json`。

这是明确记录的执行设置修正，不是一次完全无修订的成功，也不是通过调容差取得成功。尚未定位首次非确定性的具体算子。受控96次实验使用的规则和目标代码未变，外部适配器变更不影响该批原始结果。

## 5. 实测算力与训练边界

| 项目 | 模型/精度 | 测量结果 |
|---|---|---|
| VAE短训练 | 102,816参数，FP32，batch32，200步 | 前20步平均loss517.99→末20步196.88；预热后step中位数1.88 ms；PyTorch allocated峰值约69.5 MiB |
| DDPM短训练 | 11,707参数，FP32，batch32，200步 | 0.8671→0.1555；step中位数5.72 ms；allocated峰值约103.6 MiB |
| 本地coder | 1.5B，FP16，4次请求 | 单次2.79–4.40秒；allocated峰值约2.90 GiB |
| 受控checker | FP64，batch4 | 整个case的各检查合计allocated峰值约71.5–88.6 MiB |

以上显存是PyTorch记录的allocated峰值，不含驱动、桌面等整卡占用。训练仅在各数据集前1024张训练图像上执行；这些模型远小于最终可能采用的DDPM。不能把1.88/5.72 ms外推成标准大U-Net或完整课设耗时。

训练step计时同步CUDA，包含forward/backward/optimizer及取loss值；不含下载、环境安装、模型启动、fixture采样和周边工作。正式受控与短训练进程记录约14秒，也不包括此前安装和另外两项实验。

checker每次计时的中位数如下，仅作当前实现的描述：

| 方法 | VAE ms | DDPM ms |
|---|---:|---:|
| 普通检查 | 4.129 | 11.155 |
| 8方向gradcheck | 24.189 | 64.613 |
| 数学baseline | 6.859 | 21.033 |
| contract | 3.283 | 20.111 |

各方法覆盖不同、固定执行顺序、涉及参数组和同步/日志开销不同。VAE contract只检查decoder，不能据此声称它比数学baseline更高效。人工编写或迁移时间尚未测量。

## 6. 冻结与复现信息

- 环境规格：`pilot-week1/env-spec.json`。核验脚本对排序键、紧凑序列化的规范化JSON计算SHA256，值为`f67f397740d60a37a45269cfd2da13cc4f8bf284883102eaa58b5cd4201b9c0f`；原文件字节SHA256为`45c2721237d712d7214451dc816b43c00473d50e47fe0eedb3f8c4d7b37a83f0`。二者计算对象不同，文件未因此变化。
- 初版和正式版预注册均保留。正式GPU运行前，因PyTorch fast-mode在失败后调用昂贵全Jacobian诊断，改为8个密集Rademacher参数方向的官方gradcheck。这不是完整坐标Jacobian；CPU功能检查已先执行，不声称完全无前置观察。
- MNIST由torchvision官方源下载；CIFAR原服务器慢，改用多伦多大学HF组织`uoft-cs/cifar10`固定revision `0b2714987fa478483af9968de7c934580d0bb9a2`。只转换前2048张作pilot。源parquet SHA256为`8428b53a88a11ac374111006708df51469e315a22ac6d66470afd9c78d2ae883`。中止的原站部分下载未参与实验。
- coder固定revision `2e1fd397ee46e1388853d2af2c993145b0f1098a`，离线加载公开safetensors，无远程代码信任。加载时出现SDPA/sliding-window提示；固定模型config实际`use_sliding_window=false`，不把此次输出当官方精度benchmark。
- 运行manifest保留开始时的`status: running`原记录；`COMPLETED.json`和完整96行记录证明完成。不要只读开始标志误判仍在训练。
- 复现入口与已知限制见`pilot-week1/README.md`。所有自然回答未修复、未替换、未挑选。

## 7. 对选题的实际判断

工程gate通过：关系在所测设置下稳定、数学基线真实可运行、有一个外部正确实现迁移、4次coder流程完整。研究优势gate尚未通过：受控8错与本地自然有限语义错误均未体现相对直接数学tests的新增检出；复用成本也没有证据。

不建议现在扩大成“通用验证框架”或承诺主会创新。若继续，下一项应是小规模、留出实现上的适配成本比较，明确衡量已有公式测试与contract分别需要改多少接口、耗费多少人工时间；如果没有成本优势，就把课程项目收敛为“生成模型目标错误：哪些简单测试已经足够、哪些会漏”。不为提高本轮数字而回填新规则。

未完成且不属于本周结论：40例主实验、TrainCheck真实适配、自然24次主实验、错误模型短训练比较、人工成本试验、修复反馈对照、收敛模型和生成质量评价。

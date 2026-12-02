# Practical Objective Testing for VAE and Diffusion Training

*ECE285 · Deep Generative Models*　 [课程报告](outputs/final/report.pdf)　/　[八分钟演示](outputs/final/slides.pdf)　/　[代码与复现](docs/reproduction.md)

给下面两个 VAE 看同一张手写数字，它们都能把它画回来。如果把原图拿走，让它们自己写几个数字呢？

![MNIST 手写数字的配对实验。两个 VAE 都能重构输入；从同一个标准正态先验采样时，去掉 KL 项的一组生成了纹理。](docs/readme/vae-cover.png)

左列的两行都读得出「6、1、2、7」。少了 KL 损失，编码器依然能为每张图找到足以还原它的位置，两组的重构误差都在 108 左右。右列改从标准正态分布抽取位置。对下面那个模型，这些位置落在了解码器不熟悉的地方，数字成了一团灰影。[VAE 实验记录](phase2/results/e3/e3_cpu_01/e3_report.md)

## 从同一团噪声开始

扩散模型也有类似的错觉。把正确噪声标签 `ε` 换成 `ε + 0.01`，两个模型的验证误差都约为 **0.021**，生成数字的特征距离却从 **21–26** 升到 **52–65**。把偏移加大到 **+0.03**，就能直接看它怎样改变笔画。[较小偏移下的四组样本](docs/readme/ddpm-offset.png)

<picture>
  <source media="(prefers-reduced-motion: reduce)" srcset="docs/readme/denoising-still.png">
  <img src="docs/readme/denoising.gif" alt="同一组噪声经历 100 步 DDIM 去噪。对比正常模型、目标偏移 +0.03 的模型，以及每步减去测得偏移后的同一模型。">
</picture>

三列中相同位置的数字从同一份噪声出发。右边那列沿用中间模型的全部权重，每步只从预测噪声里减去一个数。这个数可以从训练代码里读出来。给平方损失三个试探预测，抛物线的最低点就告诉我们目标偏了多少。[动图最后一帧](docs/readme/denoising-still.png) · [三点估计的实验](phase2/results/extensions/challenge/summary.md)

**如果只是画面偏亮，最后把它调暗就够了吗？** 我们把成品的平均亮度调到与正常模型相同。在 +0.03 下，三个种子的特征距离反而都变大了。逐步减去测得的噪声偏移，三个种子的结果都回到了正常模型的范围。

![三个训练种子的 MNIST 特征距离，越低越好。偏移 +0.03 后为 189–225，匹配最终亮度后为 274–346，每步校正后回到 21–25。](docs/readme/sampling-distance.png)

FD 衡量真实与生成数字在同一个 MNIST 分类器特征空间中的分布差异。每个条件生成 10,000 张图，图中的三个观测对应三个配对训练种子。[逐种子数据](phase2/results/extensions/sampling/paired.csv) · [全部采样对照](phase2/results/extensions/sampling/report.md)

## 能在训练之前发现吗？

我们给 VAE 和 DDPM 植入了八类错误。数值梯度检查抓到 **2/8**。代码即使写错了公式，仍然可以把这个错误公式求导求对。检查目标函数应当满足的梯度关系，能抓到 **6/8**。那个始终多出来的常数偏移，恰好会在比较两次梯度时相减抵消。独立写一遍声明的公式，同时比较损失值和参数梯度，在这组探针上抓到了 **8/8**。[八个错误分别被谁抓到](phase2/results/followup/followup_01/a1_ablation.md)

在固定版本的 Pythae 和 lucidrains 上，独立公式也检出了全部八类植入错误，30 次正确对照全部通过。性质测试遇到了一个实际限制：lucidrains 以 float32 保存噪声调度系数，严格输入容差下无法给出结论。[跨库结果](phase2/results/e2/external_20261123/audited_table.md)

用下面这一行可以从存档重算偏移、核对采样得分，并复查代码修复实验的评分。只需 Python 标准库。

```sh
python phase2/extensions/audit_extensions.py
```

[完整复现指南与实验档案](docs/reproduction.md) · [第一次 GPU 实验留下的记录](outputs/candidate2_week1_results_2026-10-21.md)

# 三分钟双人汇报排练稿

对应 Jeremy Lin、Qihan Bao 的七页《Practical Objective Testing for VAE and Diffusion Training》。建议 Qihan 讲第 1–4 页，用自己的 VAE 作业自然引入第 4 页；Jeremy 接第 5–7 页。若对调，第一人可将 “In my VAE homework, I compared …” 换成 “In class, we discussed the difference between reconstructions and samples from the prior.” 秒数是排练目标，包含换页、指图和交接。

## Qihan · 0:00–1:30

**P1 · 0:00–0:17 · 指向 `eps + 0.01`**

These two lines both run. Look at the second one. We changed the noise target by just one hundredth. How would we catch that before spending hours on training?

**P2 · 0:17–0:39 · 指向 Reference 和 Gradcheck**

We fixed the model weights, the batch, and the noise. Gradcheck asks whether the code computes its own derivative correctly. Our reference asks a different question. Do the loss and its gradients agree with the formula we meant to write?

**P3 · 0:39–1:05 · 指 C0、C1、M 三列**

Across eight planted errors, gradcheck caught two. Our first property tests caught four. Adding a check on the VAE encoder brought that to six. The independent formula caught all eight. That changed our question. What happens to the images when a property test misses a mistake?

**P4 · 1:05–1:30 · 先看重构，再看右下角；问完换人**

In my VAE homework, I compared reconstructions with samples from the prior. Here we did that on handwritten digits. The middle rows look alike. But look at the bottom right. Without the KL term, the prior samples barely resemble digits. What about diffusion? The next part will be presented by my partner Jeremy.

## Jeremy · 1:30–3:00

**P5 · 1:30–1:59 · 指右边样本；口述 seed 17 的近似值**

Back to the extra one hundredth. Both diffusion models scored around point zero two one on held-out noise prediction. But look at the digits on the right. In one paired run, the feature distance between real and generated digits jumped from twenty-one to fifty-four. Lower is better.

**P6 · 1:59–2:43 · 指左图 +0.01，对照 Match brightness 和 Subtract estimate**

Could the offset itself explain the damage? We gave the training loss three predictions. One was the known noise, one slightly lower, and one slightly higher. Those three scores locate the minimum of the squared loss and tell us how far the target shifted. We kept the model frozen and subtracted the estimate at every denoising step. The distance came back to twenty-one. Just matching the brightness of the final images left it at fifty-three. The same pattern held across three seeds.

**P7 · 2:43–3:00 · 看观众收尾**

So compare the loss and its gradients with the intended formula before training. In our diffusion example, that check caught a tiny error whose effect became obvious during sampling.

## 被问到研究过程时

- **为什么想到这个问题？** ECE285 的 VAE 让我们区分重构一个给定输入和从先验生成新图。省掉 KL 后，仍有一个能下降的重构项。由此可以提出一个可验证的问题：如何知道代码优化的是指定公式？HW1 的胸片图并排展示了输入、重构和先验生成。项目把同一问题放到 MNIST 上做配对实验。
- **第一周改了什么判断？** 最初两条性质测得 4/8，独立公式已经达到 8/8。随后用 encoder 对 β 的反应补上两类 KL 错误，并梳理剩下的两种情况。固定的扩散目标偏移在梯度差分里抵消；VAE 重构断梯度时，部分检查缺少信号。
- **为什么选固定偏移？** 它既能避开差分规则，又能给出有方向的预测。若有统一偏移，平方损失的最低点应当平移；减掉估计值应让生成质量接近干净模型。三点测最低点，是为了得到符号和幅度。
- **怎么验证这个解释？** 在相同初始噪声、冻结模型下比较逐步减偏移和最终图像亮度匹配。同一训练种子 17 下，干净、偏置、只调亮度、逐步修正的 FD 分别为 20.65、54.19、53.10、20.73。另两个种子同趋势。给干净模型逐步加回偏移也使该种子的 FD 升至 54.29。
- **适用范围？** 核心行为证据来自 MNIST 上的小模型与人为注入的误差。三点法定位平方损失在统一偏移方向的中心。正负空间偏差可能互相抵消；离开这类诊断，仍需完整目标检查。外部 Pythae 和 lucidrains 的数学参考检出 8/8 类受控改动，30/30 个干净探针通过。严格输入容差下，lucidrains 的性质测试给出证据不足。

## 上台前优先改动

1. 第 1 页放大两行代码或只显示右侧 `eps` 与 `eps + 0.01` 的差别。第 2 页压短说明，PowerPoint 导出后第一个框底部和第二个框中部有叠字。
2. 第 3 页删除 “by construction”，写 “The reference flagged all eight planted errors on our probes.” 第 4 页把 “Reconstruction is unchanged” 改为 “Reconstruction error stayed similar.”
3. 第 5 页首次介绍 FD 为 MNIST 分类器特征空间中生成样本与真实样本的 Fréchet 距离，越低越好。第 6 页图挡住副标题末尾，缩短为 “Three loss values locate the offset.” 在 “about 4%” 前注明 “at +0.01”。
4. 第 7 页和第 5 页备注删除 “6 of 8 errors raised no training-loss alarm”。在 +0.01 对比里，正常组和偏置组都触发过同一种趋势告警。换为 “At +0.01, both models had validation noise MSE near 0.021, while sample FD more than doubled.” 外部迁移写清是数学参考在两个库中都检出受控改动。

## 查数

[第一周记录](candidate2_week1_results_2026-10-21.md) · [项目方案](ECE285_PROJECT_PROPOSAL.md) · [VAE 配对训练](../phase2/results/e3/e3_cpu_01/e3_report.md) · [DDPM 训练与告警](../phase2/results/e3d/e3d_01/e3d_report.md) · [各随机种子逐项采样结果](../phase2/results/extensions/sampling/paired.csv) · [跨库核对](../phase2/results/e2/external_20261123/audited_table.md)

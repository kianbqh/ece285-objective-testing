# 在两个匿名历史版本中定位一次 DDPM 训练故障

盲判为 **B 有故障、A 已修复**。揭晓后，B 对应 tqch/ddpm-torch 的历史父提交 `a28b719`，A 对应作者直接修复的 `a53a61a`。实验在 CPU 上通过原始训练入口重现错误。作者改动所在的分支及其返回类型均与揭晓前的诊断一致。[封存判断](04-pre-reveal-verdict.json) · [作者改动](https://github.com/tqch/ddpm-torch/commit/a53a61a7881da456a4fb99145f5b63961f05df82)

## 如何避免按答案出题

选材员单独查找真实修复，确认它能在小规模 CPU 条件运行。以系统随机数给两个上游完整版本分配 A/B，记录各侧 28 份跟踪文件的哈希，并在诊断前公布带盐答案的摘要。诊断端获得共同接口，预先知道这是一对历史修复版本，不知道身份或改动。实验使用上游原始训练模块；统一加载器跳过顶层与数据下载等无关的导入。独立参考按扩散公式编写。[选材承诺](commitment.json) · [事前方案](01-plan.md) · [公开接口](public-interface.md)

先运行三个发现种子。得到异常后，使用公开参数和返回值做探索检查，观察关闭裁剪时实际传递的对象。封存故障诊断及留出预测，再开两个新种子。留出实验完成后再次封存，最后公布原始答案并查看源码和作者修复。[发现集判断](03-discovery-lock.json) · [揭晓前最终判断](04-pre-reveal-verdict.json) · [原始带盐答案](05-answer.json) · [作者记录核对](05-author-review.md)

## 从训练入口一步步排查

| 测试 | A | B |
|---|---|---|
| 普通 MSE，3 种预测目标、2 种固定方差、5 批 | 30/30 配置通过 | 30/30 配置通过 |
| KL 训练，预测噪声或干净图，固定方差 | 40/40 正常，数值与独立参考相符 | 40/40 在返回训练 loss 前抛出 AttributeError |
| KL 训练，直接预测反向均值，固定方差 | 20/20 训练 loss 通过 | 20/20 训练 loss 通过 |
| 直接预测均值，关闭裁剪，请求额外返回估计的干净图 | 图像张量 | Python 函数；给它一个新张量，它原样返回同一对象 |

KL 表将首个时间步的离散高斯解码负对数似然与非首步的高斯后验 KL 分开测量，合计每版 60 个条件。留出集单独看，A 24/24 正常，B 的噪声/干净图条件 16/16 报错，直接均值 8/8 通过。普通 MSE 表中每次检查逐例 loss、梯度、一次更新、三点试探和内部取噪等。测试次数是对一种故障的重复验证。[发现集版本 A](discovery-kl-A.json) · [发现集版本 B](discovery-kl-B.json) · [留出集版本 A](holdout-kl-A.json) · [留出集版本 B](holdout-kl-B.json)

原始 KL 训练会请求反向分布函数关闭裁剪。B 在需要根据干净图计算后验时，尝试读取一个函数的 `ndim` 属性，因而中断。直接预测均值能绕过这次张量运算；通过额外返回值，可以直接取到那个函数。保持原始模型与输入，临时把反向函数的裁剪开关打开，B 的同批训练即可算出 loss。这项干预仅用于定位。正式修复需在关闭裁剪的情况下仍传递原张量。[原始路径和开关对照](holdout-route-B.json) · [返回对象的验证](holdout-callable-B.json)

揭晓后的源码显示，第 122 行旧的条件表达式位于 lambda 函数体内，关闭裁剪时，调用结果是一个新的恒等函数。作者把条件移到选择两个函数的位置，使后续调用返回张量。上游提交另改了 toy 版本的一处注释。这个结果可定位到训练中断的原因；实验没有训练完整模型，也没有测量该历史修复对图片指标的影响。[原始差异](reveal/upstream.patch)

## 两版共有的独立观察

两版的正向分布接口均在第三个返回位置给出标准差，接口约定为对数方差。该行为在揭晓前单独记录并排除在 A/B 判分之外。作者在一年后的 issue #9 修复了同一行，改为返回对数方差。两版上共同观察到的学习方差组合 TypeError 同样未用于版本判别，本次未将其归因为已验证的作者修复。[额外黑盒记录](discovery-transition-extra-B.json) · [后来的 issue](https://github.com/tqch/ddpm-torch/issues/9) · [后来的修复](https://github.com/tqch/ddpm-torch/commit/5a2566e1583aa442ed0d5ea414da7c1d6d38261f)

揭晓后另外检出这次独立修复与其直接父版本，在 17 个时间点重放。旧版第三项逐点等于标准差，新版逐点等于对数方差。例如方差为 0.01 时，返回值由 0.1 变为约 −4.60517。此复跑单独记录。[2023 修复前的重放](postreveal-logvar-parent.json) · [2023 修复后的重放](postreveal-logvar-fix.json)

## 核验和重复测量

在本目录运行 `python verify_pair.py` 可用标准库复核带盐承诺、两次盲判的文件摘要、上游快照清单及统计。时间和摘要为本地记录。

保管人保留了项目下 `.local/real-ddpm-pair-20261205/opaque/A` 和 `B` 的原始快照。在本机本目录用以下命令可单独重跑两种训练目标。使用新输出目录可保留原始记录。

```powershell
$rerun = Join-Path '../../.local' ('pair-recheck-' + [guid]::NewGuid().ToString('N'))
New-Item -ItemType Directory -Path $rerun | Out-Null
foreach ($label in @('A', 'B')) {
  python mse_probe.py --label $label --stage holdout --out "$rerun/mse-$label.json"
  python kl_probe.py --label $label --stage holdout --out "$rerun/kl-$label.json"
}
```

两版均为原始 Git 内容。将仓库复制到其他机器时，可按 [揭晓清单](05-answer.json) 把相应提交的目录树放到上述 A、B 两个路径后复测。诊断的适用范围是明确支持的小输入 CPU 路径。此单例说明这些行为检查能定位一次真实历史错误，无法估计面对随机新仓库时的一般检出率。

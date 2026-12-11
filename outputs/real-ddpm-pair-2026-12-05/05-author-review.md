# 揭盲后与作者历史修复的核对

诊断团队判为 **B 有故障，A 已修复**。其封存判断还指出，关闭干净图裁剪后，本应直接返回图像张量的步骤返回了一个恒等函数对象。这两项都与作者原始修改相符。证据适用于所测历史版本与分支。[揭盲前的判断](04-pre-reveal-verdict.json) · [作者的提交](https://github.com/tqch/ddpm-torch/commit/a53a61a7881da456a4fb99145f5b63961f05df82)

| 匿名编号 | 还原出的 Git 版本 | 身份 |
|---|---|---|
| A | `a53a61a7881da456a4fb99145f5b63961f05df82` | 官方仓库作者 tqch 于 2022-08-16（作者当地时间）提交的修复，已进入默认分支 master。[源码](https://github.com/tqch/ddpm-torch/blob/a53a61a7881da456a4fb99145f5b63961f05df82/ddpm_torch/diffusion.py#L121-L132) |
| B | `a28b719fad453db1a12d9f8359e0d9a3722a9357` | A 的唯一直接父提交。[源码](https://github.com/tqch/ddpm-torch/blob/a28b719fad453db1a12d9f8359e0d9a3722a9357/ddpm_torch/diffusion.py#L121-L132) |

## 训练中实际发生什么

训练器调用 `train_losses`，KL 路径再调用变分损失与反向后验计算，明确传入 `clip_denoised=False`。B 第 122 行的 Python 条件表达式落在外层 lambda 的函数体里。调用它时，关闭裁剪的分支会把内层函数本身返回。预测噪声或原图时，后续后验计算读取这个对象的 `ndim`，训练损失求值中断。直接预测逆均值时，后验均值可直接使用网络输出，因此同样的坏干净图返回项可以与仍能计算的训练损失共存。普通 MSE 使用自己的目标与网络输出计算平方差，不走这段逻辑。这些行为均与封存判断一致。[训练器调用](https://github.com/tqch/ddpm-torch/blob/a28b719fad453db1a12d9f8359e0d9a3722a9357/ddpm_torch/train_utils.py#L99-L106) · [KL 与 MSE 分支](https://github.com/tqch/ddpm-torch/blob/a28b719fad453db1a12d9f8359e0d9a3722a9357/ddpm_torch/diffusion.py#L199-L237)

作者将两个可调用对象分别加上括号，使程序在赋值时就选定裁剪函数或恒等函数。A 在关闭裁剪时调用恒等函数，取得原图张量。整个提交只涉及两个文件，各替换一行。图像实现的改动会改变运行行为；toy 实现只改了行尾注释。GitHub 官方接口能核实默认分支内的作者提交和唯一父版本；提交关联 PR 接口返回空列表，该次修复的证据使用 commit 和父版本。[作者完整改动](https://github.com/tqch/ddpm-torch/commit/a53a61a7881da456a4fb99145f5b63961f05df82) · [本机复核的原始差异](reveal/upstream.patch)

## 两版本共有的观察

诊断团队另外记录了两个版本在 `q_mean_var` 返回的第三项上的共同疑点，事前已排除其作为版本身份判据。该历史源码把噪声标准差当作对数方差；上游后来在独立的 issue #9 和另一次提交中把它改为 `log(1 − ᾱ)`。这提供另一条独立佐证。曾观察到的 learned-variance 异常也非本次差异，未单独归因为此修复。[后来的问题报告](https://github.com/tqch/ddpm-torch/issues/9) · [后来的独立修复](https://github.com/tqch/ddpm-torch/commit/5a2566e1583aa442ed0d5ea414da7c1d6d38261f)

## 封存校验

加盐答案摘要预先存于 12:20:50 UTC。诊断于 12:24:18 UTC 封存。12:24:30 UTC 核对锁定摘要后公布原字节答案，校验其 SHA-256 为 `2fc5e8eef706ddb98726aec4046809fde6c76cc2ab21fb512cf2fbb9c1dac624`，与事前承诺一致。每个匿名快照均包含该 Git 版本全部 28 个跟踪文件，制备时对每份文件重算 Git blob，揭晓时再按嵌入答案承诺的清单校验全部 56 份文件的原始 SHA-256。本地时间与哈希用于核对记录顺序和完整性。[加盐承诺](commitment.json) · [公布的原字节答案](05-answer.json) · [解封记录](reveal/history.json)

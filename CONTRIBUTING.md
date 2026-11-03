# 协作约定

## 开始前

阅读 [项目总述](outputs/ECE285_PROJECT_PROPOSAL.md) 和 [实验tracker](refine-logs/EXPERIMENT_TRACKER.md)。第一周是已测证据，P201–P208仍待执行；不要把计划写成结果。

每项工作创建一个分支，例如 `feat/encoder-beta-check` 或 `exp/pythae-reference`，完成后开pull request互相审阅。提交信息说明具体改动，不把模型生成的结论当实测证据。

```powershell
git switch main
git pull --ff-only
git switch -c feat/encoder-beta-check
# 完成修改并检查后
git add <明确选择的文件>
git commit -m "Add encoder beta-response check"
git push -u origin feat/encoder-beta-check
```

## 当前建议分工

| 新实现 | 人员A | 人员B |
|---|---|---|
| Pythae β-VAE | 数学reference | contracts |
| lucidrains DDPM | contracts | 数学reference |

在开始方法专属适配时记录真实人工时间；共同准备、AI等待和方法专属工作分开。两种方法都可以复用公共helper。不要在计时前先把adapter写完；没有记录的数据留空，不回忆补算。

## 实验记录

- 新代码和新实验建议放 `phase2/`，不要重写 `pilot-week1/` 的冻结实现与结果。
- 每次运行使用唯一ID，记录配置、种子、commit、环境、失败和适用范围。
- 更新tracker必须有对应证据；错误模型不一定在每项指标上更差。
- 模型、数据、缓存、安装日志和credentials不进Git。只分享必要的轻量结果；修改ignore规则时一并检查新增文件列表。
- 不直接运行旧环境核验/下载脚本覆盖历史 `results/environment.json` 等清单；本次协作入口在 `scripts/`。

## Pull request 应说明

改变了什么、为什么；如何验证；新增结果在哪里；哪些结论仍未验证。是否影响历史证据、baseline公平性或目标规格，也应说明。

当前仓库为private，队友需由仓库owner在 Settings → Collaborators 添加后才能clone。没有替用户自动邀请任何未知账号。

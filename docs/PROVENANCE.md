# 来源与迁移说明

整理日期：2026-11-02。

本项目来自原G盘ECE285候选二工作目录。本次建立独立协作仓库，复制当前候选二代码、文档和轻量证据，未重新训练、未修改第一周数学检查器、未将未来实验标为完成。

## 保留内容

`pilot-week1/` 的源码、JSON/JSONL/CSV/TXT记录、预注册、审查笔记及第三方源码按原字节保留。`.gitattributes` 禁止Git对这些快照做换行转换。模型checkpoint、大型下载和虚拟环境留在原本地资源位置。

当前项目总述、实验计划、tracker和结果报告的链接已改为仓库相对路径。它们原始字节副本保存在 `archive/original-documents/`；时间戳历史文档中的本机绝对路径只记录原运行环境，不是新成员安装指令。

## 历史manifest

- 原项目manifest保存在 `archive/ORIGINAL_MANIFEST.md`。
- `pilot-week1/FINAL_MANIFEST.json` 是当时的索引，不因这次整理改写。
- 其中固定名tracker的旧hash对应 `refine-logs/EXPERIMENT_TRACKER_20261021_005254.md`，不对应后来的v2最新版。
- 源码在受控运行后发生过已记录的外部VAE适配器确定性修订；原run manifest与最终snapshot覆盖不同时间点。详情见 `pilot-week1/notes/final_controlled_audit.md`。
- 本次复制校验记录见 `docs/IMPORT_MANIFEST.json`，不把整理过程当新的实验。

## 可移植性

`env-spec.json`、历史inventory中的绝对路径是当时机器元数据，未改成新机器路径，以保留证据。新的环境步骤和固定数据下载入口见根README。原coder生成脚本依赖历史snapshot路径，且会拒绝覆盖原输出；重新生成应使用独立输出和本机模型清单，而不是编辑历史回答。

本机的data/cache/.venv联接被Git忽略，队友clone后按README创建自己的环境和数据。原目录未删除或搬动，已有文件链接仍可使用。

# 本地实验环境
日期：2026-10-21
环境：pilot-week1/.venv，Python3.10.11；CUDA PyTorch2.6.0+cu124、torchvision0.21.0+cu124；RTX3080 12GB。
基础解释器G:/Python3.10/python.exe通过system-site-packages共享小型已有依赖；CUDA和本次新增包仅覆盖在G盘venv，没有修改基础解释器的CPU torch。
声明规格：env-spec.json；安装入口setup_environment.ps1。缓存、数据、模型、临时文件均在此pilot-week1目录。

按原样执行的核验命令（PowerShell）：
Set-Location -LiteralPath 'G:\CodexData\2026-10-15\new-chat-3\pilot-week1'
& '.\.venv\Scripts\python.exe' '.\environment_witness.py'

预期退出码0，输出CUDA_WITNESS_OK，torch=2.6.0+cu124，CUDA12.4，GPU=RTX3080，finite_backward=true。
仅此小型kernel witness；不运行正式实验，不下载、不修正环境。

正式运行（root统一安排GPU，核验代理不要执行）：
& '.\.venv\Scripts\python.exe' '.\runner.py' --mode all --run-id controlled_20261021
不同重跑必须使用新run-id，避免覆盖证据。

数据：MNIST官方torchvision下载；CIFAR原服务器约45KB/s，已在任何正式GPU检查前换为多伦多大学官方HF parquet镜像，commit/hash在results/cifar_mirror.json。取前2048张作小pilot；训练只用前1024张，非收敛/泛化证据。
gradcheck工程修订：PyTorch fast_mode在失败后自动算全Jacobian诊断，代价不适合本机pilot。正式GPU测试前改为8个密集Rademacher参数方向的官方数值检查；原预注册保留。所有active参数都参与，但不是完整坐标Jacobian。


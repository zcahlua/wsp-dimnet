# DimeNet++ × Astra：实验代码与执行报告

日期：2026-12-09。

**已实现代码，并实际运行数据准备、启动检查和程序测试；正式实验被环境阻塞。目前不能判断 Astra 能否改善充分训练的 DimeNet++。**

## 本次真实执行结果

| 项目 | 结果 | 证据 |
|---|---|---|
| 真实 QM9 数据 | 确认 130831 个分子 | `run/preflight.json` |
| 分区与分子 ID | 已冻结 110000 / 8744 / 256 / 1000 / 10831；保存原始 ID 与索引 | `run/split.json` |
| 官方模型初始化 | 已尝试，失败：`No module named scipy` | `run/preflight_execution.log` 和完整 traceback |
| 三宿主训练入口 | 已尝试，缺少 scipy、torch_cluster、torch_sparse、torch_scatter | `run/train_all_execution.log` |
| 未达标基线放行检查 | 编辑入口与最终测试入口均停止，无测试预测 | `run/editing_gate_execution.log`、`run/final_test_gate_execution.log` |
| 最终程序测试 | **50 项通过，0 失败，0 错误，0 跳过** | `run/unit_tests_execution.log`、`run/unit_tests.xml` |
| 完成正式训练的宿主 | **0 / 3** | 未生成合格检查点 |
| 真实 Astra 编辑轨迹 | **0 / 18** | 未调用正式编辑器 |
| 补丁选择预测／最终测试预测 | **0 / 0** | 无最终测试开启标记及结果 |

训练启动检查使用 `--max-steps 2` 限制技术会话；它不会降低每宿主 300 万步的正式门槛。依赖检查已先失败，实际连两步训练也没有执行。当前没有长期后台训练任务。

## 阻塞原因

当前环境为 macOS ARM64、Python 3.11.15、Torch 2.3.1、PyG 2.6.1、NumPy 1.26.4。PyTorch 在本次会话中报告 CUDA 和 MPS 均不可用；这描述的是当前环境可用性，不是对机器全部硬件能力的断言。

已尝试从官方 PyG 扩展索引安装依赖，但请求重试后以 `Operation not permitted (os error 1)` 失败，见 `run/dependency_install_attempt.json`。没有成功运行官方模型的前向／反向，也没有训练吞吐，**因此不能给出可靠训练小时数**。

这些是执行条件问题，不是 WSP 的负面实验结果。25 meV、.25 meV 和 2% 仍然只是预设判据，没有被填成实测成绩。

## 已实现的代码

- `runtime.py`、`train.py`、`train_all.py`：官方 DimeNet++，单一 LUMO 标签，三个独立种子，Adam AMSGrad、预热、指数衰减、EMA、梯度裁剪、验证选优与断点状态保存。未达到完整训练和质量门槛就不能编辑。
- `editing.py`：真实权重分页读取，无权重组访问限制，现有可训练参数的 scale/add/set；不设置32参数或1%修改上限。先封存证据、事实、假设与操作，后记录实测反馈和判断；最多八轮，失败也占用预算。
- `pipeline.py`：固定开发集、32案例状态摘要、候选父检查点管理、调用回执记录、独立选择和测试。检查数据、源码和检查点哈希；中断后保留已经完成的结果与尝试预算。
- `evaluation.py`：L1 偏移／仿射校准、独立梯度微调；原模型参与选择；先宿主内平均三次尝试，再对三个宿主等权平均；配对分子 bootstrap。

运行方法见 `README.md`，编辑器格式见 `ASTRA_EDITOR.md`，独立审查见 `AUDIT.md`。配置中明确标出了本次补充固定的实现选择，包括统一延长预算上限、微调超参数、校准方法与 bootstrap 设置。

## 必须保留的验证边界

1. 50 项程序测试使用了人工小模型和检查点夹具，只验证接口、约束和统计，不是充分训练的 DimeNet++ 或 Astra 真实研究结果。
2. 真实模型前向、反向、完整训练、数值续训等价性、32案例状态钩子、GPU吞吐和端到端编辑尚未成功实测。
3. Astra 采用**文件提交式接口**；尚未连接并核验真实服务版本，也没有伪造调用、修改理由或性能结果。正式运行仍需请求 `gpt-6.2-astra`、`xhigh`，保留实际服务回执。导入 JSON 字段通过检查不等于独立认证该调用发生过。
4. 无权重对照必须运行在不能读取评估器文件和检查点的环境中。接口限制不等于操作系统隔离，共享工作区代理不能充当已隔离的无权重对照。
5. 每宿主只有一个选定校准控制和一个选定微调控制；汇总数组复制槽位不产生新的独立重复。分子 bootstrap 也不估计新训练种子和新编辑轨迹的总体不确定性。
6. QM9 曾用于项目中的其他探索；本轮分区内部互斥，不宣称整个项目从未见过同一分子。

## 后续执行条件

需要能安装上述依赖的计算环境，正式预算建议在 NVIDIA GPU 上执行。先运行 `preflight.py` 成功初始化并测吞吐，再运行 `train_all.py`。只有三个宿主全部合格，才连接真实 Astra、完成18条轨迹、独立选择和最终测试。

若使用现成检查点，必须同时核对模型配置、LUMO单位、分子划分、独立种子、完整训练日志与质量门槛；任意公开检查点不能直接替代这三个来源明确的宿主。

交付包包含源码、配置、测试、实际日志、分子ID划分与审查说明，不包含原有约340MB的QM9文件，也不包含任何不存在的训练权重。

## 复核材料

- `run/execution_commands.json`：真实命令、退出码和耗时。
- `run/source_manifest.json`：源码、配置与文档的 SHA-256。
- `run/preflight.json`：协议、分区、QM9文件哈希及初始化错误。
- `run/unit_tests.xml`：最终50项测试结果。

实现依据：[作者配置](https://github.com/gasteigerjo/dimenet/blob/master/config_pp.yaml)、[PyG 2.6.1 模型源码](https://pytorch-geometric.readthedocs.io/en/2.6.1/_modules/torch_geometric/nn/models/dimenet.html)、[QM9目标与单位](https://pytorch-geometric.readthedocs.io/en/2.6.1/generated/torch_geometric.datasets.QM9.html)、[官方依赖安装说明](https://pytorch-geometric.readthedocs.io/en/2.6.1/install/installation.html)。

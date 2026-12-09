# DimeNet++ / QM9 LUMO：Astra 直接权重编辑实验

本目录把用户给出的完整协议落实为可分阶段运行的代码。**本次环境中尚未完成模型训练或 Astra 编辑，不能从接口测试得出 WSP 提升预测性能的结论。** 具体执行证据见 `run/preflight.json` 与执行报告。

## 固定实验

- 官方 PyG `DimeNetPlusPlus`，128 隐藏维度、4 交互块，配置完整保存在 `protocol.json`。
- 输入仅 `z`、`pos`；LUMO 为 `y[:,3]`，模型输出 eV，报告 MAE 乘 1000 为 meV。无标签标准化。
- 同一划分下三个独立初始化与训练宿主，种子 0、1、2。
- 训练 110000、基础验证 8744、开发 256、选择 1000、测试 10831；保存 processed index 与原始 `Data.idx`，使用 PCG64、划分种子 42。
- 每宿主至少 300 万步，batch 32、Adam AMSGrad、warmup 3000、指数衰减、EMA .999、梯度范数裁剪 10。
- 全部宿主必须达到验证 MAE ≤25 meV，完成共同预算，最后 30 万步最佳验证改善 <.25 meV；不满足则编辑入口拒绝执行。
- 若仍在改善，三个宿主统一追加 30 万步，最多追加 150 万步；这是本实现补充固定的操作性选择。
- 两个 Astra 条件 × 三个宿主 × 三次尝试，共 18 条独立轨迹，每条最多八个新候选。完整参数张量允许修改，不设置 32 参数或 1% 比例限制。

## 文件

| 文件 | 作用 |
|---|---|
| `protocol.json` | 预先固定配置、质量门槛、对照参数、统计方式与新增实现选择 |
| `runtime.py` | 官方模型、单标签数据视图、划分、哈希、质量检查 |
| `preflight.py` | 真实数据划分与官方模型初始化；可用时实测训练吞吐 |
| `train.py` / `train_all.py` | 单宿主断点训练／三宿主共同预算与统一延长 |
| `editing.py` | 无梯度参数操作、理由先封存、逐轮反馈与事后判断 |
| `pipeline.py` | 编辑准备、参数查询、候选执行、对照、独立选择及最终测试 |
| `evaluation.py` | L1 校准、独立梯度微调、配对统计与测试开启检查 |
| `ASTRA_EDITOR.md` | 给编辑器的权限、补丁与研究决策说明格式 |
| `tests_*.py` | 数据边界、封存、防误用和统计等程序测试 |

## 环境与安装

当前工作区原有 Python 环境为 `实验/wsp_gnn/.venv/bin/python`，Torch 2.3.1、PyG 2.6.1、NumPy 1.26.4。此次不升级已有依赖，也不改用另一个 GNN 代替 DimeNet++。

正式运行建议使用可安装依赖的 Linux NVIDIA GPU 环境。必须安装与 Torch 和 CUDA ABI 匹配的 `torch_scatter`、`torch_sparse`、`torch_cluster`，以及 SciPy。`requirements.txt` 固定版本；PyG 扩展安装方法以 [官方安装说明](https://pytorch-geometric.readthedocs.io/en/2.6.1/install/installation.html) 为准。

例如，**已经正确安装 Torch 2.3.1 + CUDA 12.1** 的新环境可以使用对应扩展索引：

```bash
python -m pip install torch-scatter==2.1.2 torch-sparse==0.6.18 torch-cluster==1.6.3 \
  -f 'https://data.pyg.org/whl/torch-2.3.0+cu121.html'
python -m pip install -r requirements.txt
```

这段命令不负责安装显卡驱动，不能直接套用于任意 CUDA 版本。可先用 `python -c 'import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available())'` 检查。当前运行环境访问下载地址被系统拒绝，依赖未成功安装。

数据路径应包含现成 PyG QM9 的 `processed/data_v3.pt`。在新机器上可先用官方 QM9 loader 准备数据，再运行实验；首次生成时必须核对版本、130831 个分子与 ID 哈希。分发包不包含约 340 MB 的已有 QM9 数据。

## 执行顺序

以下命令假设当前目录是本实验目录，`python` 指向已安装依赖的解释器。工作区的默认数据路径是 `../../data/QM9`；移动到新机器时显式指定路径。所有阶段使用同一个 `--run-dir`。

```bash
# 1. 冻结划分；模型可初始化时使用训练分区执行短吞吐测量。
python preflight.py --data-root ../../data/QM9 --run-dir run --device cuda

# 2. 训练三个正式宿主；同一命令可从检查点继续。
python train_all.py --data-root ../../data/QM9 --run-dir run --device cuda

# 仅验证短会话时可以使用 --max-steps 2，但这绝不降低300万步门槛。
# python train_all.py --data-root ../../data/QM9 --run-dir run --device cuda --max-steps 2

# 3. 宿主全部合格后，准备一条独立编辑轨迹。
python pipeline.py --run-dir run --device cuda start --condition weights --seed 0 --trial 0

# 真权重组可读取实际张量的一页；无权重组会被拒绝。
python pipeline.py --run-dir run --device cuda read-weight --condition weights --seed 0 --trial 0 \
  --candidate original --parameter emb.emb.weight --offset 0 --count 256

# 从真实 Astra 调用取得 proposal.json 和调用回执后，提交一次修改。
python pipeline.py --run-dir run --device cuda submit --condition weights --seed 0 --trial 0 \
  --input proposal.json --invocation invocation.json

# 实测反馈交回同一编辑器，取得其事后判断，再提交。
python pipeline.py --run-dir run --device cuda judge --condition weights --seed 0 --trial 0 \
  --candidate candidate_01 --input judgment.json

# 可继续下一轮，或关闭当前轨迹。
python pipeline.py --run-dir run --device cuda close --condition weights --seed 0 --trial 0
```

对 `weights/no_weights`、种子 `0/1/2`、尝试 `0/1/2` 各自独立重复上述编辑过程。每条轨迹从其原宿主重新开始，不共享其他轨迹的输出。不要用不同条件的数据或成功补丁帮助下一条轨迹。

```bash
# 4. 生成独立对照；每个宿主都要执行。
python pipeline.py --run-dir run --device cuda controls --seed 0
python pipeline.py --run-dir run --device cuda controls --seed 1
python pipeline.py --run-dir run --device cuda controls --seed 2

# 5. 全部18条轨迹和对照生成结束后，统一选择并封存。
python pipeline.py --run-dir run --device cuda select

# 6. 只有已封存的方案才能进入最终测试。
python pipeline.py --run-dir run --device cuda test

# 程序测试，不训练正式 DimeNet++。
python -m pytest -q
```

## Astra 连接与访问边界

本代码采用**文件提交式的评估器接口**，没有伪造任何 Astra 调用，也没有实现或验证某一外部模型服务的自动调度适配器。运行正式编辑时，调度方必须请求 `gpt-6.2-astra`、`xhigh`，保存服务真实返回的版本与回执，将提案和事后判断分别提交给评估器。`invocation.json` 要求 `actual_model`、`reasoning_effort`、`provider`、`request_id` 和原始 `receipt`。CLI 检查字段与协议是否一致，但不能仅凭手工 JSON 证明真实模型身份。

编辑器仅收到 `editor_bundle.json` 的序列化内容和许可 API 返回值。它不应拥有评估器目录、原始 QM9 文件、其他轨迹或任何选择／测试数据的读取权限。`no_weights` 禁止收到真实权重、张量数值统计及私有参数改动审计；仍允许提交尺度、加法和赋值操作。两条件都能看相同的开发预测、残差和状态格式。

**共享文件系统代理不构成严谨的无权重对照。** 这里实现了信息接口，正式调度仍须用隔离权限域或没有评估器文件访问权的服务来承载编辑器。本次未启动该调度，也未验证真实 Astra 返回版本。

每次修改前的文字是简洁的研究决策说明：证据、事实、假设、具体张量操作、预期、反证和代价。反馈后另存支持／反驳／不确定判断。它不证明内部机制，也不能替代独立测试。

## 对照与统计

校准候选为原预测、开发残差中位数偏移、二维 L1 仿射校准。梯度微调独立从原宿主出发，学习率 `[1e-5,1e-4]`，在 100 和 500 步保存候选，使用同一批 256 个分子；这些超参数是此次实现补充的预设选择。校准是单独的预测变换对照，不混入 WSP 参数编辑组。

每条轨迹只在其自身候选和原模型中选择；平局保留原模型。选择集分数不返回编辑器。三次尝试都进入报告，先在宿主内平均，再对三个宿主等权平均。配对 bootstrap 使用同一测试分子的误差差值，条件于已经固定的模型和补丁；它不估计新训练种子、新编辑轨迹的总体不确定性。

## 已知验证范围

此次实际验证了真实 QM9 的 ID 划分和程序测试。由于官方模型初始化失败，真实 DimeNet++ 前向、反向、数值续训等价性、32 案例状态钩子、GPU 吞吐、18 条轨迹及完整测试流程均尚未实测。单元测试中的小型模型只作为隔离测试夹具，不计入任何 QM9 结果。

已有项目的其他实验也使用过 QM9。本轮划分内部严格互斥，但不宣称这些分子从未被整个项目的既往探索使用过。正式结果需同时披露这一研究背景。

## 实现来源

- [作者配置](https://github.com/gasteigerjo/dimenet/blob/master/config_pp.yaml)
- [PyG 2.6.1 DimeNet++ 源码](https://pytorch-geometric.readthedocs.io/en/2.6.1/_modules/torch_geometric/nn/models/dimenet.html)
- [PyG QM9 目标与单位](https://pytorch-geometric.readthedocs.io/en/2.6.1/generated/torch_geometric.datasets.QM9.html)

作者配置中 LUMO 对应零输出初始化。本文档只说明实现来源；25 meV、.25 meV、2% 以及实验分区和编辑预算是用户协议中的研究选择，不是论文保证。

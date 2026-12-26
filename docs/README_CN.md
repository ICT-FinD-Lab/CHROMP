# CHROMP

*基于图着色与受限合并的图重构防御*

[English](../README.md) · [离线复算](#离线复算) · [运行训练](#快速开始) · [实验设置](experiments.md) · [来源与授权](../NOTICE.md)

**CHROMP** 用于防御根据节点嵌入相似度推断图中连边的攻击。
它先用图着色形成初始分组，使每组的节点彼此不相邻，再在组大小和组内连边的约束下逐步合并分组。
同一组内的节点共享一个高斯噪声向量。

## 离线复算

在仓库根目录执行下面三行。只需要 Python 3.11 或更高版本，无须安装训练依赖、下载图数据或使用显卡。

```bash
python scripts/verify_data.py
python scripts/paper_results.py
python scripts/diagnostic_results.py --output runs/diagnostics
```

第一行核对文件校验值，第二行复算两套主表和两批自适应攻击，第三行从现有实验记录生成消融表和绘图数据。输出目录必须是新目录，避免覆盖已有结果。

| 要核对的内容 | 单独运行时的参数 | 复算依据 |
|---|---|---|
| 补充表 S-VI、图 S2 | `--study stopping` | 13 种停止规则只在 118 个可行位置上比较。完整曲线另用 278 个位置，包含放开约束后的延长段 |
| 表 V、补充表 S-III、图 5 和图 6 | `--study development` | 固定嵌入下的分组对照、随机合并、参数敏感性与结构差异 |
| 图 8、图 9 和补充图 S1 的新增曲线 | `--study gap` | 分开统计分类前加噪、聚合时加噪和替代分类器，分别使用各自的种子 |
| 图 7 的新增曲线 | `--study tradeoff` | 1,005 条记录对应 201 个五次运行均值，使用未经翻转的攻击 AUC |
| 表 VI 和补充表 S-XI | `--study timing` | 着色后计时、节点顺序稳定性、包含着色的完整计时 |
| 图 4 和补充图 S3 | `--study merge` | 同一种子下合并前后的差值及其样本标准差 |

例如，`python scripts/diagnostic_results.py --study stopping` 会直接显示停止策略表。绘图只需在单独的环境里安装 Matplotlib，不用安装训练库。

```bash
python -m pip install "matplotlib>=3.7"
python scripts/diagnostic_results.py --plots --output runs/figures
```

[图表与数据索引](../results/diagnostics/README.md)列出了文件、单位和统计方式。图 7 和补充图 S1 仅提供这次新增的测量结果，未重新发布会议版的历史对照曲线。复算使用归档记录，不会重新训练模型。

## 快速开始

### 安装依赖

以下配置用于复现论文训练环境和运行完整测试。部分旧版依赖已有安全告警。安装前请核对版本，使用隔离环境，只加载来源可信的数据和模型。只核对数字或画图时，使用上面的[离线复算](#离线复算)命令即可。

使用 Python 3.11。克隆后在仓库根目录执行以下命令。

```bash
git clone https://github.com/ICT-FinD-Lab/CHROMP.git
cd CHROMP
python -m venv .venv
source .venv/bin/activate
```

Windows PowerShell 下使用 `.\.venv\Scripts\Activate.ps1` 激活环境。

在 CPU 上试运行或跑测试时，安装以下依赖：

```bash
python -m pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install --only-binary=torch-scatter,torch-sparse -r requirements.txt -f https://data.pyg.org/whl/torch-2.5.1+cpu.html
```

在 CUDA 12.4 上跑正式实验时，在新环境中安装对应的依赖：

```bash
python -m pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cu124
python -m pip install --only-binary=torch-scatter,torch-sparse -r requirements.txt -f https://data.pyg.org/whl/torch-2.5.1+cu124.html
```

### CPU 试跑

先检查仓库提供的数据文件，再用 Cora 在 CPU 上训练和评估两轮。

```bash
python scripts/verify_data.py
python main.py --dataset cora --method CHROMP --device cpu --smoke
```

## 复现实验

### 直接复算论文结果

如果要保存完整精度的主表及配对实验结果，请指定尚未使用的输出文件名。

```bash
python scripts/paper_results.py --output results/my_comparisons.json
```

| 复算范围 | 单独选择时的参数 | 核对数字 |
| --- | --- | --- |
| 正文表 III、表 IV 和图 4 | `--study uniform` | 相对 GRASP，八图攻击可分性平均下降 8.53 个百分点，ogbn-arxiv 下降 12.28 个百分点 |
| 补充材料原配置及图 S3 | `--study original` | 对应降幅为 8.02、11.29 个百分点 |
| 表 VII 和表 S-IV | `--study adaptive` | 320 次运行，白化后从完全共享改为半共享，攻击 AUC 下降 25.15 个百分点 |
| 表 S-V | `--study replication` | 另行训练 400 次，含独立噪声对照，对应降幅为 24.61 个百分点 |

差值均在四舍五入前计算。两批自适应攻击各自汇总。主表与原配置共用 390 条记录，两套分组对照共用 240 条。

### Cora

```bash
python main.py --dataset cora --backbone gcn --method USP --sigma 1.0 --seed 0 --device 0
python main.py --dataset cora --backbone gcn --method GRASP --sigma 1.0 --seed 0 --device 0
python main.py --dataset cora --backbone gcn --method CHROMP --sigma 1.0 --seed 0 --device 0
```

同样的命令支持 `citeseer`、`pubmed`、`amazon-computer`、`amazon-photo`、`coauthor-cs`、
`coauthor-physics` 和 `wikics`。使用 GAT 时，改为 `--backbone gat`。
数据默认下载到 `data/`，已有数据可通过 `--data-dir PATH` 指定。

### ogbn-arxiv

仓库已提供合并前后的分组。第三条命令使用首次合并前的 33 组。

```bash
python main.py --dataset ogbn-arxiv --backbone gcn --method GRASP --sigma 1.0 --seed 0 --device 0
python main.py --dataset ogbn-arxiv --backbone gcn --method CHROMP --sigma 1.0 --seed 0 --device 0
python main.py --dataset ogbn-arxiv --backbone gcn --method CHROMP --variant initial --sigma 1.0 --seed 0 --device 0
```

### 主表复现

主实验默认在每一层做层归一化，仅对最后一层的嵌入加噪声。`--profile original` 可切回各图原有的归一化设置。
两批自适应攻击自动使用原配置。主实验使用种子 0–4，噪声标准差为 0.5、1.0、1.5、2.0。
无噪声基线使用 `--method CLEAN --sigma 0`。
详细设置见[实验说明](experiments.md)。

第一条命令生成主实验的运行清单，第二条命令汇总仓库中已有的实验结果。

```bash
python scripts/make_main_grid.py --output main_grid.csv
python summarize.py --input results/main_table_per_seed.csv --output results/reference_summary.csv
```

每次训练的日志、模型和指标默认保存在 `runs/`。新旧配置分别指定不同的输出目录，按配置汇总。默认目录使用
`--input runs --output results/my_summary.csv`。主实验和对照实验的记录见[参考结果](../results/README.md)。

用 `python scripts/make_main_grid.py --replication --output runs/replication_grid.csv` 列出表 S-V 的 400 条命令，不会自动启动训练。详见[分组对照](experiments.md#grouping-controls)、[分组耗时和稳定性](experiments.md#partition-runtime-and-stability)与[自适应攻击实验](experiments.md#adaptive-evaluations)。

## 仓库结构

| 路径 | 用途 |
| --- | --- |
| [`main.py`](../main.py)、[`train.py`](../train.py) | 实验入口与训练 |
| [`coloring/`](../coloring/)、[`model.py`](../model.py) | 构建 CHROMP 分组并对节点嵌入加噪 |
| [`configs/`](../configs/)、[`assets/`](../assets/) | 实验配置、预计算分组和数据划分 |
| [`scripts/`](../scripts/)、[`tests/`](../tests/) | 实验命令、输入校验和测试 |
| [`results/`](../results/)、[`summarize.py`](../summarize.py) | 逐种子参考结果与汇总工具 |

各模块及运行产物见[代码说明](code.md)。

## 引用

原 GRASP 论文的 BibTeX 见[英文说明](../README.md#grasp-citation)。

## 致谢

CHROMP 基于 [GRASP（Guo 等，KDD 2025）](https://doi.org/10.1145/3711896.3736992)
及其[原始实现](https://github.com/ZhiyuZone/GRASP)。本项目使用
[PyTorch](https://pytorch.org/)、[PyTorch Geometric](https://pyg.org/)、
[OGB](https://ogb.stanford.edu/) 和 [NetworkX](https://networkx.org/)。
训练日志和部分数据处理代码改编自 [OGB 仓库](https://github.com/snap-stanford/ogb)。项目目前没有统一的开源许可证，复用前请查阅[来源与授权范围](../NOTICE.md)。

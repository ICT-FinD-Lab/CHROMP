# CHROMP

*基于图着色与受限合并的图重构防御*

[English](../README.md) · [训练模型](#训练模型) · [其他实验](#其他实验) · [核对论文结果](#核对论文结果) · [来源与授权](../NOTICE.md)

CHROMP 先用图着色把不相邻的节点分到同一组，再根据组大小和边冲突限制合并。
同一组的节点共享一份高斯噪声，降低别人通过节点嵌入的相似度推断图中连边的能力。

训练需要的代码、配置、节点分组和数据划分都在仓库中。
[参考结果包](https://github.com/ICT-FinD-Lab/CHROMP/releases/download/v1.0.0/CHROMP-reference-v1.zip)单独提供，只有核对论文数字时才需要下载。

## 训练模型

以下命令均在仓库根目录执行，使用 Python 3.11。训练环境固定了部分旧版依赖，
其中一些版本已有安全公告。请核对[依赖清单](../requirements.txt)，在独立环境中安装，只加载可信的数据集和模型。
只想[核对论文结果](#核对论文结果)可以跳过安装。

```bash
git clone https://github.com/ICT-FinD-Lab/CHROMP.git
cd CHROMP
python -m venv .venv
source .venv/bin/activate
```

如果使用 Windows PowerShell，最后一行换成 `.\.venv\Scripts\Activate.ps1`。

在处理器上训练或运行测试，执行下列命令。

```bash
python -m pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install --only-binary=torch-scatter,torch-sparse -r requirements.txt -f https://data.pyg.org/whl/torch-2.5.1+cpu.html
```

使用 CUDA 12.4 的显卡训练时，在新环境中安装对应版本。

```bash
python -m pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cu124
python -m pip install --only-binary=torch-scatter,torch-sparse -r requirements.txt -f https://data.pyg.org/whl/torch-2.5.1+cu124.html
```

先校验输入，再用 Cora 训练两轮，检查训练、选取模型和评估能否完成。首次运行会把数据集下载到 `data/`。
已有数据可用 `--data-dir 路径` 指定。

```bash
python scripts/verify_data.py
python main.py --dataset cora --method CHROMP --device cpu --smoke
```

正式训练示例使用 0 号显卡。默认每层都采用层归一化，补充材料中的原始设置用 `--profile original`。
以下两次训练只演示如何比较一个随机种子，完整主表需要运行[实验清单](experiments.md#grouping-controls)中的全部组合。

```bash
python main.py --dataset cora --backbone gcn --method CHROMP --sigma 1 --seed 0 --device 0 --output runs/uniform
python main.py --dataset cora --backbone gcn --method GRASP --sigma 1 --seed 0 --device 0 --output runs/uniform
python summarize.py --input runs/uniform --output runs/summary.csv
```

## 其他实验

下面四个命令会实际运行对应实验。加 `--dry-run` 只列任务，加 `--smoke` 用合成小图检查程序。
指定 `--device 0` 可以用显卡训练，计时实验固定使用处理器。
中断后用原命令加 `--resume`，程序会校验已有结果并继续未完成的部分。

| 实验 | 命令 |
| --- | --- |
| 固定嵌入下的停止策略、完整合并轨迹、随机合并与参数敏感性 | `python -m experiments fixed` |
| 图着色、分组合并耗时和节点顺序稳定性 | `python -m experiments timing` |
| GAP 加噪位置选择、配对比较和补充图 S1 的分类方法 | `python -m experiments gap` |
| 图 7 中 CHROMP 的不同噪声强度 | `python -m experiments tradeoff` |

完整运行 `fixed` 后，用以下命令汇总自己的停止策略实验。其他实验的参数和汇总命令见[实验说明](studies.md)。
主表与自适应攻击实验见[训练设置](experiments.md)。

```bash
python scripts/diagnostic_results.py --study stopping --inputs runs/fixed --output runs/my_stopping
```

`--inputs` 和主表汇总中的 `--runs` 都只读取指定目录。缺少实验时程序会报错。
即使种子相同，处理器和显卡生成的噪声也可能不同，新训练的结果还会受到软件版本和硬件的影响。

## 核对论文结果

下面的命令只需要 Python 标准库，无需下载图数据或训练模型。
第一条下载并核验参考结果包，已有压缩包可改用 `python scripts/fetch_results.py --archive CHROMP-reference-v1.zip`。
完成后，后续步骤均可离线运行。请给每次导出指定新的文件或目录。

```bash
python scripts/fetch_results.py
python scripts/verify_data.py --reference
python scripts/paper_results.py --output runs/comparisons.json
python scripts/diagnostic_results.py --output runs/diagnostics
```

与 GRASP 相比，全层归一化时 CHROMP 在八个常规图和 ogbn-arxiv 上的平均攻击可分性分别下降
8.53 和 12.28 个百分点。原始归一化设置下分别下降 8.02 和 11.29 个百分点。
两套设置共享部分实验记录，详见[参考结果说明](reference.md)。

如需导出九张矢量图，另装 Matplotlib 并加上 `--plots`。

```bash
python -m pip install "matplotlib>=3.7"
python scripts/diagnostic_results.py --plots --output runs/figures
```

[图表索引](diagnostics.md)列出了每份文件对应的图表和单位。图 7 和补充图 S1 只导出本次新增的 CHROMP 曲线，
历史对照曲线见 [GRASP 原论文](https://doi.org/10.1145/3711896.3736992)。

## 引用

原 GRASP 论文的 BibTeX 见[英文说明](../README.md#grasp-citation)。

## 致谢

CHROMP 基于 [GRASP（Guo 等，KDD 2025）](https://doi.org/10.1145/3711896.3736992)
及其[原始实现](https://github.com/ZhiyuZone/GRASP)。本项目使用
[PyTorch](https://pytorch.org/)、[PyTorch Geometric](https://pyg.org/)、
[OGB](https://ogb.stanford.edu/) 和 [NetworkX](https://networkx.org/)。
训练日志和部分数据处理代码改编自 [OGB 仓库](https://github.com/snap-stanford/ogb)。项目目前没有统一的开源许可证，复用前请查阅[来源与授权范围](../NOTICE.md)。

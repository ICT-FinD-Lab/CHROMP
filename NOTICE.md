# Attribution and reuse

This repository provides the CHROMP research implementation, experiment
settings and partitions. Reference measurements are available separately. No
repository-wide license is offered for this version. Please contact the
[maintainers](https://github.com/ICT-FinD-Lab/CHROMP/issues) to confirm
permission for reuse, modification, redistribution or commercial use where
permission is needed. Please keep private data out of public issues.

## Sources

- CHROMP builds on [GRASP](https://doi.org/10.1145/3711896.3736992)
  by Guo, Liu, Ao and He (KDD 2025) and the
  [GRASP implementation](https://github.com/ZhiyuZone/GRASP).
  The [citation](README.md#grasp-citation) identifies the conference work.
- The CHROMP experiments contribute grouping and merging routines,
  evaluation code, experiment settings and measured results. The
  [reference tables](docs/reference.md) and
  [diagnostic index](docs/diagnostics.md) document which
  observations are included. Historical comparison curves in Figs. 7
  and S1 and the original paper's illustrations are not redistributed here.
- The matched comparisons and readout experiments in `experiments/gap.py`
  and `experiments/readouts.py` follow [GAP](https://arxiv.org/abs/2203.00949)
  and its [reference implementation](https://github.com/sisaman/GAP/tree/926e3754b3248b994b7c77ec3842727e6d347410).
  The CHROMP implementation uses full-batch training and evaluates alternative
  noise placements and classifiers. The upstream code is distributed under
  [CC0](https://github.com/sisaman/GAP/blob/926e3754b3248b994b7c77ec3842727e6d347410/LICENSE).
- Parts of `dataset.py`, `data_utils.py` and `logger.py` adapt code from
  [Open Graph Benchmark](https://github.com/snap-stanford/ogb).
  The [OGB notice](third_party/OGB.txt) applies to that material only.
- Third-party libraries and benchmark datasets retain their own terms.
  The repository includes [partition and split indices](assets/README.md).
  Graph datasets are obtained separately from their providers.

## 来源与授权范围

本仓库提供 CHROMP 的实现、配置和分组，实验记录通过[参考结果包](docs/reference.md)单独提供。当前版本未设置覆盖整个仓库的开源许可证。
如需确认修改、再发布或商业使用等权限，请联系[仓库维护者](https://github.com/ICT-FinD-Lab/CHROMP/issues)。请勿在公开讨论中上传私有数据。

原 GRASP 工作、第三方代码和数据集分别保留各自的权利和使用条件。[OGB 声明](third_party/OGB.txt)仅适用于相应的第三方代码。

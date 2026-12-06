
# AT-UKANet 中文使用说明

[English](README.md) · [下载权重](https://github.com/zjj30/AT-UKANet/releases/tag/public-repro-r3-20261206) · [公开结果与复现材料](reproducibility/README.md) · [数据准备](docs/DATA.md)

## 快速使用

1. 使用 Python 3.11，为当前设备安装 [PyTorch](https://pytorch.org/get-started/locally/)，然后运行 `python -m pip install -r requirements-inference.txt`。
2. [下载当前权重 ZIP](https://github.com/zjj30/AT-UKANet/releases/download/public-repro-r3-20261206/AT-UKANet_public6_fold0_weights_20261206.zip)，解压到仓库根目录。权重路径为 `weights/<dataset>/fold0.pth`。
3. 核对权重并生成分割掩膜。

```bash
python verify_release.py --weights
python predict.py --dataset busi --image /path/to/image.png --output outputs/prediction.png --device cpu
```

支持 BUSI、CVC-ClinicDB、GlaS、BUSI-WHU、BUS-BRA 和 TN3K。数据集参数依次为 `busi`、`cvc`、`glas`、`busi_whu`、`bus_bra`、`tn3k`。

**六个权重均为对应数据集的固定外测 fold 0，供使用和演示。不能凭这六个权重复现五折均值和标准差。** BUS-BRA 已更新为三修的 seed 1、fold 0，其余五个数据集仍用 seed 0、fold 0。

## 核对结果

```bash
python evaluate.py --dataset bus_bra --data-root /path/to/datasets --output outputs/bus_bra_fold0 --device cuda:0 --verify-input-hashes
python recompute_results.py --output outputs/recomputed
```

第一条命令按[数据准备说明](docs/DATA.md)评估已发布权重对应的单折，第二条命令用 NumPy 从归档记录汇总公开数据集五折结果。论文三修涉及的公开结果、实验日志、哈希和图件检查点索引集中在 [reproducibility/](reproducibility/README.md)。旧 seed 0 权重及原始数据快照见[旧版 Release](https://github.com/zjj30/AT-UKANet/releases/tag/public-repro-fold0-20261130)。

# AT-UKANet 公共数据复现包

[Release与下载](https://github.com/zjj30/AT-UKANet/releases/tag/public-repro-fold0-20261130) · [六份fold0权重ZIP](https://github.com/zjj30/AT-UKANet/releases/download/public-repro-fold0-20261130/AT-UKANet_public6_fold0_weights_20261130.zip)

**不能凭这六个权重复现五折均值和标准差。**

本包按论文最终 `S_STATIC` 架构整理：编码器第2、3阶段及第一个解码块使用 ATConv，静态分支与带零初始化门的动态分支结合，PCSA 关闭。

**本次只提供六个公共数据集固定 `fold0` 的原始最佳检查点，供使用和演示。这六个文件不能复现五折均值和标准差。** 每个数据集均固定选 fold0，没有按外层测试成绩挑选折。

两种验证范围需要区分：

- `records/` 包含六个公共数据集的140折历史记录、29,452条逐图结果，可以离线重新汇总既有五折指标。
- `weights/` 仅含自己模型在六个公共数据集的 fold0，可重新推理这六个外测折；其余折和基线的权重没有在本次提供。

先将权重附件解压到仓库根目录，再运行：

```bash
python verify_release.py --weights
python recompute_results.py --output outputs/recomputed
python predict.py --dataset busi --image /path/to/image.png --output outputs/prediction.png --device cpu
python evaluate.py --dataset busi --data-root /path/to/input_root --output outputs/busi_fold0 --device cuda:0 --batch-size 8 --verify-input-hashes
```

环境安装、训练、目录和指标说明见 [英文 README](README.md)、[数据说明](docs/DATA.md)、[已知差异](docs/KNOWN_DIFFERENCES.md)。输入保持原实验的 OpenCV BGR 通道顺序，线性缩放到256×256后除以255，不转换为RGB或加入ImageNet标准化。标注用最近邻缩放，并保留原 Dataset 的二值化规则。

权重清单包含数据集、训练种子、原始检查点SHA256、所选epoch和对应fold0指标。最佳epoch由内层验证IoU决定。每个权重均保持原始文件字节，不通过重新保存或量化改变它。

已知问题如实保留：四组旧 U-KAN 数值没有找到匹配来源；十一月补跑另列；Dice SD 与表注口径不一致；已找到的训练与profiling记录为RTX5090而稿中写RTX4090。这里不把未解决问题标成“全部验证通过”。

不包含原始医学影像、参考掩膜、私有BUSI-HF的样本/划分/权重、服务器IP、SSH配置或内部通信。公共数据请从原提供者获取，并按清单核对本地版本；原始提供者版本与本地处理版不一定字节相同。

现有GitHub仓库未指定全项目许可证。本次按作者“沿用已有许可证（若有）”的要求保留该状态，不代为新增授权。U-KAN、efficient-kan及Rolling-Unet的相关MIT声明已保留，详见LICENSE_STATUS.txt和THIRD_PARTY_NOTICES.md。

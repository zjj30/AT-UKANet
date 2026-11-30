# Third-party sources and licensing status

- U-KAN: https://github.com/CUHK-AIM-Group/U-KAN . The AT-UKANet backbone derives from U-KAN. The MIT notice in upstream `Seg_UKAN/LICENSE` is preserved in `licenses/U-KAN-Seg-MIT.txt`.
- efficient-kan: https://github.com/Blealtan/efficient-kan . `nets/kan.py` follows its KANLinear implementation. The upstream MIT notice is included in `licenses/efficient-kan-MIT.txt` when available.
- Rolling-Unet: the pinned adapter/source is retained for optional baseline training; original MIT license and origin commit are in `third_party/Rolling-Unet/`.
- Dependencies such as PyTorch, OpenCV, Albumentations and timm retain their respective licenses and are installed separately.

The current owner's project-wide license is unspecified; see LICENSE_STATUS.txt. No additional license for the weights has been selected by this preparation step.

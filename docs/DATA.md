# Public dataset layout and evaluation rules

No source images, annotations or private-dataset identifiers are distributed. Obtain each dataset through its original provider and respect its terms. This snapshot records the **local evaluated release**, not a claim that every provider download is byte-identical or automatically convertible to it.

`--data-root` refers to a directory containing the following relative paths. Masks live under the class subfolder `0/`, as required by the archived Dataset implementation.

| CLI dataset | Images | Image directory | Mask directory | Image suffix | Mask naming |
| --- | ---: | --- | --- | --- | --- |
| busi | 647 | busi/images | busi/masks/0 | .png | `<id>_mask.png` |
| cvc | 612 | cvc/images | cvc/masks/0 | .png | `<id>.png` |
| glas | 165 | glas/images | glas/masks/0 | .png | `<id>.png` |
| busi_whu | 927 | busi_whu/images | busi_whu/masks/0 | .bmp | `<id>_anno.bmp` |
| bus_bra | 1875 | bus_bra/images | bus_bra/masks/0 | .png | `mask_<id without bus_ prefix>.png` |
| tn3k | 3493 | TN3K/TN3K/images | TN3K/TN3K/masks/0 | .jpg | `<id>.jpg` |

Each `protocols/<dataset>/dataset_manifest.csv` contains sample IDs, relative image/mask paths and their original SHA256. Only absolute directory prefixes were replaced; IDs and file hashes were preserved. Its public SHA256 is reflected in `protocol.json`; the original manifest SHA256 is retained separately. Split CSVs are unchanged. Missing matching local-release data is a reproducibility limitation; do not substitute a newly generated split and label it the original protocol.

## Data-specific limits

- BUSI uses 647 lesion images (437 benign + 210 malignant), excluding the 133 normal images. Only the primary mask is used; additional `mask_N` annotations are not merged. This preserves the archived supervision and is a limitation for multi-lesion cases.
- GlaS uses the local 165-image PNG release. Instance IDs collapse to a foreground/background target under the original Dataset rule. These scores are semantic binary Dice, not objectwise gland DSC. Original TIFF files may need an explicitly documented conversion; this package does not invent the missing upstream conversion history.
- BUSI-WHU uses the local 927-pair release. The count is not silently replaced by a different published release size.
- TN3K uses the local harmonized 3493-pair release and the supplied nested partitions. Do not mix these scores with an official split or another preprocessing protocol without labeling that change.
- Byte-identical images are kept within one role in each fold. Image-level grouping does not establish patient- or center-disjoint validation.

## Exact evaluation processing

Image: `cv2.imread` in BGR; `INTER_LINEAR` resize to256×256; float32 /255; channel-first tensor. Mask: grayscale; nearest-neighbor resize; float32 /255; if the resized mask maximum is below1, positive values are set to1; reference is then `>0.5`. The unusual conditional rule is retained for compatibility.

For each image, prediction is sigmoid(logit)>0.5 and eps=1e-7:

```
IoU  = (TP + eps) / (TP + FP + FN + eps)
Dice = (2*TP + eps) / (2*TP + FP + FN + eps)
```

Images are averaged within a fold, then the five fold means are averaged with equal fold weight. This is not pooled-pixel Dice. Both fold-SD definitions are reported by the reaggregation script.

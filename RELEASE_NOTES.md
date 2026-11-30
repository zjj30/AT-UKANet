# Public-data fold0 demonstration release — 2026-11-30

- Six unchanged AT-UKANet S_STATIC checkpoints, fixed fold0 on six public datasets.
- Portable inference/evaluation entry points with strict checkpoint SHA256 and state-dictionary checks.
- Public-data protocols and140 archived folds, with29,452 per-image metric records.
- Offline count/metric verification and explicit sample/population fold SD summaries.
- Known paper-value/source/hardware differences retained in the provenance documentation.
- No raw medical images, reference masks, private-dataset samples or credentials.

**These six checkpoints are for use and demonstration; they cannot reproduce five-fold means or standard deviations.** They are not a five-fold ensemble and not selected using outer-test scores.

Source files and weight assets are supplied separately. The weight ZIP expands to a `weights/` folder intended for extraction into the source repository root. The matching code and records are fixed by tag `public-repro-fold0-20261130`.

Licensing follows the existing repository's current unspecified project-wide status. Applicable upstream MIT copyright notices are included. See LICENSE_STATUS.txt.

**不能凭这六个权重复现五折均值和标准差。** 六份权重固定为各公共数据集的fold0，供使用和演示，不是五折集成。

# Knowledge Distillation on MNIST

Hinton, Vinyals, and Dean, [*Distilling the Knowledge in a Neural Network*](https://arxiv.org/abs/1503.02531) の主要アイデアをPyTorchで実装したものです。

1回の実行で、次の3モデルを学習・比較します。

1. 大きな教師モデル（MLP、隠れ層 `1200, 1200`）
2. 正解ラベルだけで学習する小さな生徒モデル（`300, 300`）
3. 正解ラベルと教師のsoft targetsで学習する、同じ構造・初期値の生徒モデル

`torchvision`は不要です。MNISTのダウンロードとIDXファイルの読み込みもスクリプトに含まれています。
論文の設定にならい、教師の学習時だけ画像を上下左右へ最大2ピクセル平行移動して汎化能力を高め、その知識を元画像上のsoft targetsを通して生徒へ渡します。

## 実行

```bash
python3 knowledge_distillation.py
```

CPUでまず動作を確認する場合は、データとepoch数を減らせます。

```bash
python3 knowledge_distillation.py \
  --device cpu \
  --limit-train 2048 \
  --limit-test 512 \
  --teacher-epochs 1 \
  --student-epochs 1
```

主な調整項目は次のとおりです。

```bash
python3 knowledge_distillation.py \
  --temperature 4.0 \
  --alpha 0.9 \
  --teacher-epochs 10 \
  --student-epochs 10 \
  --batch-size 256
```

- `--temperature`: softmaxを滑らかにする温度 `T`
- `--alpha`: 全損失に占めるsoft-target損失の重み
- `--device`: `auto`、`cpu`、`cuda`、`mps`から選択
- `--teacher-hidden` / `--student-hidden`: `1200,1200` のように指定
- `--teacher-shift`: 教師の学習画像を平行移動する最大ピクセル数（既定値 `2`）

結果は `artifacts/results.json`、学習済み重みは `artifacts/*.pt` に保存されます。

## 蒸留損失

実装の中心は `distillation_loss` です。

```python
student_log_probs = F.log_softmax(student_logits / T, dim=1)
teacher_probs = F.softmax(teacher_logits / T, dim=1)

soft_loss = F.kl_div(
    student_log_probs,
    teacher_probs,
    reduction="batchmean",
) * (T ** 2)

hard_loss = F.cross_entropy(student_logits, labels)
loss = alpha * soft_loss + (1 - alpha) * hard_loss
```

`T ** 2` は、温度を変更してもsoft-target側の勾配スケールが大きく変わらないようにする、論文で説明されている補正です。

## テスト

```bash
python3 -m unittest -v
```

これは論文の主要手法を理解・実験するための再実装です。論文のMNIST実験にある画像の平行移動、weight constraint、細かな学習設定までは完全再現していないため、論文掲載値との完全一致を目的にはしていません。

## 発展研究：Dark Invariance

`research/` には「平行移動を学んだ教師の頑健性が、拡張画像を見ない生徒へsoft targetsだけで移るか」を検証する5 seedの対照実験があります。

```bash
python3 -m research.experiment --quick  # パイプライン確認
python3 -m research.experiment --device cpu  # 完全な研究実験
```

研究設計、結果、統計検定、限界は [`research/REPORT.md`](research/REPORT.md) を参照してください。

日本語・英語のLaTeX論文は次のコマンドで生成できます。

```bash
make papers
```

完成PDFは `output/pdf/dark_invariance_ja.pdf` と `output/pdf/dark_invariance_en.pdf` に出力されます。著者名は **Naoki Takata** です。

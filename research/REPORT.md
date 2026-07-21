# Dark Invariance

## 知識蒸留は、拡張例を見ない生徒へ平行移動頑健性を転写できるか

### 要旨

本研究は、データ拡張によって教師が獲得した平行移動への頑健性が、拡張画像を一度も入力されない小型生徒へ出力分布だけを通じて転写されるかを検証した。MNISTを層化して50,000件の学習、10,000件の検証、公式10,000件のテストに分け、通常教師と最大2ピクセルのランダム平行移動で学習した教師を用意した。生徒について、clean画像＋hard labels、shift画像＋hard labels、clean画像＋通常教師の蒸留、clean画像＋shift教師の蒸留、という4条件を5つの乱数seedで比較した。

主評価である8方向の固定2ピクセル平行移動に対する平均精度は、通常生徒の **66.92%** からshift教師による蒸留で **78.97%** へ上昇した。対応差は **+12.06 percentage points**（95% CI: +10.08〜+14.04、片側exact paired sign-flip test: `p=0.03125`）で、全5 seedにおいて同じ方向だった。探索的分析では8方向すべてで正の改善があり、最悪方向の精度も **+18.31 points** 上昇した。一方、clean精度には **−0.26 points** の小さな低下があり、直接データ拡張した生徒の95.00%には及ばなかった。したがって、soft targetsは教師の平行移動頑健性を明確に転写するが、その転写は部分的であり、利用可能なら直接データ拡張の代替にはならない。

![条件別のclean精度とshifted精度](results/accuracy_comparison.png)

## 1. 背景

[Hinton, Vinyals, and Dean (2015)](https://arxiv.org/abs/1503.02531) は、教師のクラス確率が正解以外のクラス間関係を伝えられることを示し、MNISTでは平行移動で学んだ汎化能力が、平行移動を含まないtransfer setからも生徒へ移ると報告した。ただし、その記述はclean testの誤分類数を中心としたもので、平行移動されたtest画像上の頑健性を独立に測った対照実験ではない。

後続研究は、蒸留が常に単純な「教師の複製」として働くわけではないことを示している。[Cho and Hariharan (2019)](https://openaccess.thecvf.com/content_ICCV_2019/html/Cho_On_the_Efficacy_of_Knowledge_Distillation_ICCV_2019_paper.html) は教師と生徒の容量差が転写を難しくし得ると報告し、[Stanton et al. (2021)](https://proceedings.neurips.cc/paper/2021/hash/376c6b9ff3bedbbea56751a84fffc10c-Abstract.html) は教師への忠実度と生徒の汎化性能が必ずしも一致しないことを示した。また、[Fu et al. (2020)](https://arxiv.org/abs/2004.08861) は教師と生徒に異なる役割のデータ拡張を与える観点を提示している。

そこで本研究は、一般的なclean精度ではなく、教師がデータ拡張で獲得した特定能力——平行移動への頑健性——を直接測る。

## 2. 研究質問と仮説

研究質問は次のとおりである。

> 最大2ピクセルのランダム平行移動で学習した教師は、clean画像だけで蒸留される小型生徒へ、平行移動頑健性を転写できるか。

主たる方向仮説は、`kd_shift` の8方向平均shifted精度が `hard_clean` より高い、である。`kd_plain` は蒸留という正則化一般の効果と、shift教師固有の知識を分離する対照群である。`hard_shift` は生徒自身に拡張画像を与えられる場合の正の対照群である。主仮説と主評価は集計結果の記述前にコード上で固定したが、外部事前登録は行っていない。

## 3. 方法

### 3.1 データと分割

- MNIST train 60,000件を、ラベル比率を保ってtrain 50,000件とvalidation 10,000件に固定分割した。
- 公式test 10,000件は、validationによるepoch選択後に評価した。
- 主評価用に、各test画像を `dy, dx ∈ {-2, 0, +2}` の組合せのうち中心を除く8方向へ固定移動した。
- 移動後の余白は、MNIST正規化前の画素値0に対応する値で埋め、wrap-aroundを禁止した。

### 3.2 モデル

| 役割 | 構造 | パラメータ数 |
|---|---|---:|
| 教師 | MLP 784–1200–1200–10、ReLU、dropout 0.5 | 2,395,210 |
| 生徒 | MLP 784–64–64–10、ReLU | 55,050 |

生徒は教師の **2.30%** のパラメータ数である。各seed内では4条件の生徒を同じ初期重みから開始した。

### 3.3 条件

| 条件 | 生徒が見る入力 | 教師 | 目的関数 |
|---|---|---|---|
| `hard_clean` | cleanのみ | なし | hard-label CE |
| `hard_shift` | ランダムshift | なし | hard-label CE |
| `kd_plain` | cleanのみ | clean学習教師 | KD + hard-label CE |
| `kd_shift` | **cleanのみ** | shift学習教師 | KD + hard-label CE |

蒸留は温度 `T=4`、soft-target損失の重み `α=0.9` とした。

\[
L = \alpha T^2\,\mathrm{KL}\left(p_T^{(T)} \parallel p_S^{(T)}\right)
  + (1-\alpha)\,\mathrm{CE}(y,p_S)
\]

Adam、学習率 `0.001`、batch size 256、最大10 epochを全条件で共通にした。testへの適合を避けるため、各モデルはclean validation精度が最高のepochへ復元してからtest評価した。

### 3.4 評価と推測統計

主評価は8方向のshifted test精度の平均である。副評価はclean精度、8方向中の最低精度、shift教師との予測一致率、shift教師から生徒へのKL divergenceとした。5 seedの対応差について、正方向を仮説とするexact sign-flip randomization testを用いた。平均差の95% CIはseed間の対応差に対するt区間である。方向別、最悪方向、cardinal–diagonal分解、転写率は探索的分析であり、多重性調整済みの個別検定としては扱わない。

## 4. 結果

### 4.1 教師は平行移動頑健性を獲得した

| 教師 | Clean accuracy | Mean shifted | Worst shift |
|---|---:|---:|---:|
| Plain teacher | 98.10 ± 0.06% | 74.38 ± 0.29% | 52.67 ± 1.79% |
| Shift teacher | 98.16 ± 0.25% | **97.20 ± 0.13%** | **96.46 ± 0.13%** |

両教師のclean精度はほぼ同じだが、shift教師だけが高い平行移動頑健性を持つ。seed対応の教師差は **+22.82 points**（95% CI: +22.44〜+23.20）である。このため、生徒差を単なる教師のclean精度差では説明しにくい。

### 4.2 主結果：頑健性は拡張例なしでも部分的に転写された

| 生徒条件 | Clean | Mean shifted | Worst shift | KL to shift teacher |
|---|---:|---:|---:|---:|
| `hard_clean` | **97.14 ± 0.06%** | 66.92 ± 0.56% | 45.72 ± 2.53% | 0.1018 ± 0.0107 |
| `hard_shift` | 97.00 ± 0.11% | **95.00 ± 0.29%** | **93.41 ± 0.51%** | 0.0689 ± 0.0057 |
| `kd_plain` | 96.82 ± 0.16% | 66.05 ± 0.46% | 45.02 ± 1.88% | 0.1276 ± 0.0184 |
| `kd_shift` | 96.87 ± 0.20% | **78.97 ± 1.27%** | **64.03 ± 1.93%** | **0.0386 ± 0.0010** |

`kd_shift − hard_clean` のmean shifted対応差は、seed順に `+14.67, +11.91, +10.31, +11.66, +11.73` pointsだった。平均は **+12.06 points**、95% CIは **[+10.08, +14.04]**、片側exact `p=0.03125` である。

![主評価のseed別対応比較](results/paired_primary_outcome.png)

効果を分解すると、`kd_plain − hard_clean` は **−0.86 points**（95% CI: −1.34〜−0.38）で、通常教師の蒸留は頑健性を改善しなかった。一方、教師だけを置き換える `kd_shift − kd_plain` は **+12.92 points**（95% CI: +10.83〜+15.01）だった。したがって主効果+12.06 pointsは、一般的な蒸留成分−0.86と教師固有成分+12.92の和として記述できる。

### 4.3 転写率、方向別効果、clean精度のtrade-off

直接拡張の改善 `hard_shift − hard_clean` は **+28.09 points** であり、蒸留はそのうち **42.9%** を回収した。教師側のshift-vs-plain差を基準にすると、生徒側の教師置換効果は **56.6%** を回収した。いずれも平均コントラストの比による記述的指標である。

`kd_shift` のclean精度は `hard_clean` より **−0.264 points**（95% CI: −0.487〜−0.041）低かった。cleanとmean shiftedの差で定義するrobustness dropは30.22から17.90 pointsへ縮小したが、`hard_shift` はclean精度とshifted精度の両方で `kd_shift` を上回った。

方向別では8方向すべてが改善した。cardinal 4方向は77.77%から86.99%へ **+9.21 points**、diagonal 4方向は56.06%から70.96%へ **+14.90 points** 上昇した。左上は45.90%から66.50%、右下は48.46%から66.15%である。seedごとの最悪方向精度も45.72%から64.03%へ **+18.31 points**（95% CI: +13.33〜+23.29）改善した。

![方向別の対応効果](results/directional_transfer.png)

![方向別の平行移動精度](results/translation_heatmaps.png)

### 4.4 忠実度との関係

clean test上のshift教師へのKLは、`hard_clean` の0.1018から `kd_shift` の0.0386へ **62.1%低下**した。一方、top-1一致率は97.02%から97.72%への小幅な変化に留まった。高精度分類ではtop-1一致率が飽和しやすく、確率分布全体を測るKLの方がsoft targetsの転写を捉えている。

## 5. 考察

結果は、知識蒸留がクラス類似度だけでなく、教師が入力変換に対して形成した出力関数の性質をclean入力上の確率分布へ符号化し得ることを示唆する。`kd_plain` が0.86 points低下し、同じclean入力で `kd_shift` だけが12.06 points改善したことは、「soft targetsなら何でも正則化になる」という説明に反する。全seed・全方向・最悪方向で整合する改善は、少数の容易な方向だけに平均が引かれた結果でもない。

ただし、生徒はshift画像を入力されていないため、教師の不変性を直接観察したわけではない。shift教師がclean画像に対しても安定した確率比を出し、生徒が局所的に滑らかな決定境界を近似した可能性がある。一方、拡張は教師の校正、entropy、marginも変え得るため、「不変性そのもの」と付随する出力分布変化は分離できていない。

直接拡張が依然として約16 points優れる点も重要である。出力分布は入力変換で得られる情報を圧縮して伝えるが、変換軌道そのものを提示するのと同等ではない。

## 6. 限界

1. MNISTとMLPのみの結果であり、CNNや自然画像へそのまま一般化できない。
2. 評価shiftは教師の拡張範囲内の2ピクセルであり、より大きな変換への外挿は測っていない。
3. `T=4, α=0.9`、1組の容量比に固定しており、容量差と温度の交互作用は未検証である。
4. 5 seedではexact testの最小片側p値が0.03125で、t区間の近似も不確かである。
5. 固定validation splitとtest setを共有しており、推測単位はseedである。データ分割と母集団標本の不確実性は含まない。
6. best epochはclean validationで選択したため、頑健性を直接最適化した選択ではない。これはtest leakageを避ける一方、shift条件には保守的な可能性がある。
7. 外部事前登録を行っておらず、方向別・転写率解析は探索的である。
8. 教師の校正やlogit geometryを測っていないため、転写機序は同定できない。

## 7. 結論

主仮説は本実験の範囲で支持された。**平行移動教師からの知識蒸留は、生徒に拡張画像を一枚も見せず、8方向平均shifted精度を12.06 points、最悪方向精度を18.31 points改善した。** 通常教師からの蒸留は改善せず、効果は全5 seedと8方向すべてで同じ向きだった。

ただし、転写できたのは直接拡張の利益の42.9%であり、clean精度に0.26 pointsの小さな代償があった。実務上の含意は、元データや変換パイプラインを生徒学習で利用できない場合でも蒸留は教師の頑健性の一部を運べるが、利用可能なデータ拡張を置き換える技術ではない、ということである。

## 8. 再現性

完全実験はリポジトリルートから次の1コマンドで再実行できる。

```bash
python3 -m research.experiment --device cpu
```

個別runは [`results/student_runs.csv`](results/student_runs.csv) と [`results/teacher_runs.csv`](results/teacher_runs.csv)、方向別効果は [`results/directional_effects.csv`](results/directional_effects.csv)、集計値と検定結果は [`results/summary.json`](results/summary.json) に保存されている。モデルcheckpointはGit管理外の `artifacts/research/` にキャッシュされる。

掲載結果はmacOS上のCPU、Python 3.14.4、PyTorch 2.11.0で生成した。実際の実行環境は `summary.json` の `environment` に機械可読形式でも記録している。

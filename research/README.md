# Dark Invariance Study

## Research question

**Can a teacher trained with random translations transfer translation robustness to a small student when the student is distilled only on clean images?**

Hinton et al. reported that a distilled MNIST student could inherit generalization learned from translated teacher-training images even though its transfer set contained no translations. This study turns that observation into a controlled experiment.

## Primary design

- Dataset: MNIST
- Split: stratified 50,000 train / 10,000 validation / 10,000 official test
- Teacher: MLP `1200-1200`, dropout `0.5`
- Student: MLP `64-64` (2.3% of teacher parameters)
- Five paired random seeds: `0,1,2,3,4`
- Model selection: best **clean validation accuracy** epoch
- Test evaluation: once after model selection
- Distillation: `T=4`, soft-loss weight `alpha=0.9`

Four student conditions isolate the source of robustness:

| Condition | Student inputs | Training target |
|---|---|---|
| `hard_clean` | Clean only | Hard labels |
| `hard_shift` | Randomly shifted | Hard labels |
| `kd_plain` | Clean only | Plain teacher + hard labels |
| `kd_shift` | **Clean only** | Shift-trained teacher + hard labels |

The primary outcome is the mean accuracy over eight deterministic two-pixel shifts. Clean accuracy, worst-shift accuracy, agreement with the shift-trained teacher, and teacher-to-student KL divergence are secondary outcomes.

The directional hypothesis is tested with an exact paired sign-flip randomization test:

> `kd_shift` has higher mean shifted accuracy than `hard_clean`.

The hypothesis and primary outcome were fixed in code before aggregate reporting,
but the study was not externally preregistered. Direction-wise and transfer-ratio
analyses are explicitly reported as exploratory.

## Run

First verify the pipeline with a small smoke run:

```bash
python3 -m research.experiment --quick
```

Run the full five-seed study:

```bash
python3 -m research.experiment --device cpu
```

Intermediate checkpoints are cached under `artifacts/research/`. Re-running the same configuration reuses them. Tables, the statistical summary, and figures are written to `research/results/`.

## Outputs

- `student_runs.csv`: one row per seed and student condition
- `teacher_runs.csv`: one row per seed and teacher condition
- `summary.json`: aggregate statistics and paired comparisons
- `aggregate.csv`: condition-level means and standard deviations
- `directional_effects.csv`: paired effects and intervals for all eight shifts
- `accuracy_comparison.png`: clean vs shifted accuracy
- `paired_primary_outcome.png`: paired primary outcome by seed
- `directional_transfer.png`: direction-wise transfer effects and intervals
- `translation_heatmaps.png`: direction-specific accuracy

The final interpretation and limitations are in [`REPORT.md`](REPORT.md).

## LaTeX papers

The study is also available as independent Japanese and English LaTeX papers, both authored by **Naoki Takata**.

```bash
make papers
```

Sources:

- `dark_invariance_ja.tex`: Japanese manuscript
- `dark_invariance_en.tex`: English manuscript
- `references.bib`: shared BibTeX references

Compiled PDFs are written to `output/pdf/`.

# MADSEN

Code for **MADSEN: Multi-Agent Dialogue Simulation and Meta-Self-Refinement for Cross-Domain Rumor Detection**.

Pipeline (three steps):

1. **Pretrain source-domain BiGCN** (`trainer.fit`) → save `BiGCN_*.pkl`
2. **Generate synthetic target-domain trees** (`MultiAgentGenerator.py`)
3. **Meta-self-refinement** (`MetaSelfRefinement*.py`) with labeled target + unlabeled target + synthetic data

---

## Requirements

- Python 3, PyTorch, DGL, transformers, backpack, cockpit, openai (Qwen API)
- GPU recommended
- Data & BERT weights under paths you set in each script

---

## Step 1 — Train source-domain PKL (`fit`)

Goal: train a BiGCN / HierarchicalTransformer on **source events** (leave-one-event-out for PHEME), and save:

```text
./pkl/GpDANN/{target_event}/BiGCN_{target_event}.pkl
```

The four `MetaSelfRefinement*.py` scripts already call `trainer.fit(...)` when this PKL is missing. Typical entry (PHEME):

```bash
python MetaSelfRefinement.py
```

### What you must edit before running

| Item                 | Where      | Notes                                            |
| -------------------- | ---------- | ------------------------------------------------ |
| `data_dir1`          | `__main__` | PHEME root, e.g. `./data/pheme-rnr-dataset/`     |
| `bertPath`           | `__main__` | English: `./bert_en`；Weibo: `bert-base-chinese` |
| `domain_ID`          | `__main__` | Target event index (see tables below)            |
| `logDir` / PKL paths | `__main__` | Must match Step 2 & 3                            |
| `fewShotCnt`         | `__main__` | Paper: `100` labeled target samples              |

> Step 2 also needs a **domain discriminator** PKL  
> `DomainDiscriminator_{target_event}.pkl`.  
> `MetaSelfRefinement*.py` will train it if missing (before adaptation). You can run Step 1 once to produce BiGCN + discriminator, then Step 2.

---

## Step 2 — Generate synthetic data

Uses the pretrained BiGCN + domain discriminator to score trees, and **Qwen API** to rewrite / add / delete nodes.

```bash
# optional env
set DASHSCOPE_API_KEY=sk-xxx
set QWEN_MODEL=qwen-turbo
set GEN_NUM=3000
set MCTS_ITERS=30
set MCTS_THRESHOLD=0.7

python MultiAgentGenerator.py
```

### What you must edit / set

| Item                                 | Where                 | Notes                                            |
| ------------------------------------ | --------------------- | ------------------------------------------------ |
| `DASHSCOPE_API_KEY` / `QWEN_API_KEY` | env or script default | Qwen / DashScope API key                         |
| `QWEN_MODEL`                         | env / script          | Paper: `qwen-turbo`                              |
| `data_dir1`                          | `__main__`            | Same PHEME root as Step 1                        |
| `bertPath`                           | `__main__`            | Same BERT as Step 1                              |
| `domain_ID`                          | top of script         | Must match the target event of the PKLs          |
| `model_pkl` / `disc_pkl`             | `__main__`            | Paths to BiGCN & DomainDiscriminator from Step 1 |
| `GEN_NUM`                            | env / script          | Paper: `3000` samples per target                 |
| Output dir                           | `__main__`            | Default: `{data_dir1}/mcmc_gen/0/{event_name}/`  |

**Align generation output with Step 3 input.**  
`MetaSelfRefinement*.py` currently loads synthetic data from e.g.

```text
./data/pheme-rnr-dataset/qwen_gen_from_source/{event_name}
```

Either copy/symlink `mcmc_gen/0/{event}` → `qwen_gen_from_source/{event}`, or change `data_dir2` / `data_dir3` in the MetaSelfRefinement script to your generator output path.

---

## Step 3 — Meta-self-refinement

After BiGCN PKL + synthetic cache exist:

```bash
# PHEME event transfer (Cha. / Fer. / Ott. / Syd.)
python MetaSelfRefinement.py

# PHEME + Twitter15/16 → Twitter15 or Twitter16
python MetaSelfRefinement_outdomain.py

# Twitter → Twitter-COVID19
python MetaSelfRefinement_covid.py

# Weibo → Weibo-COVID19
python MetaSelfRefinement_weibo.py
```

Each script will:

1. Load source / labeled target / unlabeled target / test  
2. Load synthetic trees and merge into unlabeled target  
3. Load or `fit` BiGCN PKL  
4. Load or train DomainDiscriminator  
5. Run `Training(..., labeled_target=labeled_target)` (meta-self-refinement)

### What you must edit

| Item                                       | Notes                                                        |
| ------------------------------------------ | ------------------------------------------------------------ |
| `domain_ID`                                | Target domain index                                          |
| Data roots (`data_dir1`, `data_dir2`, …)   | Match your machine                                           |
| Synthetic path (`data_dir2` / `data_dir3`) | Must point to Step 2 output                                  |
| `bertPath`                                 | EN vs Chinese BERT for Weibo                                 |
| PKL dirs under `./pkl/GpDANN/...`          | Keep consistent across steps                                 |
| `fewShotCnt`                               | Prefer `100` (paper); some scripts default to `0`—change if needed |

---

## Four MetaSelfRefinement scripts

| Script                            | Setting                       | Transfer                                                     |
| --------------------------------- | ----------------------------- | ------------------------------------------------------------ |
| `MetaSelfRefinement.py`           | **PHEME** leave-one-event-out | Source = other PHEME events → Target = one of Cha. / Fer. / Ott. / Syd. (and Ger. in list) |
| `MetaSelfRefinement_outdomain.py` | **Cross-corpus**              | Source = PHEME + Twitter15/16 (exclude target) → Target = **Twitter15** (`domain_ID=5`) or **Twitter16** (`domain_ID=6`) |
| `MetaSelfRefinement_covid.py`     | **Twitter COVID**             | Source = Twitter (old) → Target = **Twitter-COVID19**        |
| `MetaSelfRefinement_weibo.py`     | **Weibo COVID**               | Source = Weibo (old) → Target = **Weibo-COVID19**            |

### PHEME `domain_ID` (`MetaSelfRefinement.py` / generator)

| `domain_ID` | Target event             |
| ----------- | ------------------------ |
| 0           | charliehebdo (Cha.)      |
| 1           | ferguson (Fer.)          |
| 2           | germanwings-crash (Ger.) |
| 3           | ottawashooting (Ott.)    |
| 4           | sydneysiege (Syd.)       |

### Out-domain `domain_ID` (`MetaSelfRefinement_outdomain.py`)

| `domain_ID` | Target    |
| ----------- | --------- |
| 5           | twitter15 |
| 6           | twitter16 |

Source always includes the other of {twitter15, twitter16} plus PHEME events.

### COVID / Weibo

| Script      | `events_list`        | Typical `domain_ID`   |
| ----------- | -------------------- | --------------------- |
| `_covid.py` | `['old', 'covid19']` | `1` → Twitter-COVID19 |
| `_weibo.py` | `['old', 'covid19']` | `1` → Weibo-COVID19   |

---

## Suggested end-to-end (PHEME → Syd. example)

```bash
# 1) Edit MetaSelfRefinement.py: domain_ID=4, paths, fewShotCnt=100
#    First ensure BiGCN PKL exists (fit). You may need a valid synthetic dir
#    or run fit-only once according to your local setup.
python MetaSelfRefinement.py

# 2) Edit MultiAgentGenerator.py: domain_ID=4, API key, GEN_NUM=3000
python MultiAgentGenerator.py
# then point MetaSelfRefinement data_dir2 to the generated cache

# 3) Meta-self-refinement with labeled_target + synthetic data
python MetaSelfRefinement.py
```

For other protocols, swap the Step-3 script (`_outdomain` / `_covid` / `_weibo`) and align data / PKL / BERT paths accordingly.

---

## Citation

If you use this code, please cite the MADSEN paper (IEEE TIFS).

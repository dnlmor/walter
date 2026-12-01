# Walter: an outfit recommender (work in progress)

Walter builds complete outfits (top + bottom + shoes, or dress + shoes) from a product catalogue, for a shopping brief such as *"dinner with friends on Friday, smart but not too dressy, budget 4,000"*. It combines hard filters (gender, budget, exclusions), CLIP image and text embeddings, explicit style rules and a compatibility model learned from real outfits.

**Status:** in development, offline research prototype. Data exploration, embeddings and the compatibility study are done; the outfit pipeline and its blind evaluation (notebook 05) are being built. Nothing here has been tested with real users, and no business-impact claim is made.

## Results so far

Every result is reported next to a baseline, with 95% bootstrap intervals where applicable.

| Question | Result | Baseline |
|---|---|---|
| Do CLIP image neighbours share the product type? (FPI, 2,000 queries, top 10) | same article type 0.836; opposite gender 0.059 | chance 0.072; chance 0.467 |
| CLIP zero-shot same-item retrieval (DeepFashion In-shop) | Recall@1 0.454 [0.444, 0.466]; with a category filter 0.525 | chance 0.0005 |
| Can a learned pair scorer tell real outfits from fakes with the same categories? (Polyvore, 2,591 test outfits, 5 fakes each) | AUC 0.728 [0.717, 0.738] (all items replaced); paired win rate 0.641 [0.632, 0.650] (one item replaced) | name similarity 0.618 / 0.606; structure-only 0.500 |

Limits: the pair scorer is trained on Polyvore item names (no images) and its transfer to the FPI catalogue is weak and unvalidated, so it is an optional low-weight component that the evaluation keeps only if it helps.

## How it will be evaluated

Pre-registered in [`reports/05_protocol.md`](reports/05_protocol.md): 20 test briefs (`configs/briefs_test.json`), written before the pipeline, five configurations (random, metadata only, image only, both, both + pair scorer), blind 0/1/2 ratings of pooled outfits, Precision@5 and NDCG@5 with paired bootstrap intervals over briefs.

## Repository layout

```
configs/      briefs and rule configuration (JSON)
data/         not committed; see data/README.md for sources, licences and cleaning
notebooks/    01a-01c data exploration, 02 CLIP features, 03 similarity, 04 compatibility, 05 evaluation
reports/      evaluation protocol, small result tables
src/          reusable code: data, recommendation, compatibility, evaluation, personalization, vision, conversation
tests/        pytest suite
app/          Streamlit demo (later)
```

## Setup

```bash
python3.14 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m pytest tests -q        # run from the project root
```

The datasets must be downloaded separately (see `data/README.md`) and the notebooks run in order to produce `data/processed/`. Tests that need the catalogue are skipped when it is missing.

## Data and model terms

- Fashion Product Images (Kaggle): licence unclear; not redistributed.
- Polyvore (Han et al., 2017): annotations only, images not used.
- DeepFashion In-shop (Liu et al., CVPR 2016): non-commercial research only; nothing derived from it is published.
- CLIP `openai/clip-vit-base-patch32`: the model card puts deployed use out of scope, which is why Walter stays an offline prototype.

Details in [`data/README.md`](data/README.md).

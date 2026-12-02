# Notebook 05: evaluation protocol (pre-registered)

**Status:** DRAFT, written 2026-12-01, before any scoring, outfit-generation or ranking code exists.
**Freeze rule:** this file and `configs/briefs_test.json` are committed to git *before* the pipeline produces any outfit. The commit date is the proof of order. Any later change is listed in the change log at the bottom, with its reason.

## 1. Questions
- **H1 (main):** does combining image signals (CLIP image embeddings) with metadata signals (catalogue fields) give better outfits than either alone?
- **Secondary:** does a low-weight Polyvore pair scorer (neutral text) improve on the combined system? Does every configuration beat random feasible outfits?

## 2. What the system returns
For each brief, a ranked list of **5 outfits**. Templates:
- `top_bottom_shoes`: top + bottom + shoes
- `one_piece_shoes`: one_piece + shoes (women's briefs only; the catalogue has no men's one-pieces)

Outerwear and accessories are out of the evaluation (scope and rating time). They can be added later.

## 3. Briefs
- **Development briefs** (`configs/briefs_dev.json`, 8): used to tune weights and to debug. Outputs may be looked at freely.
- **Test briefs** (`configs/briefs_test.json`, 20): run once, after everything is frozen (section 7). No output for a test brief is looked at before rating.
- Balance of the test set: 10 men's / 10 women's; each occasion 4 times (2 men's, 2 women's); budget tiers 6 low / 8 medium / 6 high; 2 one-piece briefs; 4 briefs with an exclusion.
- Occasions (fixed list): `casual`, `sports`, `office`, `smart_casual`, `party`.
- Budget tiers, in price units (currency unknown). Derived roughly by summing per-slot price percentiles of the cleaned catalogue (about the 10-25th, 50th and 75-90th percentiles):

| | low | medium | high |
|---|---|---|---|
| Men | 3,000 | 5,000 | 9,000 |
| Women | 2,500 | 4,000 | 7,500 |

- Feasibility check (automatic only, no browsing): every slot pool is non-empty after the hard filters and budget pruning. All 28 briefs pass (smallest pool: 320 one-pieces).
- Who wrote them: drafted by the assistant on 2026-12-01 from general shopping situations, without looking at any system output (none exists), then reviewed by Daniel. Daniel is also the rater, which is a stated limitation (section 9).
- Known hard cases, decided in advance: women's `office` (only 34 tops, 41 bottoms and 25 shoes carry usage = Formal) and `party` / `smart_casual` for everyone (fewer than 30 labelled products in total). Metadata is weak there, so these briefs are where image signals can show their value or their absence.

## 4. Configurations (5)

| Code | Signals | Role |
|---|---|---|
| R0 | hard filters + random choice (fixed seed) | floor |
| M | catalogue fields only: colour rules, formality (article type + usage), occasion from `usage` and `attr_occasion`, price fit | H1: metadata alone |
| V | CLIP image embeddings only: each item's image matched to the brief's occasion and style text | H1: image alone; also the "no rules" baseline |
| MV | M + V, each score percentile-normalised within the brief's candidates, weights fixed on dev briefs | main system |
| MV+P | MV + neutral-text Polyvore pair scorer at low weight | pair-scorer question |

- Hard filters (gender with Unisex allowed, budget, exclusions, kids markers) apply to **all** configurations, including R0.
- M uses no CLIP embedding at all; V uses no catalogue field except what the hard filters use. This keeps H1 clean.
- The same post-processing applies to M, V, MV and MV+P: one product per name, and the diversity rule of `ranking.py`.
- The high-weight pair-scorer configuration (old "C") is computed for diversity diagnostics only and is **not rated**.

### Scoring details (increment 3, approved 2026-12-01)
- Settings in `configs/scoring.json`; code in `src/recommendation/scoring.py` (tested without PyTorch).
- **M** = 0.5 occasion fit + 0.25 colour + 0.25 formality spread (each a percentile among the brief's candidate outfits).
  - Occasion fit per item: 1.0 if the `usage` label OR the `Occasion` attribute explicitly matches the brief's occasion (documented OR rule); otherwise 1 - |formality level - target| / 3. Targets: sports 1, casual 2, smart_casual 3, party 3, office 4. The match source (usage / Occasion attribute / both / formality distance) is kept per item.
  - Label disagreement, measured before any outfit exists: 6,768 template-slot products have both labels mapped; 444 (6.6%) map to different occasions (e.g. usage Sports + Occasion Casual 156; usage Formal + Occasion Casual 85; usage Casual + Occasion Party 71). Reported, not silently resolved.
  - Explicit-label coverage among template-slot products: casual 77.4%, sports 15.2%, office 8.1%, smart_casual 0.4%, party 0.4%.
- **V** = mean over slots of the item's CLIP image percentile. The percentile of an item is computed within its slot's **feasible pool** (hard filters + budget pruning, `filters.feasible_pools`), identical for every configuration. Query = normalised mean of the normalised occasion-prompt embeddings, weighted 0.5 / 0.5 with the normalised brief-text embedding, normalised again. No product metadata enters V; no item-to-item visual similarity is used.
- **P** (MV+P only) = the neutral-text Polyvore pair scorer from notebook 04 (`pair_scorer_polyvore_neutral.joblib`: standardisation + logistic regression, C = 0.001, trained on Polyvore training outfits with same-category fake pairs). Input: the neutral FPI name embeddings (`fpi_text_embeddings_neutral.npy`) of two items; features = element-wise product and absolute difference; output = the model's decision value for that PAIR. Outfit value = mean over the template's fixed pairs (top-bottom, top-shoes, bottom-shoes; or one_piece-shoes), then a percentile among the candidates. P uses name text, so MV+P answers the pair-scorer question, not H1.
- **MV** = 0.5 percentile(M) + 0.5 percentile(V); **MV+P** = 0.9 percentile(MV) + 0.1 percentile(P).
- Percentile convention: higher = better; equal raw scores share their average rank; one candidate or all tied = 0.5.
- With one product per slot in both templates, "mean over slots" equals "mean over items"; the code averages per slot so that a later template with several items in a slot does not overweight that slot.
- Budget use (outfit price / budget) is a diagnostic only; price is not scored.
- Every weight change after the dev briefs is logged with old value, new value, reason and dev results.

### Candidate pool, R0 and ties (increment 4, approved 2026-12-01)
- **What H1 compares:** ranking strategies over a shared, randomly sampled pool of feasible outfits. It does NOT show which configuration finds the best possible outfit in the whole catalogue.
- **Shared pool:** for each brief, 5,000 distinct feasible outfits drawn uniformly at random (hard filters + budget + template only; no score, no embedding), seed derived from the brief id (`src/recommendation/outfits.py`, base seed 20261201). The sampler raises an error rather than return fewer than 5,000. All configurations rank exactly this pool.
- **R0:** a random order of the same pool (seeded per brief, no score), followed by the same final selection as every other configuration (see below). *Changed 2026-12-01 in increment 5, see change log; previously 5 outfits drawn at random without the selection rule.*
- **Ties:** scores are compared after rounding to 9 decimals; ties are ordered by a random permutation drawn once per brief (`tiebreak` column) and shared by every configuration. No other score is used to break a tie.
- **P model:** loaded only for MV+P (`src/compatibility/pair_scorer.py`).
- **Pool diagnostics (counts only, no score computed for any test brief):** all 28 briefs reach 5,000 distinct outfits with 0 duplicates. Feasible products covered: tops 42-80%, bottoms 69-100%, shoes 40-83%. One product can appear up to 40 times (bottoms, low-budget women's briefs) and one dress up to 33 times, so the one-product-per-name and diversity rules of increment 5 are needed. Median budget use is 0.88 for low budgets and 0.53-0.82 otherwise, because a uniform sample contains more outfits close to the budget.
- **Seed stability (dev briefs only, second base seed):** M's top-5 raw component means were identical under both seeds on all 8 dev briefs; the number of outfits tied with M's 5th best barely changed (e.g. D01: 1,245 vs 1,236 of 5,000).
- **Known limitation, recorded before rating:** for casual briefs, 1,200-1,800 of the 5,000 outfits tie with M's 5th best, so M's top 5 is largely decided by the random tie-break. This is a property of metadata-based ranking, not a software defect.

### Final selection (increment 5, approved 2026-12-01)
- Applied identically to R0, M, V, MV and MV+P (`ranking.select_top_k`): walk the configuration's order best first; keep an outfit only if none of its product names (trimmed, lower-case; a missing, empty or whitespace-only name falls back to the product id) was already used by a kept outfit, and no name repeats inside it; stop at 5. Candidates are only skipped, never reordered; no score is read.
- If the pool runs out, the list is returned shorter than 5 (never filled by relaxing the rule); missing positions count as 0 for Precision@5. The number of outfits kept and the number of candidates examined are reported per configuration and brief.
- Dev-brief check (M's order, before the rule existed): M's top 5 repeated a product in 4 of 8 dev briefs; with the rule, 5 outfits were found within the first 5 to 16 candidates.
- Visual diversity is **measured, not enforced**: mean cosine distance between the 5 outfits (each outfit = normalised mean of its items' CLIP image embeddings, `metrics.mean_outfit_distance`), same metric and embedding space for every configuration. It is reported as a description of the lists, not as a quality score: a larger distance is not automatically better. Image-based diversification (e.g. MMR) is not used because it would bring image information into M.

### Occasion check of the image signal (notebook 05, section 1), fixed before running
- Question: does CLIP, with exactly V's occasion prompts (prompt part of the query, no brief text), recognise a product's occasion from its photo?
- Ground truth: `usage` mapped to the 5 occasions; products whose `Occasion` attribute maps to a different occasion are excluded (444). Outfit slots only (top, bottom, shoes, one_piece). Usable: 21,858 products; natural distribution casual 16,909, sports 3,230, office 1,666, smart_casual 32, party 21.
- Sample: up to 1,000 per occasion, round-robin over slots, seed 20261201; smart_casual (32) and party (21) used entirely, so their F1 and AUC are very uncertain.
- Metrics: accuracy and macro-F1 with 95% bootstrap intervals (1,000 resamples over products), next to the majority-class baseline on the same sample; confusion matrix; one-vs-rest AUC per occasion from the continuous similarities; accuracy per slot.
- **Decision rule:** the occasion signal is called *usable* if the lower bound of CLIP's macro-F1 interval is above the majority baseline's macro-F1 AND every occasion's AUC is above 0.5. Otherwise V stays in the experiment (H1 needs it) and its weakness is reported. This check does not change any weight.

### Development change: flip-flop occasion restriction (2026-12-02)
- **Observed on the dev briefs (before the change):** flip flops made up 52% of the shoes in all final lists of D07 (men's party, budget 3,000) and 36% for D04 (women's office, budget 2,500), including flip flops next to formal trousers or a formal top. Two causes: (1) the uniform pool contains many more outfits with cheap items when the budget is tight (D07: flip flops 18% of feasible shoes, 59% of pool shoes; D04: 15% -> 31%); (2) flip flops are labelled Casual, so formality and occasion fit could not tell them apart from other casual shoes.
- **Change (approved by Daniel):** `configs/scoring.json` gives each occasion an `excluded_article_types` list; Flip Flops are listed for office, smart_casual and party (empty for casual and sports). An excluded item gets occasion fit 0 (match source `occasion_restriction`), whatever its labels; the outfit's occasion fit is still the mean over items. It is a penalty, not a hard filter. Applies to M, MV and MV+P; V and R0 are unchanged. Old value: no restriction. No other footwear is restricted (no evidence yet).
- **Dev results after the change:** flip flops in the final lists of office, smart casual and party dev briefs went from 9 to 1 (M), 7 to 1 (MV), 1 to 0 (MV+P); V and R0 unchanged by construction. Casual and sports dev briefs: identical lists before and after. Mean formality spread of the top 5 in the restricted briefs: M 0.87 -> 0.92, MV 0.67 -> 0.73, MV+P 0.84 -> 0.89. D04 still has one flip-flop outfit in M and in MV (two Formal-labelled items outweigh the penalty), as expected for a penalty. Before/after tables: `reports/05_dev_summary_before_flipflop_rule.csv`, `reports/05_dev_summary.csv`.
- **Not changed on purpose:** pool sampling (the low-budget bias is documented, not corrected, to keep the pool uniform), CLIP prompts, P, weights.

### Known limitations recorded during the dev review (2026-12-02)
- Low-budget pools over-represent cheap items (numbers above); identical for all configurations, so the comparison stays fair, but the pool is less representative for low budgets.
- Some product photos do not show the product (e.g. a "grey V-neck T-shirt" shown as a checked dress, a men's flip flop shown as a woman in a shirt). V sees only the photo. The frequency is unknown (seen in 2 of about 135 products inspected).
- CLIP tends to read dresses as party wear (section 1: 207 of 250 casual dresses predicted "party"); dress briefs may receive dressier dresses than asked.
- Women's office briefs on a low budget have few suitable products; all configurations struggle there.

## 5. Rating
- **Scale**, per outfit, for its brief:
  - **2** = acceptable as is for this brief: the occasion fits, nothing clashes, formality is consistent
  - **1** = acceptable with one item swapped, or fits the occasion only partly
  - **0** = wrong for the brief, or a clear clash
- Hard constraints (budget, gender, exclusions) are checked by code, not rated. Any violation is a bug and is fixed before rating.
- **Blinding:** per brief, the outfits of all 5 configurations are pooled, duplicates (same product ids) removed, and the order shuffled with a fixed seed. The rater sees the brief text, the item images, names and prices, but not the configuration. The outfit-to-configuration key is saved to a separate file that is not opened until all ratings are saved.
- **Consistency:** about 10% of the outfits are shown again, unannounced, at the end. Report the share of identical ratings and the weighted kappa. A second rater on a subset is optional.
- **Workload estimate:** at most 500 outfits, probably 350 to 450 after removing duplicates; about 15 s each, so 1.5 to 2 hours, in several sessions. This is an estimate, to be replaced by the real count.

## 6. Metrics and analysis
- **Primary metrics:** Precision@5 (relevant = rating 2) and NDCG@5 (gains 0, 1, 2), computed per brief, then averaged over briefs.
  - NDCG's ideal list is the best 5 ratings among **all** rated outfits of the brief (the pool), not the configuration's own list; otherwise five mediocre outfits would score 1.0.
  - A configuration that returns fewer than 5 outfits gets 0 for the missing positions (Precision@5 keeps 5 as denominator).
  - If no pooled outfit of a brief is rated above 0, its NDCG is undefined and the brief is dropped from NDCG comparisons (the number dropped is reported).
  - Code: `src/evaluation/metrics.py` and `src/evaluation/rating.py`, tested in `tests/test_evaluation.py` before any rating exists.
- **Primary comparisons (H1, fixed now):** MV vs M and MV vs V. Paired difference per brief, 95% bootstrap interval over briefs (10,000 resamples, fixed seed).
- **Secondary:** MV+P vs MV; each configuration vs R0; Precision@5 with relevant = rating 1 or 2; results by occasion (descriptive only: 4 briefs per occasion is too few for intervals).
- **Other measures:** diversity (distinct products in the 5 outfits; mean image distance between outfits), catalogue coverage over all briefs, budget use (outfit price / budget), constraint violations (must be 0).
- **Failure analysis:** every MV outfit rated 0, with a short reason.
- **Reporting rule:** every number with its interval; "no detectable difference" is reported as such, not as "equal".

## 7. Freeze order
1. This protocol + `briefs_test.json` committed.
2. Pipeline built (increments 2 to 5), tuned on dev briefs only.
3. Weights, seeds and code frozen and committed (tag or commit hash written here).
4. Test briefs run once, rating sheet generated, ratings collected.
5. Key opened, analysis run.

## 8. Not claimed
No online or business-impact claim. The occasion score is used only after its own check against `usage` / `attr_occasion` labels (increment 3). Results apply to this catalogue, these 20 briefs and this rater.

## 9. Limitations (known in advance)
One rater, who also designed the rules; 20 test briefs (intervals will be wide; differences of about 0.1 or less in Precision@5 may not be detectable, an estimate); prices in an unknown currency; `baseColour` is a single label even for printed items; the brief's structured fields are written by hand (the language-model extraction comes in Phase 4).

## Change log
- 2026-12-01: first draft.
- 2026-12-01: NDCG ideal list, missing positions and undefined-NDCG rule made explicit; evaluation code written and tested (still before any outfit exists).
- 2026-12-01: scoring details of increment 3 added (definitions of M, V, P, MV, MV+P, percentile convention, slot pools, label-disagreement numbers). No outfit generated yet.
- 2026-12-01: increment 4 added (shared 5,000-outfit pool, R0, seeded tie-breaking, pool diagnostics, seed-stability check on dev briefs). No score computed for any test brief.
- 2026-12-01: increment 5 added (final selection: one product name per result list, for all configurations). R0 changed from "5 random outfits without the rule" to "random order + the same selection", so that every configuration has identical post-processing and R0 cannot repeat a product. Visual diversity measured, not enforced. No score computed for any test brief.
- 2026-12-01: occasion-check design and decision rule written before running it.
- 2026-12-01: occasion check run (section 1): rule met (macro-F1 0.415 [0.400, 0.431] vs majority 0.099; all AUCs > 0.5), but casual AUC only 0.530 [0.509, 0.551]; no weight or prompt changed.
- 2026-12-01: development briefs run with all five configurations (section 2, `reports/05_dev_summary.csv`); starting weights unchanged so far. Test briefs not run.
- 2026-12-02: flip-flop occasion restriction added after the dev review (see section above); dev briefs re-run; weights unchanged. Test briefs not run.

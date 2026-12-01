# Data

None of the data is in this repository. Everything under `data/` is git-ignored except this file.
`data/raw/` holds the downloaded datasets, `data/processed/` the files produced by the notebooks.

## Fashion Product Images (FPI)

- **Source:** Kaggle "Fashion Product Images Dataset" (full version), downloaded manually. Exact download date not recorded; the file-system timestamps show the files were written to `data/raw/` on 2026-11-24 (the files inside the archive are dated 2019-10-20, the dataset version).
- **Content:** 44,446 products (one JSON detail file each), 44,441 images (JPG, mostly 1800x2400 or 1080x1440), `styles.csv` (44,424 readable rows; 22 broken lines), `images.csv`.
- **Origin of images:** the links in `images.csv` point to `assets.myntassets.com`, which suggests the photos come from the Myntra retail site. Not independently verified.
- **Licence:** unclear. The licence text I found does not name the dataset's author. Check before any redistribution. The data is NOT included in this repository, and notebook outputs showing product photos are cleared before commits.
- **Prices:** real prices from the detail files. The currency is not stated. Treated as "price units".
- **Availability:** the files contain stock data, but it is a stale snapshot (about 1% of products in stock), so it is not used.
- **Cleaning (notebook 01a):** built from the detail files; removed products without an image (5), non-adult age groups (2,191), price missing or below 10 (13), and products not mapped to an outfit slot (8,235). Result: 34,002 products (76.5% of 44,446), saved to `data/processed/catalogue_fpi.csv`.

### Why products were removed

Every removed product and its reason is in `data/processed/fpi_removed_ids.csv`. The counts by reason and article type are in `reports/fpi_removed_breakdown.csv` (committed), so each exclusion can be checked.

| Rule | Removed | Justification |
|---|---|---|
| No image file | 5 | The system is image-based; a product without an image cannot be embedded or shown. |
| Not an adult age group | 2,191 | Scope: adult shoppers. `ageGroup` (detail files) is used instead of `gender`, because `styles.csv` labels some kids' products "Men"/"Women". A few kids' products with adult labels are caught later by a name filter in `src/recommendation/filters.py`. |
| Price missing or below 10 | 13 | No price was missing. The 13 are 3 perfumes priced 0, 9 belts of one brand priced 0.1 and 1 saree priced 0.1. These are placeholders, not real prices, and price is needed because the budget is a hard filter. Only the 9 belts would otherwise have entered an outfit slot (accessories, which the evaluation does not use). |
| Not mapped to an outfit slot | 8,235 | Products that do not form part of an outfit in our templates: personal care (2,400, e.g. perfume, make-up), underwear and nightwear (about 2,300), wallets (935), socks (676), jewellery (about 1,050), other bags, free gifts and sporting goods. Dresses and jumpsuits ARE kept (`one_piece`), and handbags, clutches, backpacks, watches, belts, sunglasses, caps, ties and scarves ARE kept (`accessory`). |

Slots are built from `articleType` (map in notebook 01a, section 22). Kept slots: top 11,006, shoes 8,934, accessory 7,789, ethnic_deferred 2,903 (kept in the file, out of scope for outfits), bottom 2,151, outerwear 847, one_piece 372.

Candidates for a later mapping extension (accessories only, not used by the evaluation): messenger bags (44), rucksacks (11), mufflers (38), hats (3); tracksuits (29) would need a "set" template.

### Quality checks done
- Ids: compared across `styles.csv`, the detail files, `images/` and `images.csv`; ids are unique (asserted).
- Detail files vs `styles.csv`: the only differences are kids' gender labels and the CSV's blanks (the detail files hold "NA" where the CSV is empty).
- Images: every kept product has its image file (asserted); all 34,002 images were fully decoded without error when computing CLIP embeddings (notebook 02).
- Missing values: colour 6, usage 15, and sparse attributes (e.g. the `Occasion` attribute covers about 27.5% of products).
- Shared names: 41% of products share their name with another product. They are distinct products (different ids) and all stay in the catalogue; only a single result list shows at most one product per name, so it is not filled with near-identical items.

## Polyvore (Maryland version)

- **Source:** github.com/xthan/polyvore-dataset (Han et al., "Learning Fashion Compatibility with Bidirectional LSTMs", ACM MM 2017). The repository is under the Apache 2.0 licence; the rights of the original Polyvore content (item names, images) are not covered by that licence and are not verified.
- **Used:** outfit files and category names only (21,889 outfits, 142,480 items). Images NOT downloaded; we use CLIP text embeddings of item names.
- **Important:** the incompatible outfits of the official compatibility test are random mixes of items from about 6 outfits. They are easy (a structure-only rule reaches AUC 0.658), so notebook 04 also reports results on harder negatives built by swapping items for others of the same category.
- Item prices (usually US dollars, 7.1% missing) are not used.
- **Leakage checks (notebooks 01b and 04):** no outfit id and no item image link is shared between the train, validation and test splits; the pair scorer is trained on training outfits only, its regularisation is chosen on validation only, and the hard negatives of the test are built from test items only.

## DeepFashion: In-shop Clothes Retrieval Benchmark

- **Source:** Liu et al., "DeepFashion: Powering Robust Clothes Recognition and Retrieval with Rich Annotations", CVPR 2016.
- **Terms:** non-commercial research use only; no portion of the data, and no data derived from it (including our embeddings), may be published or distributed.
- **Used:** notebook 01c only, to measure CLIP zero-shot same-item retrieval. The query and gallery embeddings stay local in `data/processed/`.
- **Agreement:** status of the signed agreement email: <to fill in>.

## CLIP model

- `openai/clip-vit-base-patch32` from Hugging Face, used without fine-tuning.
- The model card (checked 2026-12-01) states that its primary intended users are AI researchers and that **any deployed use, commercial or not, is out of scope**. Walter is therefore an offline research prototype; the Streamlit app is a local demo only.
- The model card shows no licence field. The licence of the original OpenAI CLIP release still has to be checked before stating one.

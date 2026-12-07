# Datasets & weights: sources and licenses

All raw and processed data lives under `$APOLLON_DATA_DIR` (default `/data/tmp/apollon`). None of it is in git.

## Datasets

| Dataset | Used for | Size | License | Commercial OK? | Status |
|---|---|---|---|---|---|
| FairFace (`HuggingFaceM4/FairFace`) | race (7), gender, age bins | 86.7k train / 11.0k val | CC BY 4.0 | yes (attribution) | ✅ in use |
| UTKFace | exact age | ~24k | non-commercial research | **no** | planned |
| Wikidata + Wikimedia Commons | birthplace (+ parents') coordinates, citizenship | 351k selected (born ≥1900, ≤6k per birth country + all with parents); 350,857 downloaded; 281k people after the face and photo filters | data CC0; images per-file (CC BY/BY-SA/PD); images are not redistributed | per file | ✅ in use (`wikidata_full`) |
| ~~GeoFaces (MVRL, WashU)~~ | photo-location lat/lon | ~0.8M | — | — | ❌ retired by its authors ("evolving norms around the use of facial imagery"); not used, no mirrors |

## Pretrained weights

| Backbone key | Source | License | Note |
|---|---|---|---|
| `clip_b16`, `clip_l14` | OpenAI CLIP via open_clip | MIT | |
| `siglip2_b16`, `siglip2_so400m` | Google SigLIP 2 (WebLI) via open_clip | Apache-2.0 | |
| `dinov2_b14`, `dinov2_l14` | Meta DINOv2 via timm | Apache-2.0 | |
| `dinov3_b16`, `dinov3_l16` | Meta DINOv3 via timm | DINOv3 License | check terms before commercial use |
| `farl_b16` | FaRL (LAION-Face 20M) GitHub release | MIT code; trained on LAION-Face | check |
| Natural Earth admin-0 (10m) | modern country / UN sub-region / continent lookup | public domain | |
| YuNet face detector | OpenCV Zoo `face_detection_yunet_2023mar.onnx` | MIT | used in Python and in the browser |

## Notes

- **Perceived labels.** FairFace labels are perceived race, gender and age assigned by annotators. They are not self-identified.
- **What the geo labels mean.** For Wikidata people, the geo label is the birthplace or citizenship. For GeoFaces, it is the *photo location*. These are kept in separate output heads.
- **Commercial use.** A model meant for commercial use must be retrained without the datasets and weights marked "no" or "check" above.

## Wikidata / Wikimedia download etiquette

Downloads follow the [Wikimedia robot policy](https://wikitech.wikimedia.org/wiki/Robot_policy):
- The User-Agent carries contact info. It is read from `APOLLON_CONTACT` in the gitignored `.env`.
- Concurrency is ≤ 2 and bandwidth is ≤ 20 Mbps.
- Only the 500px standard thumbnail size is requested.
- `Retry-After` is honoured on 429 responses.
- Effective throughput is about 0.9 images/s, limited by thumbnail rendering.

Metadata comes via the QLever SPARQL endpoint (`scripts/wikidata_query.py`).

## Known biases (Wikidata, born ≥ 1900, before capping)

- **Geography:** Europe 54%, North America 20%, Asia 15%, South America 6%, Africa 3%, Oceania 2%.
- **Sex:** 75% male.
- **Photo era:** about 25% of portraits are black-and-white. This is tracked as `grayscale` for the shortcut audit.

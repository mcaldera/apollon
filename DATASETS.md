# Datasets & weights: sources and licenses

All raw and processed data lives under `$APOLLON_DATA_DIR` (default `/data/tmp/apollon`). None of it is in git.

## Datasets

| Dataset | Used for | Size | License | Commercial OK? | Status |
|---|---|---|---|---|---|
| FairFace (`HuggingFaceM4/FairFace`) | race (7), gender, age bins | 86.7k train / 11.0k val | CC BY 4.0 | yes (attribution) | ✅ in use |
| UTKFace | exact age | ~24k | non-commercial research | **no** | planned |
| Wikidata + Wikimedia Commons | citizenship, birthplace (+ parents') coordinates | TBD | data CC0; images per-file (CC BY/BY-SA/PD), attribution stored | per file | planned |
| GeoFaces (MVRL, WashU) | photo-location lat/lon | ~0.8M | Flickr terms / research | check | planned |

## Pretrained weights

| Backbone key | Source | License | Note |
|---|---|---|---|
| `clip_b16`, `clip_l14` | OpenAI CLIP via open_clip | MIT | |
| `siglip2_b16`, `siglip2_so400m` | Google SigLIP 2 (WebLI) via open_clip | Apache-2.0 | |
| `dinov2_b14`, `dinov2_l14` | Meta DINOv2 via timm | Apache-2.0 | |
| `dinov3_b16`, `dinov3_l16` | Meta DINOv3 via timm | DINOv3 License | check terms before commercial use |
| `farl_b16` | FaRL (LAION-Face 20M) GitHub release | MIT code; trained on LAION-Face | check |
| YuNet face detector | OpenCV Zoo `face_detection_yunet_2023mar.onnx` | MIT | used in Python and in the browser |

## Notes

- **Perceived labels.** FairFace labels are perceived race, gender and age assigned by annotators. They are not self-identified.
- **What the geo labels mean.** For Wikidata people, the geo label is the birthplace or citizenship. For GeoFaces, it is the *photo location*. These are kept in separate output heads.
- **Commercial use.** A model meant for commercial use must be retrained without the datasets and weights marked "no" or "check" above.

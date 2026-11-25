# Stage A: frozen-backbone probes on FairFace (validation set, 10,954 images)

Probes: a linear head or a 1-hidden-layer MLP on frozen embeddings, trained jointly on all three tasks. Weight decay was selected on a 10% split of FairFace-train. FairFace-val was never used for any choice. The `fairface_res34` rows are the official FairFace model, shown as a baseline.

Crops: `native` = FairFace's own dlib 0.25 crops; `loose` = our YuNet alignment with context; `tight` = our YuNet alignment matched to FairFace framing.

| backbone       | head   | crop   |   race acc |   race F1 |   race ECE |   gender acc |   gender worst-group |   age acc |   age ±1 bin | license                              |
|:---------------|:-------|:-------|-----------:|----------:|-----------:|-------------:|---------------------:|----------:|-------------:|:-------------------------------------|
| clip_l14       | mlp    | loose  |       77   |      76.8 |      0.01  |         97.6 |                 97   |      64.2 |         97.8 | MIT                                  |
| clip_b16       | mlp    | loose  |       76.5 |      76.2 |      0.013 |         97.6 |                 96.3 |      63.8 |         97.7 | MIT                                  |
| clip_l14       | linear | loose  |       76.3 |      76.1 |      0.011 |         97.6 |                 96.5 |      63.3 |         97.3 | MIT                                  |
| siglip2_so400m | mlp    | loose  |       76.2 |      75.9 |      0.009 |         97.5 |                 96.3 |      63.6 |         97.4 | Apache-2.0                           |
| farl_b16       | mlp    | loose  |       75.6 |      75.4 |      0.013 |         96.9 |                 95.4 |      62.1 |         97   | MIT code; LAION-Face weights (check) |
| siglip2_so400m | linear | loose  |       75.5 |      75.2 |      0.009 |         97.3 |                 96.1 |      62.7 |         97.1 | Apache-2.0                           |
| clip_b16       | linear | loose  |       75.5 |      75   |      0.01  |         97.3 |                 96.5 |      62.8 |         97.4 | MIT                                  |
| clip_b16       | mlp    | tight  |       74.6 |      74.1 |      0.013 |         96   |                 92.5 |      62.8 |         97.5 | MIT                                  |
| dinov3_l16     | mlp    | loose  |       74.5 |      74   |      0.012 |         97.5 |                 96.1 |      62.2 |         97.2 | DINOv3 License                       |
| farl_b16       | linear | loose  |       74.4 |      74   |      0.014 |         96.5 |                 95   |      61.2 |         96.5 | MIT code; LAION-Face weights (check) |
| clip_b16       | linear | tight  |       73.9 |      73.2 |      0.014 |         95.7 |                 92   |      61.9 |         97.2 | MIT                                  |
| dinov3_l16     | linear | loose  |       73.5 |      72.8 |      0.013 |         97.4 |                 96.3 |      61.5 |         96.6 | DINOv3 License                       |
| siglip2_b16    | mlp    | loose  |       73.4 |      72.9 |      0.019 |         96.8 |                 95.3 |      60.5 |         96.5 | Apache-2.0                           |
| farl_b16       | mlp    | tight  |       73   |      72.6 |      0.01  |         94.4 |                 90.5 |      59.3 |         95.5 | MIT code; LAION-Face weights (check) |
| siglip2_b16    | linear | loose  |       72.7 |      72.1 |      0.012 |         96.7 |                 95.3 |      59.8 |         96.1 | Apache-2.0                           |
| fairface_res34 | native | native |       72   |      71.5 |      0.047 |         94.4 |                 90   |      60.5 |         96.6 | CC BY 4.0 (FairFace)                 |
| dinov3_b16     | mlp    | loose  |       71.9 |      71.2 |      0.023 |         96.8 |                 95.4 |      60.6 |         96.7 | DINOv3 License                       |
| farl_b16       | linear | tight  |       71.7 |      71   |      0.013 |         93.5 |                 88.8 |      58.5 |         95   | MIT code; LAION-Face weights (check) |
| dinov3_b16     | linear | loose  |       71.2 |      70.4 |      0.012 |         96.5 |                 94.5 |      59.5 |         95.9 | DINOv3 License                       |
| siglip2_b16    | mlp    | tight  |       69.4 |      68.8 |      0.017 |         93.3 |                 88.9 |      57.9 |         95.1 | Apache-2.0                           |
| siglip2_b16    | linear | tight  |       68.2 |      67.4 |      0.014 |         93.1 |                 88.2 |      57.1 |         94.8 | Apache-2.0                           |
| dinov2_l14     | mlp    | loose  |       66.9 |      66.2 |      0.028 |         94.5 |                 93.1 |      56.6 |         94.3 | Apache-2.0                           |
| dinov2_b14     | mlp    | loose  |       66.1 |      65.3 |      0.015 |         94.3 |                 91.5 |      55.2 |         93.4 | Apache-2.0                           |
| dinov2_l14     | linear | loose  |       65.9 |      65   |      0.017 |         93.5 |                 91.6 |      54.7 |         92.7 | Apache-2.0                           |
| dinov2_b14     | linear | loose  |       63.4 |      62.1 |      0.023 |         93.1 |                 89.7 |      54.1 |         92.3 | Apache-2.0                           |
| fairface_res34 | ours   | loose  |       54   |      51.8 |      0.09  |         88.7 |                 84.8 |      45.8 |         85.9 | CC BY 4.0 (FairFace)                 |

## Per-group results of the best probe (clip_l14 / mlp / loose)

|                 |   race acc |   gender acc |   age acc |
|:----------------|-----------:|-------------:|----------:|
| East Asian      |       81.7 |         97.7 |      65.5 |
| Indian          |       77.9 |         98.2 |      64.8 |
| Black           |       90.6 |         97.2 |      62.4 |
| White           |       79.9 |         97   |      64.9 |
| Middle Eastern  |       75.6 |         98.4 |      63.4 |
| Latino_Hispanic |       65.1 |         97.8 |      64.4 |
| Southeast Asian |       66.6 |         97.3 |      63   |

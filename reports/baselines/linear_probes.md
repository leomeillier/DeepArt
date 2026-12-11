# Linear probes on frozen embeddings

| backbone       | task   | protocol             |   test_top1 |   test_top5 |   test_macro_f1 |
|:---------------|:-------|:---------------------|------------:|------------:|----------------:|
| dinov3         | artist | split                |         0.6 |         0.8 |             0.5 |
| clip           | artist | split                |         0.6 |         0.8 |             0.5 |
| dinov2         | artist | split                |         0.5 |         0.8 |             0.4 |
| vit-supervised | artist | split                |         0.5 |         0.7 |             0.4 |
| dinov3         | style  | split                |         0.6 |         1.0 |             0.6 |
| clip           | style  | split                |         0.6 |         1.0 |             0.6 |
| dinov2         | style  | split                |         0.6 |         0.9 |             0.6 |
| vit-supervised | style  | split                |         0.6 |         0.9 |             0.6 |
| clip           | style  | split_unseen_artists |         0.5 |         0.9 |             0.4 |
| dinov3         | style  | split_unseen_artists |         0.5 |         0.9 |             0.4 |
| dinov2         | style  | split_unseen_artists |         0.4 |         0.9 |             0.4 |
| vit-supervised | style  | split_unseen_artists |         0.4 |         0.8 |             0.4 |

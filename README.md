# Ottenheimer rodent VP import

Paper: [Ottenheimer et al., Science Advances 2025](https://doi.org/10.1126/sciadv.adp3059). Source [GSE262729](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE262729), author code [VP-RNA](https://github.com/djottenheimer/VP-RNA/tree/a565f4a44012db9f6a7dfa8a8794eb49bb6b4633).

The stage workflow downloads the original six VP libraries, verifies GEO titles/species/tissue, excludes both NAc libraries, preserves all source counts and feature IDs, records SHA256 hashes and validates round-trip H5ADs. It captures the supplementary inventory to identify any author annotation files. The count/mitochondrial candidate QC flag is not the final author QC (ribosomal filtering, scVI/SOLO and MapMyCells are not reproduced yet). No published annotation or embedding is fabricated. No Pages publication until annotation provenance, counts and release size have been checked.

Mouse HS/CS/HL/CL are four distinct six-mouse pools, one reaction each. The two rat VP libraries are technical replicates of the same four-rat pool; sex is mixed and cannot be assigned to individual nuclei. Rat chow duration is not specified. Diet comparisons are descriptive, not independent animal-level inference. Keep original Yang/Fang mouse and Ottenheimer mouse as separate study-specific datasets. Do not merge mouse labels or normalize across studies without justification.


Dedicated data host for [VPViz](https://github.com/KravitzLab/VPViz). The original successful staging run is [here](https://github.com/KravitzLab/VPViz-data/actions/runs/48904326714). This repository repeats that lossless staging independently. No annotated data release or Pages deployment is asserted yet.

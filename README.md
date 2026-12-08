# Interpreting adversarial evidence in risk-based assurance of complex models

Analysis code for the worked example (Section 5) of:

> Di Francesco, D. (2026). *Interpreting adversarial evidence in risk-based assurance of complex models.*

The example compares two small neural networks that screen inspection data (accept or reject an indication from two measured features, with sizing error in each). It shows that:

1. **Ranking models by robustness need not match their reliability.**
   
2. **Adversarial testing requires it's 'quality' of search characterised to update a reliability estimate.**

## Repository structure

```
.
├── Project.toml                      # Julia environment
├── Manifest.toml                     # exact package versions used for the paper
├── scripts/
│   ├── adversarial_reliability.jl    # trains both models, runs all analyses, writes outputs/
│   └── figures.R                     # draws Figures 5 and 6 from outputs/plot_data/
└── outputs/
    ├── table_5.md                    # Table 5 of the paper
    ├── summary.csv                   # robustness and reliability summary for both models
    ├── search_power.csv              # posterior summaries of p_fail for each search reach
    └── plot_data/                    # data behind the figures
```

## Reproducing the results

**Requirements:** Julia (tested with 1.XX) and R with `ggplot2` (for the figures only).

From the repository root:

```bash
# 1. Install the exact package versions used in the paper
julia --project=. -e 'using Pkg; Pkg.instantiate()'

# 2. Train both models and run the analysis (writes to outputs/)
julia --project=. scripts/adversarial_reliability.jl

```

All random number generators are seeded, so results should match the paper.

## Citation

If you use this code, please cite the paper (above) and this archived version:

> Di Francesco, D. (2026). Analysis code for: 'Interpreting adversarial evidence in risk-based assurance of complex models'. Zenodo. https://doi.org/10.5281/zenodo.XXXXXXX

## Acknowledgements

This work was supported by The Alan Turing Institute under Lloyd’s Register Foundation grant ATI/100004.

This work was funded by Lloyd’s Register Foundation. The Foundation is an independent global charity that supports research, innovation, and education to make the world a safer place. Its mission is to use the best evidence and insight to help the global community focus on tackling the world’s most pressing safety and risk challenges. 

The Foundation’s funding is primarily focused on ensuring that the safety of people remains at the heart of advances in data-centric engineering.

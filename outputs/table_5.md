|                                              | **Model A**              | **Model B**                                                |
|:---------------------------------------------|:-------------------------|:-----------------------------------------------------------|
| Hidden layers                                | 2 × 16, ReLU             | 1 × 32, tanh                                               |
| Training data                                | as measured in operation | additional error of standard deviation 0.5 in each feature |
| Robustness at the reference case, ρₓ(x̄)      | 0.46                     | 1.81                                                       |
| ρₓ(x) over x \~ D: mean (standard deviation) | 0.46 (0.14)              | 1.80 (0.85)                                                |
| p\_fail, direct Monte Carlo, N\_MC = 10⁶     | 3.1 × 10⁻⁴               | 1.7 × 10⁻²                                                 |

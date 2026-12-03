|                                                                | **Model A**                    | **Model B**                                                |
|:---------------------------------------------------------------|:-------------------------------|:-----------------------------------------------------------|
| Hidden layers                                                  | 2 × 16, ReLU                   | 1 × 32, tanh                                               |
| Training data                                                  | as measured in operation       | additional error of standard deviation 0.5 in each feature |
| Robustness at the reference case, ρₓ(x̄)                        | 0.38                           | 1.81                                                       |
| ρₓ(x) over x \~ D: mean (standard deviation)                   | 0.38 (0.12)                    | 1.84 (0.82)                                                |
| p\_fail, direct Monte Carlo, N = 10⁶ (95% confidence interval) | 6.7 × 10⁻⁴ (6.2 to 7.2 × 10⁻⁴) | 1.5 × 10⁻² (1.46 to 1.51 × 10⁻²)                           |
| Starts reaching a failure, k of N = 200, at r = 2              | 18                             | 93                                                         |
| p\_fail given k: posterior median (90% credible interval)      | 4.1 × 10⁻⁴ (1.9 to 8.2 × 10⁻⁴) | 1.8 × 10⁻² (1.3 to 2.6 × 10⁻²)                             |

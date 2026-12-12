# Simulated Likelihood Inference for Stochastic Volatility Models using Continuous Particle Filtering

> Implementation of the SV-GARCH particle filter and continuous-in-parameters likelihood estimation, with maximum likelihood on S&P 500 data.

![Filtered daily volatility of the S&P 500, 2000-2008: SV-GARCH vs GARCH](images/04_filtered_vol_2000-2008.png)

*Filtered daily volatility of the S&P 500 (2000–2008): SV-GARCH (continuous particle filter, MLE parameters) vs GARCH(1,1), with $|y_t|$ in grey. Generated in `notebooks/04_mle_sp500.ipynb`.*

Group project on stochastic volatility tracking through particle filtering.

This project is based on the research article:

> Pitt, M. K., Malik, S. and Doucet, A. (2014). Simulated likelihood inference for stochastic volatility models using continuous particle filtering. *Annals of the Institute of Statistical Mathematics*, 66(3), 527–552.
> DOI: https://doi.org/10.1007/s10463-014-0456-y
> Preprint (WRAP): http://wrap.warwick.ac.uk/63220/1/WRAP_Pitt_9971334-ec-080914-aism-d-13-00049final.pdf

We implement a particle filter for the SV-GARCH model, the continuous-in-parameters likelihood estimate described in the second part of the article, and likelihood maximization on real data (S&P 500).

## Model: SV-GARCH

$$
\begin{aligned}
y_t &= \sqrt{v_t}\,\epsilon_t, \\
v_{t+1} &= \gamma + \alpha\,v_t + \beta\,v_t\,\zeta_t^2, \qquad v_0 = \frac{\gamma}{1-\alpha-\beta}, \\
\zeta_t &= \phi\,\epsilon_t + \sqrt{1-\phi^2}\,\xi_t, \qquad \epsilon_t,\ \xi_t \overset{\text{i.i.d.}}{\sim} \mathcal{N}(0,1),
\end{aligned}
$$

with $\gamma>0$, $\alpha,\beta\ge 0$, $\alpha+\beta<1$, $0\le\phi\le 1$ and $\theta = (\gamma,\alpha,\beta,\phi)$. The latent state is the variance $v_t$, and the observation density is $p(y_t \mid v_t) = \mathcal{N}(0, v_t)$. The case $\phi = 1$ is the GARCH(1,1), whose likelihood is exact; for $\phi < 1$ the variance is a latent stochastic process, and the likelihood $\ell_T(\theta)$ is estimated with the (continuous) particle filter.

### Data Used
**S&P 500** – daily index prices (`^GSPC`), downloaded with `yfinance` over the periods set in `src/sv_pf/config.py`.

---

## Environment and Dependencies

```bash
# Clone the repo, set up the environment, and install the local package
git clone git@github.com:Youssef-Aloulou/StochasticVolatility.git
cd StochasticVolatility
conda env create -f environment.yml

# Activate the environment
conda activate sv-pf

# Install the sv_pf package
pip install -e .

# Check that the main dependencies import correctly
python -c "import sv_pf, particles; print('OK')"
```

## Data
The data are daily closing prices of the S&P 500 index (`^GSPC`), downloaded from Yahoo Finance with `yfinance` (adjusted for dividends and splits).

Five periods are used. Four come from the empirical section of Pitt, Malik and Doucet (2014), so our estimates can be compared with the article's tables. The last one is our own choice.

| Name | Period | Article reference | Why this period |
|---|---|---|---|
| `1982-1989` | 02/02/1982 – 29/12/1989 | Table 6, Figure 2 | Main period of the article; contains a large shock around the middle of the sample |
| `1995-2003` | 16/05/1995 – 24/04/2003 | Table 7, Figure 3 | Covers the late 1990s and the dot-com period |
| `2000-2008` | 19/12/2000 – 12/12/2008 | Table 8, Figure 4 | Covers the dot-com aftermath and the 2008 financial crisis |
| `1987-2011` | 31/03/1987 – 13/01/2011 | Table 9, Figure 5 | Longest series in the article, which also includes the 1987 crash |
| `2000-2020` | 01/01/2000 – 31/12/2020 | Not in the article | Our own test period: longer sample to check the stability of the estimator. Not directly comparable with the article's tables |

The periods are defined in `src/sv_pf/config.py` (`PERIODS`). To download them all:

```bash
# Download the S&P 500 daily prices for every period in PERIODS (one CSV per period in data/raw/)
python -m sv_pf.data

# Compute daily log-returns y_t = 100 * log(C_t / C_{t-1}) for every period in PERIODS (one CSV per period in data/processed/)
python -m sv_pf.preprocess

```

Files are saved in `data/raw/` as `sp500_<name>.csv` (for example `data/raw/sp500_1982-1989.csv`). They are not versioned.


## Results

$\hat{\theta}_T = \arg\max_\theta \hat{\ell}_T(\theta)$ by **BFGS** on the continuous particle filter ($N = 500$ as in the article), with standard errors from the **OPG**. The benchmark is the **GARCH(1,1)** ($\phi = 1$, exact likelihood), which gives a likelihood-ratio test $\text{LR} = 2\,(\hat{\ell}_{\text{SV-GARCH}} - \ell_{\text{GARCH}})$.

**Simulated data** (article's Table 5: $T = 2000$, 5 datasets)

| | True | Ours: mean (sd) | Article |
|---|---|---|---|
| $\gamma$ | 0.010 | 0.018 (0.005) | 0.014 |
| $\alpha$ | 0.925 | 0.913 (0.017) | 0.921 |
| $\beta$  | 0.069 | 0.071 (0.017) | 0.070 |
| $\phi$   | 0.500 | 0.64 (0.20)   | 0.42  |

The true parameters are recovered; $\phi$ is the least precise, as in the article.

**S&P 500: log-likelihood and LR test vs GARCH**

| Period | $T$ | $\hat{\ell}_T$ SV-GARCH (ours) | $\hat{\ell}_T$ SV-GARCH (article) | $\ell_T$ GARCH (ours) | LR (ours) | LR (article) |
|---|---|---|---|---|---|---|
| 1982–1989 | 2000 | −2633.8 | −2632.5 | −2740.4 | 213 | 211 |
| 1995–2003 | 1999 | −3044.4 | −3045.5 | −3075.6 | 62  | 58  |
| 2000–2008 | 2006 | −2859.9 | −2844.3 | −2879.1 | 38  | 130 |
| 1987–2011 | 6000 | −8151.4 | −8147.0 | −8320.0 | 337 | 342 |
| 2000–2020 | 5283 | −7192.2 | –       | −7293.8 | 203 | –   |

**S&P 500: SV-GARCH estimates** (OPG standard errors in parentheses)

| Period | $\hat\gamma$ | $\hat\alpha$ | $\hat\beta$ | $\hat\phi$ |
|---|---|---|---|---|
| 1982–1989 | 0.061 (0.013)  | 0.703 (0.032) | 0.240 (0.019) | 0.004 (0.638) |
| 1995–2003 | 0.0086 (0.0033) | 0.890 (0.013) | 0.109 (0.012) | 0.023 (0.549) |
| 2000–2008 | 0.0076 (0.0018) | 0.892 (0.015) | 0.108 (0.015) | 0.086 (0.770) |
| 1987–2011 | 0.0096 (0.0016) | 0.863 (0.007) | 0.135 (0.007) | 0.047 (0.156) |
| 2000–2020 | 0.0116 (0.0017) | 0.823 (0.011) | 0.177 (0.012) | 0.001 (0.378) |

- LR $\gg 3.84$ ($\chi^2(1)$ at 5%) on every period, so **GARCH is rejected**.
- $\hat{\phi} \approx 0$: today's return does not drive tomorrow's variance, so volatility behaves as a **latent stochastic process**.
- 2000–2008: even the *exact* GARCH log-likelihood differs from the article's by about 30 points, which points to different price data rather than to the method.

Full results (including AIC/BIC) are in `results/mle_sp500.csv`.

## TODO

| # | Task | Where | Owner |
|---|---|---|---|
| 1 | Data pipeline: S&P 500 datasets (download with `yfinance` over the article's periods) and computation of the daily log-returns; GitHub repository setup and management | `src/sv_pf/config.py`, `src/sv_pf/data.py`, `src/sv_pf/preprocess.py`, `notebooks/01_preprocessing.ipynb` | Younes |
| 2 | SV-GARCH particle filter **Appendix B : Particle filter estimation of SV-GARCH model** (from scratch, no `particles`): estimate $\ell(\theta)$ at fixed $\theta$ with a standard bootstrap filter | `notebooks/03_sv-garch.ipynb` (importable from `src/sv_pf/svgarch_pf.py`) | Youssef |
| 3 | Smooth likelihood: same filter with continuous resampling, so $\theta \mapsto \ell(\theta)$ is smooth | `notebooks/03_sv-garch.ipynb` (`continuous=True`) | Youssef |
| 4 | MLE on the S&P 500 (BFGS on the continuous filter), comparison with the article | `notebooks/04_mle_sp500.ipynb`, `src/sv_pf/mle.py` | Marius |
| 5 | Report and results (AIC/BIC vs. the article) | `README.md` / report | Youssef, Younes, Rou, Marius |

**Already done:** SV / SVL / SVLJ models (with `particles`) and simulations (`notebooks/02_simulation_sv.ipynb`), SV-GARCH simulation (`notebooks/03_sv-garch.ipynb`).

## Authors

- Youssef Aloulou
- Younes Oudina
- Rou SENGHAK
- Marius Calaque
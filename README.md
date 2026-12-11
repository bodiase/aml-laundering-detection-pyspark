# Laundering the Arbitrage Way: Currency Timing in Illicit Transactions

**Big data analysis of 179.7 million bank transfers in PySpark, and a Spark MLlib model that ranks transfers for anti-money-laundering (AML) review.**

Final team project for QST843 Big Data Analytics for Business, Boston University Questrom School of Business (Fall 2026).

---

## The business problem

Banks must find a very small number of laundering transactions among millions of legitimate ones, and every alert a monitoring system raises has to be reviewed by an analyst. In this dataset only **0.13%** of transfers are labeled laundering (about 1 in 800), so the practical question is not just *what laundering looks like* but **which transfers analysts should review first**.

We started with the hypothesis that launderers exploit currency conversion and exchange-rate movements ("arbitrage"), then tested payment format, timing, transaction size, bank relationships and account behavior, and finally combined the strongest signals into a detection model.

## Data

| Source | What it is | Size |
|---|---|---|
| [IBM Transactions for Anti-Money Laundering (HI-Large)](https://www.kaggle.com/datasets/ealtman2019/ibm-transactions-for-anti-money-laundering-aml) | Synthetic, fully labeled bank transfers from a multi-agent simulation (Aug 2022 – Jan 2023) | 179.7M rows, ~16 GB CSV |
| [U.S. Treasury Reporting Rates of Exchange](https://fiscaldata.treasury.gov/datasets/treasury-reporting-rates-exchange/treasury-reporting-rates-of-exchange) | Official quarterly exchange rates, used to convert every amount to USD with the rate in force on each day | < 1 MB |

The raw data is not included in this repository because of its size; both sources are free to download from the links above.

## Approach

**1. Pipeline (PySpark on a Google Cloud Dataproc cluster)**
- Loaded the 16 GB CSV with a declared schema (no `inferSchema`), keeping bank IDs as text.
- Converted the CSV to Parquet once and cached the clean table for every question.
- Built a 2,310-row daily exchange-rate lookup (one rate per currency per day) and **broadcast** it to every worker, so the join with 179.7M rows avoided a large shuffle.
- Removed 150 exact duplicates and added USD amounts, hour of day, weekend and cross-currency flags.

**2. Exploratory analysis (18 questions, Spark DataFrames and Spark SQL)**
- Part A: base rates by currency, conversion, volatility, hour, weekday, size and payment format.
- Part B: re-tested every pattern **within ACH** (the dominant payment format) to separate real signals from payment-format mix, then looked at account behavior, structuring and bank relationships.

**3. Detector (Spark MLlib)**
- Logistic regression pipeline (`RFormula` → `StandardScaler` → `LogisticRegression`), tuned with `TrainValidationSplit`.
- **Date-based split:** trained on days before 7 Oct 2022, tested on the following month.
- Training set rebalanced (all laundering + 2% of normal transfers); **test set kept the real 0.14% laundering rate**.
- Judged by PR AUC and recall at a fixed review budget, because ROC AUC looks good even when precision is tiny.

## Key findings

- **Our first hypothesis failed:** none of the 2.8 million cross-currency transfers is labeled laundering.
- **Payment format dominates:** ACH carries **88.3%** of laundering, at about **7 times** the average rate. ACH transfers between two different banks reach **8.2 times** the average.
- **Timing holds even within ACH:** weekends are about **2.2–2.3 times** riskier than weekdays, and business hours are riskier than nights.
- **Currency still matters within ACH:** the Ruble, UK Pound, Yen and Euro have the highest laundering rates.

![Laundering lift by currency and hour](images/chart08.png)

- **Account behavior adds signal:** **54%** of accounts that use two currencies are involved in at least one laundering transaction, compared with **8%** of single-currency accounts. Money changes currency *across* transfers, not within one.
- **No structuring found:** laundering is no more concentrated just below \$10,000 than normal activity.
- **Data caveat:** after 5 Nov 2022 ordinary activity almost stops while laundering continues, so the model uses only the 97 full-activity days.

## Detector results

Reviewing the **top 5%** of transfers ranked by the model catches about **68%** of laundering, compared with about 5% for random review (19% at a 1% budget, 87% at 10%).

![How much laundering a review team catches with the model](images/chart18.png)

- Test ROC AUC 0.95 (train and test nearly identical, so no overfitting).
- Test PR AUC 0.0205, about 15 times better than random.
- Precision stays low (about 1 in 54 reviewed transfers at the 5% budget), so the model **prioritizes** analyst work rather than replacing it.

## Recommendations

- Use cross-bank ACH as the first filter, then rank alerts with the model and size the review budget to the team.
- Add account-level features such as currency mix and number of senders.
- Use currency as a secondary risk weight, not a rule.
- Validate on real, labeled bank data before any operational use.

## Limitations

- The data is synthetic: patterns reflect IBM's simulator, not real launderers.
- Findings are associations, not causes.
- Bitcoin transfers have no Treasury rate, so they are excluded from USD comparisons and from the model.
- The model was tested on one month of data and only logistic regression was tried.

## Repository contents

| File | Description |
|---|---|
| `QST7-Laundering-the-Arbitrage-Way-Currency-Timing-in-Illicit-Transactions.ipynb` | Full project notebook: cleaning, 18 analysis questions, 18 charts, MLlib detector, challenges, conclusions |
| `images/` | Charts used in this README |

## How to reproduce

1. Download `HI-Large_Trans.csv` from Kaggle and the Treasury exchange-rate CSV (save it as `Exchange_Rate.csv`).
2. Upload both to `gs://<your-bucket>/aml/raw/`.
3. Open the notebook on a Google Cloud Dataproc cluster with the PySpark kernel and run all cells. The first run converts the CSV to Parquet and builds the clean table; later runs reuse both.

**Tools:** PySpark, Spark SQL, Spark MLlib, Google Cloud Dataproc, Google Cloud Storage, pandas, matplotlib.

## Team

Team 7: Abhi Jindal (project manager), Bill Odiase, Daaksha Arun, Jason Nguyen, Junqi Fang

## My contribution

This was a team project, and every member contributed to the analysis in the notebook. My main contributions were:

- **Data pipeline:** helped configure the PySpark pipeline on our Google Cloud Dataproc cluster, including loading the 16 GB CSV with a declared schema, converting it to Parquet once (with a check that skips the conversion on later runs), building the 2,310-row daily exchange-rate lookup and broadcasting it to every worker, and building and caching the clean table (removing duplicates and adding USD amounts, hour of day and weekend flags).
- **Question 3: Are laundering transactions more likely to involve a currency conversion?** Designed and built this analysis in PySpark and Spark SQL, comparing laundering rates for cross-currency vs. same-currency transfers and breaking cross-currency transfers down by currency pair (with a minimum transaction count per pair). This produced one of the project's key findings: none of the 2.8 million cross-currency transfers is labeled laundering, which disproved our original hypothesis and redirected the analysis toward payment format and account behavior.
- **Question 11: Do currency and hour of day combine into higher laundering risk?** Designed and built a currency × hour analysis of laundering lift, masking cells with too few transactions so small groups don't produce unreliable rates, and visualized it as a heatmap (Chart 8, shown above). It showed the riskiest currencies are riskiest during business hours, with the UK Pound peaking around midday.

I also helped revise the notebook's written sections and presented the data, business problem and PySpark pipeline in the final presentation.

## License

Code in this repository is released under the [MIT License](LICENSE). The data belongs to its original sources (IBM, under CDLA-Sharing 1.0, and the U.S. Treasury, public domain).

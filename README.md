# Predicting Consumer Complaint Disputes (CFPB)

Which consumer complaints are likely to escalate into a formal dispute? This project builds classification models on the CFPB Consumer Complaint Database to score each complaint's dispute risk at closure, identify what drives escalation, and show how risk-based triage could focus review effort.

*MS Business Analytics capstone, Carl H. Lindner College of Business, University of Cincinnati.*

---

## Business problem

When a financial company closes a consumer complaint, the consumer can formally dispute the response through the Consumer Financial Protection Bureau (CFPB). Disputes bring review costs, regulatory attention and damage to the customer relationship. Companies typically handle all complaints the same way, without knowing which ones are likely to escalate.

**Goal:** predict the probability that a complaint will be disputed, so the highest-risk cases can be routed for extra review before closure.

## Data

- **Source:** [US Consumer Finance Complaints (Kaggle)](https://www.kaggle.com/datasets/kaggle/us-consumer-finance-complaints), an extract of the [CFPB Consumer Complaint Database](https://www.consumerfinance.gov/data-research/consumer-complaints/)
- **Size:** 555,957 complaints, Dec 2011 – Apr 2016, one row per complaint
- **Target:** `consumer_disputed?`, Yes = 20.2% (about a 4:1 class imbalance)

### Data preparation

| Step | Rows | Why |
|---|---|---|
| Raw data | 555,957 | |
| Drop censored outcomes ("In progress", "Untimely response") | | Dispute rates of 0.00% and 0.07%: the "No" label is not a real outcome |
| Drop legacy labels ("Closed with relief / without relief") | **526,191** | Last used in May / Sep 2012; can't be mapped onto the monetary / non-monetary labels that replaced them |
| Keep complaints with a consumer narrative | **66,275** | Text is required for NLP features |

The narrative subset disputes at **23.5%** vs **20.3%** for all complaints after exclusions, because narratives are only published when the consumer consents. Results describe complaints that have narratives.

## Approach

1. **EDA:** dispute rates by response type, product, time and narrative length
2. **Text cleaning:** strip CFPB redaction tokens (`XXXX`) and normalize dollar amounts (`{$1,200.00}` → `dollaramount`)
3. **Split:** stratified 80/20 train/test, done *before* any feature fitting to prevent leakage
4. **Features** (fit on training data only):
   - TF-IDF on narratives: unigrams + bigrams, stop words removed, `min_df=5`, sublinear TF
   - One-hot encoded categoricals: product, company response, timeliness, submission channel
   - Scaled narrative word count
5. **Models:** Logistic Regression, Decision Tree, Random Forest, XGBoost, all with class-imbalance weighting
6. **Evaluation:** ROC-AUC, PR-AUC, F1, plus a business operating point (flag the top X% highest-risk complaints)

## Key findings

*All charts are in the notebooks: EDA charts in `01_eda.ipynb`, model charts in `02_modeling.ipynb`.*

### 1. Company response is the biggest lever

Complaints closed with **monetary relief are disputed 11.0%** of the time vs **22.4% for explanation-only** closures, which make up most of all closures. This is an **association, not proven causation**: relief may go to clear-cut cases that were less likely to be disputed anyway.

### 2. Complaint volume ≠ dispute risk

Mortgage complaints are both the largest category and disputed above average, which makes mortgage servicing the biggest opportunity for reducing disputes.

### 3. Dispute rates stayed stable while volume grew

The stable rate supports using a random (rather than time-based) train/test split.

### 4. The narrative carries signal

Disputed complaints have longer narratives on average.

## Model results

Held-out test set (13,255 complaints), 10,019 features (10,000 TF-IDF terms + 18 one-hot + word count):

| Model | ROC-AUC | PR-AUC | F1 (0.5 cutoff) |
|---|---|---|---|
| **Random Forest** | **0.671** | **0.396** | 0.379 |
| Logistic Regression | 0.649 | 0.366 | 0.413 |
| XGBoost | 0.647 | 0.373 | 0.403 |
| Decision Tree | 0.606 | 0.308 | 0.380 |

- **All models beat random (AUC 0.5), but modestly.** Random Forest ranks a random disputed complaint above a random non-disputed one 67% of the time.
- **Random Forest leads by about 2 points;** Logistic Regression and XGBoost are effectively tied. One train/test split can't establish that the gap is reliable, so cross-validation is a planned next step.
- **A simple linear model is close behind the ensembles,** which suggests performance is limited more by the data than by the algorithm. Disputes depend partly on things the data doesn't capture.
- **PR-AUC 0.396 vs a 0.235 baseline:** about 1.7× better than random at finding disputes.
- **Random Forest has the best AUC but the lowest F1.** F1 depends on the arbitrary 0.5 cutoff, which is why the triage analysis below uses a business-driven cutoff instead.

### Business operating point: risk-based triage

If the complaints team can give extra review to a fixed share of cases, ranking complaints by the best model's (Random Forest) score concentrates disputes in the flagged group:

| Review capacity | Disputes caught | Precision | Lift vs. random |
|---|---|---|---|
| Top 10% | 20.0% | 46.9% | 2.00× |
| Top 20% | 34.7% | 40.8% | 1.74× |
| Top 30% | 47.6% | 37.3% | 1.59× |
| Top 50% | 67.8% | 31.9% | 1.36× |

Reviewing the riskiest 20% of complaints catches **35% of all disputes at 41% precision**, 1.74× the 23.5% base rate. In the top 10%, nearly half the complaints are disputed. Reviewing more catches more disputes, but with diminishing returns.

### What drives disputes

*(XGBoost gain importance.)* The four company-response categories are the top four features by a wide margin, so **how a complaint is closed matters more than what it's about**, and that's a choice the company controls. Below them, narrative terms add signal: credit-bureau names (Equifax, TransUnion), "FCRA" (Fair Credit Reporting Act), and procedural language such as "letter telling" and "violation".

## Recommendations

1. **Risk-scored triage:** route the top-scored complaints to senior handlers before closure.
2. **Rethink explanation-only closures** on high-risk cases, e.g. pilot non-monetary relief.
3. **Validate causally before scaling:** run an A/B test (enhanced vs. standard response on matched high-risk complaints) to separate the effect of the response from case difficulty.

## Limitations

- **Scores at closure, not intake:** company response is a top feature but is only known when the complaint is closed.
- **Consent-based subset:** narratives exist only where consumers consented to publication, so findings describe that population.
- **Discontinued field:** the CFPB stopped publishing the dispute field in 2017. The method transfers to modern outcomes such as repeat complaints.
- **No customer history** in public data, which a production system would have.
- **Untuned hyperparameters, single split:** settings are reasonable defaults, not optimized.

## Next steps

- Stratified k-fold cross-validation with confidence intervals
- Separate intake-time (text + product + channel) and closure-time models
- Add `issue` (and possibly `company`) as features
- Hyperparameter tuning (Optuna) and SHAP explanations
- Sentence embeddings or topic features in place of TF-IDF

## How to run

```bash
git clone https://github.com/<your-username>/<repo-name>.git
cd <repo-name>
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

1. Download `consumer_complaints.csv` from [Kaggle](https://www.kaggle.com/datasets/kaggle/us-consumer-finance-complaints) into `data/`.
2. Run `01_eda.ipynb`. It produces the EDA charts and saves `data/nlp_frame.pkl`.
3. Run `02_modeling.ipynb`. Training takes a few minutes.

## Repository structure

```
├── 01_eda.ipynb          # data prep, exclusions, EDA charts
├── 02_modeling.ipynb     # features, 4 models, evaluation, triage analysis
├── data/                 # CSV + intermediate files (not committed)
├── requirements.txt
└── README.md
```

## Use of AI

Code was developed and validated with Claude as a coding and learning assistant. I directed the analysis questions, validated outputs, and studied each step.

# 💳 Credit Card Approval with Genetic-Algorithm Feature Selection

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white) ![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?logo=scikitlearn&logoColor=white) ![Pandas](https://img.shields.io/badge/Pandas-150458?logo=pandas&logoColor=white) ![Jupyter](https://img.shields.io/badge/Jupyter-F37626?logo=jupyter&logoColor=white)

Predicts credit card approval and uses a **genetic algorithm** to choose which applicant features to keep, instead of picking them by hand.

## 📊 Results

* 438,557 applications joined with 1,048,575 monthly credit records → **777,715 labelled rows**.
* The genetic algorithm searches over feature subsets and keeps the one that gives the best validation score.
* Decision Tree, KNN, MLP and Random Forest are compared on the selected features.

## ⚙️ How it works

1. Merge `application_record.csv` with `credit_record.csv` and label clients as good or bad payers from their
   overdue history.
2. Encode categoricals, scale, split.
3. **Genetic algorithm:** each individual is a binary mask over the features; fitness = model score on the masked
   features; selection, crossover and mutation over several generations.
4. Train and compare the classifiers on the best feature mask.

## 📁 Data

Download [Credit Card Approval Prediction](https://www.kaggle.com/datasets/rikdifos/credit-card-approval-prediction)
and put `application_record.csv` and `credit_record.csv` in `data/`.

## 🚀 Run it

```bash
pip install pandas numpy matplotlib seaborn scikit-learn jupyter
jupyter notebook "Credit_Card_Approval_Genetic_Algorithm.ipynb"
```

---

Built by **Zeyad Tantawy** · [LinkedIn](https://www.linkedin.com/in/zeyad-tantawy-6a5859314/) · [GitHub](https://github.com/Zeyad-Tantawy1)

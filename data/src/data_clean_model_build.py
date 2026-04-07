import pandas as pd
from scipy.stats import stats
import numpy as np
from smartiqr import analyze_iqr
import matplotlib.pyplot as plt
from scipy.stats import ttest_ind
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, accuracy_score, classification_report, roc_auc_score
from mlxtend.frequent_patterns import apriori, association_rules
import os
import joblib

# load data
df = pd.read_csv(r"E:\VISHAKHA PYTHON ALL IMPORTANT DATA VERY IMPORTANT DATA\Vishakha ml small project\retail_ai_project\data\raw\customer_profile_with_products.csv")

# toal na, null columns sum
print(df.isna().sum())

# Basic stats before income
num_cols = ["age", "income", "tenure_months", "total_orders", "avg_order_value", "total_spend"]
print("\n===BEFORE CLEANING STATS====")
print("\n Mean:\n", df[num_cols].mean())
print("\n Median:\n", df[num_cols].median())
print("\n Mode :\n", df[num_cols].mode().iloc[0])
print("\n Stdv: \n", df[num_cols].std())
print("\n Variance :\n", df[num_cols].var())

# cleaning part of categorical columns
df["gender"] = df["gender"].astype(str).str.strip().str.lower()
df["gender"] = df["gender"].replace({
    "m": "male",
    "f": "female",
    "": np.nan,
    "nan": np.nan
})
df["gender"] = df["gender"].fillna(df["gender"].mode()[0])
print(df["gender"].value_counts())

df["city"] = df["city"].astype(str).str.strip().str.lower()
df["city"] = df["city"].replace({
    "pun": "pune",
    "mum": "mumbai",
    "bengaluru": "bangalore",
    "delhi ": "delhi",
    "": np.nan,
    "nan": np.nan
})
df["membership_type"] = df["membership_type"].astype(str).str.strip().str.lower()
df["city"] = df["city"].fillna(df["city"].mode()[0])
print(df["city"].value_counts())

df["membership_type"] = df["membership_type"].replace({
    "": np.nan,
    "nan": np.nan
})
df["membership_type"] = df["membership_type"].fillna(df["membership_type"].mode()[0])

# fill missing values
num_fill_cols = ["age", "income", "tenure_months", "total_orders", "avg_order_value", "total_spend"]
for col in num_fill_cols:
    df[col] = df[col].fillna(df[col].median())

# find iqr in numerical columns
result = analyze_iqr(df["tenure_months"])
print("your total result is : ", result)

order = analyze_iqr(df["total_orders"])
print("your total order iqr is :", order)

avg = analyze_iqr(df["avg_order_value"])
print("your total avg iqr is : ", avg)

spend = analyze_iqr(df["total_spend"])
print("your spend iqr is :", spend)

income = analyze_iqr(df["income"])
print("your income iqr is : ", income)

# removed iqr
for col in num_cols:
    q1 = df[col].quantile(0.25)
    q3 = df[col].quantile(0.75)
    iqr = q3 - q1
    upper = q3 + 1.5 * iqr
    lower = q1 - 1.5 * iqr
    df[col] = np.where(df[col] < lower, lower, df[col])
    df[col] = np.where(df[col] > upper, upper, df[col])

# dof
for col in num_cols:
    dof = len(df[num_cols]) - 1
    print(f"your dof {col} is : ", dof)

# pareto method
pareto_col = ["total_spend", "tenure_months", "age", "total_orders"]

for col in pareto_col:
    upper = df[col].quantile(0.95)
    before_max = df[col].max()
    df[col] = np.where(df[col] > upper, upper, df[col])
    after_max = df[col].max()
    print(f"{col} | cap@95%: {upper:.2f} | before_max :{before_max:.2f}-> after max {after_max:.2f}")

# split groups hypothesis testing
normal = df[df["membership_type"] == "normal"]["income"]
premium = df[df["membership_type"] == "premium"]["income"]

normal = normal.dropna()
premium = premium.dropna()

t_stat, p_value = ttest_ind(normal, premium)

print("T-stat:", t_stat)
print("P-value:", p_value)

# conditional probability
milk_buyers = df[df["milk"] == 1]
prob_milk_bread = (milk_buyers["bread"] == 1).mean()
print("p(Bread | milk ) : ", prob_milk_bread)

veg_buyers = df[df["vegetables"] == 1]
prob_diapers_veg = (veg_buyers["diapers"] == 1).mean()
print("p(vegetables | diapers ): ", prob_diapers_veg)

beer_cus = df[df["beer"] == 1]
prob_beer_wine = (beer_cus["wine"] == 1).mean()
print("p(beer|wine) is :  ", prob_beer_wine)

# encoding
df = pd.get_dummies(df, columns=["gender", "city", "membership_type"], drop_first=True)
print("\n After encoding : ")
print(df.head())
print(df.columns)

# ---------------------------------------------------
# CLEAN FEATURE SET FOR APP + MODEL
# ---------------------------------------------------
feature_cols = ["tenure_months", "income", "total_orders", "gender_male", "avg_order_value"]
numeric_cols = ["tenure_months", "income", "total_orders", "avg_order_value"]

# scaling only app/model numeric columns
scaler = StandardScaler()
df[numeric_cols] = scaler.fit_transform(df[numeric_cols])

print("scalling apply only numeric columns : ")
print(df[feature_cols].head())

# ---------------------------------------------------
# MODEL FOLDER READY
# ---------------------------------------------------
model_folder = r"E:\VISHAKHA PYTHON ALL IMPORTANT DATA VERY IMPORTANT DATA\Vishakha ml small project\retail_ai_project\data\models"
os.makedirs(model_folder, exist_ok=True)
print("models folder is ready")

joblib.dump(feature_cols, os.path.join(model_folder, "feature_cols.pkl"))
print("feature columns saved")

joblib.dump(scaler, os.path.join(model_folder, "scaler.pkl"))
print("scaler saved")

# ---------------------------------------------------
# LOGISTIC REGRESSION
# ---------------------------------------------------
x = df[feature_cols]
products = ["bread", "butter", "milk", "ghee", "beer", "wine", "vegetables", "diapers"]

result = []

for product in products:
    print("\n" + "=" * 60)
    print(f"model for : {product.upper()}")
    print("=" * 60)

    y = df[product]

    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=0.2, random_state=42, stratify=y
    )

    model = LogisticRegression(max_iter=1000, class_weight="balanced")
    model.fit(x_train, y_train)
    print(f"{product} model train successfully")

    predict = model.predict(x_test)
    prob = model.predict_proba(x_test)[:, 1]

    cm = confusion_matrix(y_test, predict)
    acc = accuracy_score(y_test, predict)
    roc_value = roc_auc_score(y_test, prob)

    print("confusion matrix is :\n", cm)
    print("your accuracy score of model is :", acc)
    print("\n your probability is :", prob[:5])
    print("\n your roc and auc is :", roc_value)
    print("\n model classification is\n", classification_report(y_test, predict))

    train_ac = model.score(x_train, y_train)
    test_ac = model.score(x_test, y_test)

    print("your train ac is :", train_ac)
    print("your testing ac is :", test_ac)

    result.append({
        "product": product,
        "accuracy": acc,
        "roc_auc": roc_value,
        "train_ac": train_ac,
        "test_ac": test_ac
    })

    # save each trained model inside loop
    saved_path = os.path.join(model_folder, f"{product}_model.pkl")
    joblib.dump(model, saved_path)
    print(f"{product} model saved -> {saved_path}")

# ---------------------------------------------------
# APRIORI RULES
# ---------------------------------------------------
basket = df[["bread", "butter", "milk", "ghee", "beer", "wine", "vegetables", "diapers"]]
basket = basket.astype(bool)

frequently_iemts = apriori(basket, min_support=0.05, use_colnames=True)
print("frequently  items : ")
print(frequently_iemts.head())

rules = association_rules(frequently_iemts, metric="confidence", min_threshold=0.3)

print("\nAssociation Rules:")
print(rules[["antecedents", "consequents", "support", "confidence", "lift"]])

final_rules = rules[(rules["confidence"] >= 0.5) & (rules["lift"] > 1.0)]

final_rules = final_rules[final_rules["antecedents"].apply(lambda x: len(x) == 1)]
final_rules = final_rules[final_rules["consequents"].apply(lambda x: len(x) == 1)]

final_rules = final_rules.sort_values(by="confidence", ascending=False).reset_index(drop=True)

print(final_rules[["antecedents", "consequents", "support", "confidence", "lift"]])

joblib.dump(final_rules, os.path.join(model_folder, "final_rules.pkl"))
print("final recommendation rules saved")


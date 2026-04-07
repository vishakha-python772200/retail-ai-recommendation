import streamlit as st
import pandas as pd
import joblib
import os

st.set_page_config(page_title="Retail AI Recommendation App", layout="wide")

# ---------------------------------------------------
# HTML + CSS STYLING
# ---------------------------------------------------
st.markdown("""
<style>
.stApp {
    background: linear-gradient(135deg, #f8fbff 0%, #eef5ff 100%);
}

.main-title {
    font-size: 40px;
    font-weight: 800;
    color: #1f3c88;
    text-align: center;
    margin-bottom: 25px;
}

.section-box {
    background: white;
    padding: 20px;
    border-radius: 18px;
    box-shadow: 0 6px 20px rgba(0,0,0,0.08);
    margin-bottom: 20px;
    border: 1px solid #e6eefc;
}

.top-product {
    background: linear-gradient(90deg, #dbeafe, #eff6ff);
    padding: 12px 16px;
    border-radius: 12px;
    margin-bottom: 10px;
    border: 1px solid #bfdbfe;
    color: #1e40af;
    font-weight: 600;
}

.recommend-box {
    background: linear-gradient(90deg, #ecfdf5, #f0fdf4);
    padding: 12px 16px;
    border-radius: 12px;
    margin-bottom: 10px;
    border: 1px solid #bbf7d0;
    color: #166534;
    font-weight: 600;
}

.final-box {
    background: linear-gradient(90deg, #fff7ed, #fffbeb);
    padding: 12px 16px;
    border-radius: 12px;
    margin-bottom: 10px;
    border: 1px solid #fed7aa;
    color: #9a3412;
    font-weight: 700;
}

div.stButton > button {
    background: linear-gradient(90deg, #2563eb, #4f46e5);
    color: white;
    border-radius: 12px;
    border: none;
    padding: 10px 22px;
    font-size: 16px;
    font-weight: 700;
    width: 100%;
    box-shadow: 0 4px 14px rgba(37,99,235,0.25);
}

div.stButton > button:hover {
    background: linear-gradient(90deg, #1d4ed8, #4338ca);
    color: white;
}

.metric-card {
    background: white;
    padding: 16px;
    border-radius: 16px;
    box-shadow: 0 4px 14px rgba(0,0,0,0.06);
    text-align: center;
    border: 1px solid #e5e7eb;
}

.metric-value {
    font-size: 24px;
    font-weight: 800;
    color: #1d4ed8;
}

.metric-label {
    font-size: 14px;
    color: #6b7280;
}
</style>
""", unsafe_allow_html=True)

st.markdown('<div class="main-title">🛒 Retail AI Recommendation App</div>', unsafe_allow_html=True)

# ---------------------------------------------------
# PATHS
# ---------------------------------------------------
model_folder = r"E:\VISHAKHA PYTHON ALL IMPORTANT DATA VERY IMPORTANT DATA\Vishakha ml small project\retail_ai_project\data\models"

# ---------------------------------------------------
# LOAD FILES
# ---------------------------------------------------
feature_cols = joblib.load(os.path.join(model_folder, "feature_cols.pkl"))
final_rules = joblib.load(os.path.join(model_folder, "final_rules.pkl"))
scaler = joblib.load(os.path.join(model_folder, "scaler.pkl"))

products = ["bread", "butter", "milk", "ghee", "beer", "wine", "vegetables", "diapers"]

models = {}
for product in products:
    model_path = os.path.join(model_folder, f"{product}_model.pkl")
    models[product] = joblib.load(model_path)

# ---------------------------------------------------
# FUNCTIONS
# ---------------------------------------------------
def recommend_products(selected_product, final_rules_df):
    rec_df = final_rules_df[
        final_rules_df["antecedents"].apply(lambda x: selected_product in x)
    ].copy()

    if rec_df.empty:
        return rec_df

    rec_df["antecedents"] = rec_df["antecedents"].apply(lambda x: list(x)[0])
    rec_df["consequents"] = rec_df["consequents"].apply(lambda x: list(x)[0])

    return rec_df[["antecedents", "consequents", "support", "confidence", "lift"]]


def predict_all_products(user_input_df):
    prediction_result = {}

    for product, model in models.items():
        prob = model.predict_proba(user_input_df)[0][1]
        prediction_result[product] = round(prob * 100, 2)

    return prediction_result

# ---------------------------------------------------
# INPUT SECTION
# ---------------------------------------------------
st.markdown('<div class="section-box">', unsafe_allow_html=True)
st.subheader("Customer Input")

col1, col2 = st.columns(2)

with col1:
    tenure_months = st.number_input("Tenure Months", min_value=0.0, value=12.0, step=1.0)
    income = st.number_input("Income", min_value=0.0, value=50000.0, step=1000.0)
    total_orders = st.number_input("Total Orders", min_value=0.0, value=10.0, step=1.0)

with col2:
    gender = st.selectbox("Gender", ["male", "female"])
    avg_order_value = st.number_input("Average Order Value", min_value=0.0, value=1000.0, step=100.0)
    selected_product = st.selectbox("Selected Product", products)

st.markdown('</div>', unsafe_allow_html=True)

# ---------------------------------------------------
# USER INPUT PREPARE
# ---------------------------------------------------
gender_male = 1 if gender == "male" else 0

user_data = pd.DataFrame([{
    "tenure_months": tenure_months,
    "income": income,
    "total_orders": total_orders,
    "gender_male": gender_male,
    "avg_order_value": avg_order_value
}])

# same numeric columns used in training
numeric_cols = ["tenure_months", "income", "total_orders", "avg_order_value"]

# scaler apply
user_data[numeric_cols] = scaler.transform(user_data[numeric_cols])

# exact same feature order as training
user_data = user_data[feature_cols]

# ---------------------------------------------------
# BUTTON ACTION
# ---------------------------------------------------
if st.button("Predict and Recommend"):
    try:
        prediction_result = predict_all_products(user_data)

        pred_df = pd.DataFrame({
            "Product": list(prediction_result.keys()),
            "Probability (%)": list(prediction_result.values())
        }).sort_values(by="Probability (%)", ascending=False).reset_index(drop=True)

        st.subheader("Top 3 Predicted Products")
        top3 = pred_df.head(3)

        m1, m2, m3 = st.columns(3)
        top_rows = top3.to_dict("records")

        for col, row in zip([m1, m2, m3], top_rows):
            with col:
                st.markdown(f"""
                <div class="metric-card">
                    <div class="metric-value">{row['Probability (%)']}%</div>
                    <div class="metric-label">{row['Product'].title()}</div>
                </div>
                """, unsafe_allow_html=True)

        st.markdown('<div class="section-box">', unsafe_allow_html=True)
        st.subheader("📊 Product Purchase Probability")
        st.dataframe(pred_df, use_container_width=True)
        st.markdown('</div>', unsafe_allow_html=True)

        st.markdown('<div class="section-box">', unsafe_allow_html=True)
        st.subheader("🤖 Top Products Based on Customer Profile")
        for _, row in top3.iterrows():
            st.markdown(
                f'<div class="top-product">✅ {row["Product"].title()} → {row["Probability (%)"]}% chance</div>',
                unsafe_allow_html=True
            )
        st.markdown('</div>', unsafe_allow_html=True)

        st.markdown('<div class="section-box">', unsafe_allow_html=True)
        st.subheader(f"🧠 Rule-Based Recommendations for '{selected_product.title()}'")

        rec_df = recommend_products(selected_product, final_rules)

        if rec_df.empty:
            st.warning("No strong recommendation found for this selected product.")
        else:
            st.dataframe(rec_df, use_container_width=True)

            st.subheader("Recommended Products")
            for _, row in rec_df.iterrows():
                st.markdown(
                    f'<div class="recommend-box">👉 If customer selects <b>{row["antecedents"]}</b>, recommend <b>{row["consequents"]}</b> '
                    f'(Confidence: {round(row["confidence"] * 100, 2)}%, Lift: {round(row["lift"], 2)})</div>',
                    unsafe_allow_html=True
                )
        st.markdown('</div>', unsafe_allow_html=True)

        st.markdown('<div class="section-box">', unsafe_allow_html=True)
        st.subheader("🔥 Final Hybrid Recommendation")

        hybrid_products = set(top3["Product"].str.lower().tolist())

        if not rec_df.empty:
            hybrid_products.update(rec_df["consequents"].str.lower().tolist())

        for item in hybrid_products:
            st.markdown(
                f'<div class="final-box">⭐ {item.title()}</div>',
                unsafe_allow_html=True
            )

        st.markdown('</div>', unsafe_allow_html=True)

    except Exception as e:
        st.error(f"Error: {e}")
        
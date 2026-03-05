# 🏥 Healthcare Claims Analytics Dashboard

A production-grade real-time analytics dashboard for healthcare claims data — built with Streamlit, Plotly, and Scikit-learn.

## 🚀 Live Demo
[View on Streamlit Cloud](#) ← Add your link here after deployment

## 📊 Features

### Overview Dashboard
- KPI cards: Total Claims, Denial Rate, Avg Claim Value, Revenue at Risk
- Real-time claims volume area chart
- Claim status donut chart
- Denial rate by payer (horizontal bar)
- Live claims feed with ML risk scores

### Claims Explorer
- Filter by date range, payer, claim type, department, status, amount
- Interactive stacked bar charts
- Amount distribution histogram
- Exportable claims table (CSV)

### ML Denial Predictor
- Random Forest model trained on 10,000 simulated claims
- AUC-ROC: ~0.85+
- Real-time denial risk scoring (0–100%)
- Top risk factor explanations
- Feature importance visualization

### Trend Analysis
- Monthly claims volume + denial rate (dual axis)
- Revenue at risk over time
- Denial heatmap: Department × Payer
- Anomaly detection with statistical thresholding

## 🛠️ Tech Stack
- **Frontend:** Streamlit
- **Visualizations:** Plotly
- **ML:** Scikit-learn (Random Forest)
- **Data:** Pandas, NumPy
- **Deployment:** Streamlit Cloud

## ⚙️ Run Locally

```bash
git clone https://github.com/Rakshithch/healthcare-claims-dashboard
cd healthcare-claims-dashboard
pip install -r requirements.txt
streamlit run app.py
```

## ☁️ Deploy on Streamlit Cloud (Free)

1. Push this repo to GitHub
2. Go to [share.streamlit.io](https://share.streamlit.io)
3. Connect your GitHub repo
4. Set main file: `app.py`
5. Click Deploy — live in 2 minutes!

## 👤 Author
**Rakshith Chandupatla**
- 📧 rakshithchandupatla1@gmail.com
- 💼 [LinkedIn](https://www.linkedin.com/in/rakshith-ch)
- 🐙 [GitHub](https://github.com/Rakshithch)

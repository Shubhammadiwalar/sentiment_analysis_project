# Sentiment Analysis AI (Flask)

## Setup (Windows PowerShell)

```powershell
cd Sentiment_Analysis
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
python app.py
```

Open http://127.0.0.1:5000

Features: dashboard, individual sentiment prediction, CSV bulk classification, Plotly analytics, SQLite history and CSV export.

**Note:** This starter model is trained on a small hand-curated sample dataset for demonstration. Use a larger, validated dataset for meaningful accuracy and real-world performance. The bulk CSV page expects the text column name to be selected; current simplified form is optimized for files whose first column is the text column (see below).

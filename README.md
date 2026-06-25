# Rainfall Prediction System

A Flask-based rainfall prediction dashboard that trains machine learning models on rainfall data, visualizes performance metrics, and provides custom rainfall predictions from user-entered weather features.

## Features

- Train and compare multiple regression models
- Display model performance metrics and comparison table
- Generate charts for actual vs predicted rainfall
- Provide custom rainfall prediction from user inputs
- Serve a simple web dashboard

## Tech Stack

- Python: Main language for model training and backend logic.
- Flask: Web framework for the dashboard and API.
- Pandas, NumPy: Data processing and numerical computation.
- scikit-learn: Regression models and evaluation metrics.
- XGBoost, LightGBM: Advanced boosting models for prediction.
- Matplotlib: Plot generation for results and graphs.
- HTML/CSS/Bootstrap: Frontend UI for the web app.

## Project Structure

- `app.py` - Flask app, training pipeline, routes, and dashboard data
- `predict.py` - Prediction logic for the custom input form
- `templates/index.html` - Dashboard UI
- `static/` - Generated charts and JSON results
- `Alice Springs.csv` - Source dataset
- `cleaned_dataset.csv` - Cleaned dataset generated during training

## Requirements

Install the required Python packages:

```bash
pip install flask pandas numpy matplotlib scikit-learn lightgbm xgboost
```

## Run the Application

From the project directory:

```bash
python3 app.py
```

Then open:

```text
http://127.0.0.1:5001/
```

## Usage

1. Open the dashboard in your browser.
2. Click the Retrain Model button to train the models.
3. View the model comparison, charts, and future predictions.
4. Enter values in the custom prediction form and click Predict Rainfall.

## Notes

- The app writes training results to `static/results.json`.
- Graphs are stored in the `static/` folder.
- If port 5000 is occupied, the app will try port 5001 automatically.

## License

This project is for educational and demonstration purposes.

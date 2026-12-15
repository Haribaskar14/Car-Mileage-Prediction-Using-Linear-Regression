# Car Mileage Prediction Dashboard

An interactive Streamlit dashboard that predicts a vehicle's fuel efficiency (**MPG – Miles Per Gallon**) using a Scikit-learn **Linear Regression** model trained automatically on `auto-mpg.csv`.

## Project Structure

- `app.py` — Streamlit frontend with an Antigravity dark theme (obsidian slate, electric indigo, and luminous cyan accents) and sidebar navigation across all four sections.
- `model.py` — Backend data-loading, preprocessing (`horsepower` numeric coercion & missing value removal), 80/20 train-test split (`random_state=42`), Linear Regression training, and prediction functions.
- `.streamlit/config.toml` — Custom Antigravity dark theme configuration.
- `requirements.txt` — Python package dependencies.
- `auto-mpg.csv` — Dataset file (must be placed in the project root directory; loaded automatically on startup).

## Dashboard Sections

1. **Dashboard Overview** — Project summary, dataset record count, feature count, selected ML algorithm, and interactive dataset preview.
2. **Exploratory Data Analysis** — Descriptive statistics, column schema, feature/target distribution charts, and correlation heatmap.
3. **Model Performance** — Training R², Testing R², Mean Absolute Error (MAE), Actual vs. Predicted MPG scatter plot with ideal reference line, and learned model coefficients.
4. **Car Mileage Prediction** — Interactive 7-feature prediction form (`cylinders`, `displacement`, `horsepower`, `weight`, `acceleration`, `model year`, `origin`) with a **Predict MPG** button and real-time result card.

## Running Locally

1. Place `auto-mpg.csv` in the project directory (`d:\intern_project\auto-mpg.csv`).
2. Install dependencies (if not already installed):
   ```bash
   pip install -r requirements.txt
   ```
3. Launch the Streamlit app:
   ```bash
   streamlit run app.py
   ```

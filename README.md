# Streamlit hands-on: Penguin Explorer

Starter code for the Streamlit class (ISB, Data Science). In class we build `main.py` into a
Streamlit app that explores the Palmer Penguins data and predicts a penguin's species and body mass.

The model training is **given** (`scripts/train_model.py`), so the class can focus on Streamlit.

## Folder layout

```
handson-streamlit/
├── main.py                  ← the app we build in class (starts with the imports only)
├── scripts/train_model.py   ← trains, evaluates and saves the models (given)
├── models/                  ← created by scripts/train_model.py (the app loads these)
├── data/penguins_size.csv   ← the dataset
└── requirements.txt
```

## Setup

```bash
git clone https://github.com/LuisSsiuL/handson-streamlit.git
cd handson-streamlit

python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python scripts/train_model.py      # REQUIRED once: creates models/ with your scikit-learn version
streamlit run main.py
```

Python 3.10 or newer.

## Dataset

Palmer Archipelago (Antarctica) penguin data, `penguins_size.csv` from Kaggle
(Gorman, Williams & Fraser, 2014; collected at Palmer Station, Antarctica LTER).

## Why the models are not in the repo

A model saved with one scikit-learn version may not load in another (a model saved with 1.6 crashes
in 1.10). So everyone trains once on their own laptop. When you deploy your own app later, DO commit
`models/*.joblib` and pin the exact versions in `requirements.txt` (`pip freeze`).

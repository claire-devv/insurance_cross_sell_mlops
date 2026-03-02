# Insurance Cross‑Sell MLOps Pipeline (Customised)

This repository contains an end‑to‑end machine‑learning pipeline for predicting
which customers are likely to purchase additional insurance products. It is a
customised version of the open‑source cross‑sell project, with a new
classification model, integrated monitoring and a continuous integration
workflow. The goal is to demonstrate how to build, train, serve and monitor
a model in production.

## Highlights of this customised version

* **XGBoost classifier:** We replaced the original baseline model with an
  **XGBoost** gradient boosting classifier. This algorithm often achieves
  higher accuracy on tabular datasets and allows fine‑grained control over
  model complexity. The training script (`src/train.py`) handles data
  preprocessing, splitting and model evaluation before persisting the model.
* **FastAPI service:** A lightweight FastAPI application (`src/app.py`) loads
  the trained model and exposes `/predict` and `/health` endpoints. The
  prediction endpoint accepts a JSON payload representing a single customer
  and returns the estimated probability of purchasing another policy.
* **Evidently monitoring:** The repository includes a basic monitoring script
  (`src/monitoring.py`) that uses the **Evidently** library to generate a
  data‑drift report comparing the live data with the training distribution.
  It outputs an HTML report that can be served via any web server or
  periodically emailed to stakeholders.
* **Containerisation:** A `Dockerfile` builds a self‑contained image for the
  FastAPI service. It installs the dependencies, copies the model and
  source code and runs the API using Uvicorn.
* **CI/CD pipeline:** A GitHub Actions workflow (`.github/workflows/ci.yml`)
  installs dependencies, runs unit tests, trains the model (if desired)
  and builds the Docker image. You can extend this workflow to push the
  image to Docker Hub or another registry.

## Directory structure

```text
insurance_cross_sell_mlops/
├── README.md              # This file
├── requirements.txt       # Python dependencies
├── Dockerfile             # Build a container for the API
├── .github/
│   └── workflows/
│       └── ci.yml         # Continuous integration pipeline
├── data/
│   └── README.md          # Notes about the dataset
├── models/
│   └── model.pkl          # Trained model (placeholder)
└── src/
    ├── train.py           # Training script (XGBoost)
    ├── app.py             # FastAPI inference service
    ├── monitoring.py      # Generate monitoring report with Evidently
    └── utils.py           # Helper functions for preprocessing
```

## Setup and usage

### 1. Prepare the dataset

For demonstration purposes this repository includes a **synthetic dataset**
at `data/synthetic_data.csv`. It contains 200 rows of randomly generated
customers with the following columns: `age`, `annual_income`, `gender`,
`vehicle_ownership`, `previous_policies` and `target`. The `target` column
indicates whether the customer purchased an additional policy, and was
generated based on a simple heuristic involving income and previous
policies. You can train the model on this file directly or replace it
with your own dataset.

If you provide your own data, place the CSV file in the `data/` directory.
The training script expects a binary target column named `target`. Adapt
the script if your column names differ. See `data/README.md` for more
details.

### 2. Install dependencies

Create and activate a virtual environment, then install the dependencies:

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

### 3. Train the model

Run the training script to preprocess the data, split it into train and test
sets, train an XGBoost classifier and save the model:

```bash
python src/train.py --data-path data/your_dataset.csv --model-out models/model.pkl
```

After training, the script prints the accuracy on the validation set. It
saves the trained model to `models/model.pkl` and writes the preprocessor
to `models/preprocessor.pkl`.

### 4. Serve the model

Start the FastAPI service locally:

```bash
uvicorn src.app:app --reload --port 8000
```

Send a POST request to `/predict` with a JSON body containing the required
features. The endpoint returns a probability of cross‑selling. For example:

```json
{
  "age": 45,
  "annual_income": 55000,
  "gender": "Male",
  "vehicle_ownership": 1,
  "previous_policies": 2
}
```

### 5. Generate a monitoring report

Use the monitoring script to compare your production data with the training
distribution and detect data drift:

```bash
python src/monitoring.py --reference data/your_dataset.csv --production data/new_batch.csv --out report.html
```

The script generates an HTML report summarising feature‑wise drift and model
performance. You can view it locally or host it on a dashboard.

### 6. Docker and CI/CD

Build the Docker image:

```bash
docker build -t insurance-cross-sell-api .
```

Run the container:

```bash
docker run -p 8000:8000 insurance-cross-sell-api
```

The GitHub Actions workflow in `.github/workflows/ci.yml` installs
dependencies, runs basic tests and can build the Docker image on every
push. Extend it by adding steps to upload the image to a registry or
deploy it to your cloud provider.

## Contributing

This customised pipeline is intended as a learning resource. Feel free to
modify the scripts, add new features (e.g. model explainability, REST API
authentication) and integrate with cloud services such as AWS SageMaker
or Vertex AI. Contributions and suggestions are welcome.
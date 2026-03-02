## Data directory

Place your dataset files in this folder. A **synthetic dataset** named
`synthetic_data.csv` is provided as an example. It contains 200 randomly
generated customer records with the following columns:

| Column | Type | Description |
|-------|------|-------------|
| `age` | integer | Customer age in years |
| `annual_income` | integer | Annual income in USD |
| `gender` | string | `Male` or `Female` |
| `vehicle_ownership` | integer | `1` if the customer owns a vehicle, `0` otherwise |
| `previous_policies` | integer | Number of previous insurance policies |
| `target` | integer | `1` if the customer purchased another policy, `0` otherwise |

The training script in `src/train.py` expects a CSV file with a binary
target column named `target`. Adjust the script if your data uses different
column names or encodings. You may create separate subfolders for raw and
processed data if you use a version control tool such as DVC.
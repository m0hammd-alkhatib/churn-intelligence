# Churn Intelligence — Customer Churn Prediction & Analytics Platform

Which customer groups leave more often, and how could a retention team review
a case before outreach? This Streamlit project separates an interactive
portfolio walkthrough from a private machine learning workflow.

![Synthetic dashboard](reports/screenshots/phase10d/overview.jpg)

## Explore the portfolio

Filter the [customer dashboard](reports/screenshots/phase10d/analytics.jpg)
by contract and internet service. Compare churn and retention, export a
segment summary, review fictional profiles and download a sample input file.
All displayed outcomes are synthetic demonstration data. They do not measure
real customer behavior, model accuracy or the effect of an intervention.
The demo does not accept uploads, run inference or display historical evidence.

## Run the portfolio demo

Use a fresh CPython 3.13 environment on the selected platform.

```sh
python -m pip install --only-binary=:all: -r requirements-demo.txt
python -m pip check
python -m streamlit run app.py
```

The default mode is the demo. Linux execution remains to be verified.
CSV summary rates are fractions from 0 to 1. The dashboard formats them as
percentages. Input templates use the original machine-readable feature names.
See [hosting preparation](reports/deployment_preparation.md) and
[platform verification](reports/linux_compatibility.md).

## Run the full edition on Windows x64

Use CPython 3.13.5. Set PYTHON313 to the verified interpreter executable.
The wheel hashes target Windows x64 only. Use a fresh environment.

```powershell
& $env:PYTHON313 -m venv .venv
.\.venv\Scripts\python.exe -m pip install pip==26.2
.\.venv\Scripts\python.exe -m pip install --require-hashes --only-binary=:all: -r requirements-lock.txt
.\.venv\Scripts\python.exe -m pip check
$env:CHURN_APP_MODE = "local"
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Use a dedicated server process per edition. Only the exact server setting
`local` selects the full edition. Close that shell after use. In a separate
authorized workspace with verified private artifacts, run:

```powershell
$env:CHURN_APP_MODE = "local"
.\.venv\Scripts\python.exe -m streamlit run app.py --server.port 8510
```

A source checkout does not include the local runtime. Never load untrusted
serialized files. Keep local services on loopback. Do not mount private inputs
on a demo host.

## Technology

Python 3.13, Streamlit, Plotly, pandas and NumPy power the portfolio.
The authorized local workflow adds scikit-learn, XGBoost and SHAP.

## Local analytics and machine learning

The original workflow studies the IBM Telco Customer Churn sample, credited
to IBM via [BlastChar on Kaggle](https://www.kaggle.com/blastchar/telco-customer-churn).
It covers schema validation, cleaning, exploratory analysis, a train/test
split, preprocessing pipelines, baseline comparison, probability calibration,
threshold selection and independent evaluation. The frozen XGBoost model
supports single and batch review. SHAP explains model behavior, not causation.
Future populations, business impact and fairness require separate validation.

- `app.py` selects the edition and builds shared navigation.
- `dashboard/` contains charts, synthetic scenarios and local views.
- `src/` contains the research workflow and inference contract.
- `tests/` includes portable checks and tests requiring authorized fixtures.

## Verify a source-only checkout

The CI workflow targets Ubuntu and Python 3.13. From the isolated source
checkout, install the demo requirements and run the portfolio suite:

```sh
python -m pip check
python -B -m unittest discover -s tests -p test_portfolio_ci.py
```

For the existing scientific-validation helpers, use the full Windows lock
or an equivalent verification environment:

```powershell
.\.venv\Scripts\python.exe -B -m unittest discover -s tests -p test_demo.py
.\.venv\Scripts\python.exe -B -m unittest discover -s tests -p test_release.py -k PortableChecks
```

Full local discovery requires the original research workspace, authorized
fixtures and the development overlay installed with the same hash flags
using requirements-dev-lock.txt. Keep TRAINING_ONLY_TESTS=1.

See [architecture](reports/public_demo_architecture.md),
[verification](reports/public_demo_testing.md),
[release boundaries](reports/public_demo_readiness.md) and
[dependency notices](reports/dependency_licenses.md).

## License and credits

Copyright (c) 2026 Mohammed Alkhatib. The [MIT License](LICENSE) covers eligible
original project code. It does not automatically cover IBM or other datasets,
processed records, dependencies, third-party assets, restricted models,
individual SHAP artifacts or materials with unresolved rights. ChatGPT and
Codex assisted with implementation, testing and documentation.

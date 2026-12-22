# Portfolio architecture

One server process reads CHURN_APP_MODE. Only exact local selects the private
file-backed pages. Every other value selects portfolio callables. Navigation,
CSS, charts and components are shared. There is no visitor switch. Restart
the process when changing editions. Do not share storage or a service account
with an authorized local instance. See [startup instructions](../README.md).

## Synthetic demonstration data

dashboard/demo.py builds 1,080 records in memory with Python Random seed
104729. Three contract types cross three internet choices with 120 profiles
each. No source file, record sampling, training or learned parameters enter
this process. Tenure is 1–72 months. Service availability constrains lines
and add-ons. Fictional bills add phone, line and service fees to a plan base.
Total charges assume a constant monthly bill. The three scenario event
frequencies are deliberately set to 32%, 18% and 9% for monthly, annual and
two-year plans. The random draw assigns fictional historical outcomes only.
These assumptions illustrate differences and are not forecasts.

Only contract and internet selections are offered. The complete summary
and its export are withheld if any displayed group has fewer than 20 rows.
This conservative display floor avoids tiny segments and hiding just one
cell. It is not anonymization. Repeated queries can still reveal differences.
No original groups or source outcomes enter this interface.

## Seven destinations

Overview and analytics are interactive. [Single](screenshots/phase10d/single_prediction.jpg)
and [batch](screenshots/phase10d/batch_prediction.jpg) show fictional inputs
only. The downloadable three-row template excludes outcomes and identifiers.
[Performance](screenshots/phase10d/model_performance.jpg),
[explanations](screenshots/phase10d/explainable_ai.jpg) and
[model information](screenshots/phase10d/model_information.jpg) describe
the local workflow. No original charts, evaluation numbers, SHAP points or
scoring service are supplied. The new screenshots show the running demo
and are candidates for review. Generated rows remain in memory unless a
visitor requests a download. No new dataset is stored in the repository.

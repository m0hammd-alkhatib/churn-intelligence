# Portfolio verification | 22 December 2026

On Windows x64 with Python 3.13.5, the 80-test baseline grew to 89 passing
checks including nine new cases. Authorized discovery took 106.643 seconds
with no skips. An early run before installation finished produced 18 module
import errors. After installation, the first 88 cases passed and the final
suite added a guarded export test. Streamlit bare-mode messages and an
existing scikit-learn solver deprecation warning were observed.

A separate source-only copy ran seven edition tests and three existing
portable tests without data or weights. Tests exercised default and invalid
settings, query parameters, file-open guards around dashboard destinations,
mocked inference and upload controls, deterministic scenarios, schema,
small groups, aggregate exports, reset and missing inputs. The guards check
Python file opens in known private trees. They are not an OS sandbox.

Local checks covered all seven pages, existing filters and downloads, single
and batch predictions, explanations, metrics and model documentation.
Four fictional reference scores agreed with the prior release. Reconstruction
was within 1e-5. No independent holdout scoring was performed.

A separate loopback server served the isolated demo. Chrome navigation
covered seven destinations at 1366×768, 1440×900, 1920×1080 and 1024×768.
Container width checks found no horizontal page overflow. Wide data grids
may scroll internally. Captures in screenshots/phase10c are 1366×768.
Two simultaneous browser contexts kept one filtered view at 360 rows while
the other retained 1,080. This is a functional smoke test, not load testing,
an accessibility certification or proof of secure memory deletion.

See [release boundaries](public_demo_readiness.md) before considering hosting.

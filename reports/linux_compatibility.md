# Linux compatibility | 22 December 2026

Linux execution is unverified. The Windows WSL launcher displayed setup help
and no installed distributions were registered. Docker and Podman commands
were unavailable. No system runtime was installed. Windows had approximately
14.1 GB free on the system volume and 28.0 GB on the project volume.

Demo source resolves assets relative to app.py and uses Path for filesystem
operations. Navigation names match file case. Python and Markdown use UTF-8.
Newline differences do not affect CSV parsing or Python imports. Demo uses
the server environment to select the mode and starts without a custom data
directory. Local-only instructions retain explicit PowerShell examples.
Matplotlib cache setup applies only to the full application. No path fix
was needed for the public entrypoint.

PyPI metadata yielded an eligible universal or manylinux x86-64 wheel for
all 35 demo pins and pip 26.2. Active dependency markers for CPython 3.13
Linux x86-64 were checked against the pin set. Wheel availability does not
verify native loading or glibc compatibility. NumPy, pandas, PyArrow and
other binary packages still need import checks. XGBoost, SHAP and their
native dependencies are outside the demo runtime. Community Cloud runs Linux
and supports selecting a maintained Python version. Verify the actual
version, architecture and build behavior on the target.

On a Linux verification host, create a CPython 3.13 venv, install from
requirements.txt, run pip check, start app.py from the candidate root and
verify all seven pages, downloads and filtering. Verify CORS, XSRF, uploads,
TLS, WebSocket behavior and resource limits on a staging deployment.

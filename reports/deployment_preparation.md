# Deployment preparation | 22 December 2026

Target Streamlit Community Cloud as the primary option for the synthetic
demo. Select app.py, branch main and Python 3.13 in Advanced settings.
The host documents 3.12 as the default. Confirm the actual 3.13 patch and
installer. Community Cloud recognizes requirements.txt at the repository
root. That file delegates to requirements-demo.txt. This delegation worked
with pip locally and still needs confirmation on the host. The previous
dependency list is preserved in requirements-local.txt. The original hashed
Windows full and development locks retain their separate purposes.

GitHub access is required. Public repositories can use the default GitHub
scope. Private repositories can require a read-only deploy key. Repo
visibility and application sharing require separate review. No credentials
are needed for the demo. Configure any future secrets in the hosted secrets
settings. Keep transient files disposable. Persistent storage and outbound
network access are unnecessary for this application. The service is subject
to resource limits and inactivity hibernation. Confirm effective request,
WebSocket, memory and CPU limits during staging. No service quota is inferred
from the local smoke test.

Leave CHURN_APP_MODE unset or set demo on the server. Preserve the loopback
default for local use. Verify host-managed address and port in staging.
Keep CORS and XSRF enabled, error details hidden and telemetry off.
Do not mount private inputs. The 2 MiB Streamlit upload setting is a size
limit. Demo has no upload widget or scoring consumer. Check framework routes
on staging and block unnecessary uploads where the platform permits it.

Before deployment, review the current advisory, freeze the approved source
tree, run Linux verification and confirm that the exact candidate contains
no original data, model or scientific reports. Roll back by redeploying a
previous approved source revision or suspending the app. For private local
recovery use the original environment, approved private assets and explicit
CHURN_APP_MODE=local. The owner should authorize hosting separately.

- [Deployment settings](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/deploy)
- [Dependency discovery](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/app-dependencies)
- [Resource limits and hibernation](https://docs.streamlit.io/deploy/streamlit-community-cloud/status)
- [Secrets](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/secrets-management)

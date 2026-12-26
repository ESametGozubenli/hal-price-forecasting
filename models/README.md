# Runtime model assets

[Model catalogue](catalog.json) records paths and SHA-256 values for six regression, three independent direction bundles and the historical cluster asset. Place those files, their companion preprocessing, metadata and schemas, the original regression/classification deployment manifests and cluster catalogue under the authorized artifact root. Use a trusted team backend package with verified hashes. Joblib artifacts can execute code on load.

Set HAL_INTEGRATION_ROOT to that directory. Keep the trusted runtime dependency inventory and active snapshot pointer together with its dataset and SQLite cache. The archive guarantees an exact asset set only when every expected hash and version matches. Model binaries are reviewed separately for release and redistribution.

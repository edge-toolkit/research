# Harbour-FL demo

Three clients and a coordinator run as separate processes on the same machine. In each of ten rounds, each client
trains the fusion head on its partition of the Croatia dataset using the CPU. The coordinator aggregates the
client updates using federated averaging (FedAvg). A single browser window displays progress and evaluation
results for all four agents.

## Prerequisites

The demo uses Git, mise, rustup and a native compiler. On Windows x64, install Git for Windows,
mise, rustup and Visual Studio Build Tools with **Desktop development with C++** and a Windows SDK.
Run the commands below in PowerShell from a short checkout path to limit nested build path lengths.
The demo selects the x64 MSVC toolchain and reads cached features directly without requiring symbolic links.
The separate [deployment workflows](../README.md#local-mise-deployment) use a Unix shell.

The standard Core server listens on all network interfaces on ports 8080 (HTTP and WebSocket) and 8443
(HTTPS and secure WebSocket). Use a trusted network and stop any other hub using these ports before starting.

## Running the demo

Run these commands from the [Harbour-FL directory](../README.md) (`reproductions/harbour-fl`), which contains
the [mise tasks](../mise.toml). To use your own features, [configure the dataset](#dataset-and-configuration) first.

```bash
mise install
mise run demo
```

Open [the dashboard](https://localhost:8443/) once the workers are ready. Expect a local development certificate.
Click **Start training** after the three clients and coordinator connect. Each panel has a separate browser agent
ID and scroll position. The four native workers retain their scenario IDs.

The launcher prints the directory containing model storage and per-run logs. Press Ctrl+C to stop the hub and workers.

## Dataset and configuration

The demo and `mise run setup:data` use the
[Harbour-FL Croatia dataset](https://huggingface.co/datasets/p-tenedero/harbour-fl-croatia) by default.
[The dataset helper](dataset.py) downloads the pinned 34.8 MB archive without an account, verifies its
SHA-256 digest and caches the extracted features under `$XDG_CACHE_HOME/harbour-fl/datasets` (default
`~/.cache/harbour-fl/datasets`). It verifies the manifest and file hashes before reusing the cache.

To use a [local dataset](../pretrained.md#use-a-prepared-dataset), point `HARBOUR_FL_DEMO_DATA` in the ignored
`reproductions/harbour-fl/.env.local` at the directory containing `preparation.json`.
The demo checks this override first, followed by
`HARBOUR_FL_SOURCE_DATA` and `data/prepared`. Invalid local paths stop setup. The deployment task `setup:data`
ignores the demo-only override. It links the selected dataset at `data/prepared` on macOS and Linux.
On Windows it prepares the cache and prints the selected path.

## Dashboard controls

- The coordinator reports global model performance on the test set. Each client reports training and validation
  metrics on its own partitions. Differences between these scores can reflect differences in the data as well as
  in the models. Confusion matrix rows represent actual classes and columns represent predicted classes.
- Select a point on a panel's accuracy graph or use its arrows to review a round. **Latest** resumes following
  that agent's results. **Activity** shows its log. Reloading restores available results from the running agents.
- **Explore results** opens the latest evaluation. **Explore** in a panel opens its selected round. Switch agents
  to inspect the same round, or select another round on the graph, with the numbered buttons or with the left
  and right arrow keys. **Show round on all panels** aligns the four panels once all agents have reported.
- In the confusion matrix, **Row %** shows the distribution of predictions within each actual class. Totals
  remain sample counts. The matrix corresponds to the solid accuracy curve. The dashed curve shows training
  accuracy for a client or mean client validation accuracy for the coordinator.
- **Save results** downloads the current run's evaluations as JSON. Save them before selecting **Run again**.
  Once training completes, this button starts ten rounds with fresh workers, a new job ID and the same training
  seed. The dashboard replaces the previous results when the new workers report their status.

## Build and dependency management

The `demo` task runs `demo:core` to fetch and verify the revision in [build.py](build.py).
Mise then prepares the isolated CPU environment (`demo:python`) and Rust and WebAssembly tools (`demo:tools`).
Run `mise run demo:build` to complete setup and compilation without starting the app.
The [Python launcher](run.py) starts the hub and agents, checks readiness and manages shutdown.
The build uses Rust stable (1.99 or newer), Core's Cargo lock and its matching wasm-bindgen CLI. Build outputs
are cached under `$XDG_CACHE_HOME/harbour-fl/demo` (default `~/.cache/harbour-fl/demo`). No local Core release
bundle, Kubernetes, MLflow or recovery supervisor is required.

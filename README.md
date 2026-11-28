<p align="center">
  <img src="docs/logo.png" alt="QNScheduling logo" width="500">
</p>

<div align="center">

![Pytest and Ruff validation](https://github.com/Quang00/QNScheduling/actions/workflows/python-app.yml/badge.svg)
[![Coverage Status](https://coveralls.io/repos/github/Quang00/qnscheduling/badge.svg?branch=main)](https://coveralls.io/github/Quang00/qnscheduling?branch=main)
![Python Version](https://img.shields.io/badge/python-3.10%20%7C%203.11%20%7C%203.12-ffdd54?logo=python&logoColor=ffdd54)
[![Documentation](https://img.shields.io/readthedocs/qnscheduling?logo=readthedocs&logoColor=white)](https://qnscheduling.readthedocs.io/en/latest/)

</div>

This repository implements on-demand entanglement packet scheduling using Packet Generation Attempts (PGAs) as described in [[1]](#1).

The simulator can:

- Generates a batch of applications (source/destination nodes, relative deadline budgets, number of packets per app, number of required EPR pairs per packet)
- Computes the budget time per-app PGA based on a network-layer model/entanglement swapping
- Schedules PGAs with either a **static EDF timetable** (deprecated) or **dynamic online EDF-like**
- Routes each PGA with one of several [routing strategies](#routing-strategies), from paths fixed in advance to per-request dynamic routing
- Builds fat tree, leaf-spine (Clos), dragonfly and Waxman topologies, or loads a `.gml` file
- Runs a discrete-event simulation of entanglement generation/swapping with link contention, deferrals and drops
- Exports results and summary metrics as CSVs/parquet files over an observation window [warmup, horizon].

A high-level workflow of the dynamic scheduler of entanglement packets:

<p align="center">
  <img src="docs/dynamic_online_scheduler_pga.png" alt="Dynamic Online Scheduler" />
</p>

## Installation

1. **Create a Python Virtual Environment:**

```bash
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install -U pip
```

2. **Install the requirements**

```bash
pip install -r requirements.txt
```

3. **Verify the installation**

```bash
pytest
```

## Scheduling modes and statuses

> [!IMPORTANT]
> Static scheduler is no longer supported. To reproduce the results from our paper "_Dynamic Entanglement Packet Scheduling for Quantum Networks_", please checkout to the commit ab9d3f057023a4494182af8b50f8d5bc2eeba6da.

### Static scheduler (deprecated)

- Builds a precomputed EDF schedule over a horizon.
- Uses a conflict graph for concurrency: applications that share at least one link cannot overlap.
- Feasibility checks:
  - Rejects any application with utilization $U = \frac{\text{duration}}{\text{period}} > 1$
  - Rejects schedules that would miss deadlines (`end > deadline`)

If infeasible, the run exits early (no result CSVs are written for that run).

### Dynamic scheduler

- Online EDF-like with dynamic arrival.
- Application releases are drawn from a Poisson process with rate `--arrival-rate` over the observation horizon.
- Each application's deadline budget is `k × (PGA duration on its fastest path)`, with `k` drawn from `--deadline`.
- Can admit/schedule/defer/drop. A PGA whose links are busy is deferred to the time they free up, and dropped if it can no longer finish by its deadline.

### Rerouting strategies

Selected with `--routing-strategy` / `-rs`. They differ in when the path is chosen and in whether a request reroute to a detour or wait under contention.

| `-rs` | Name in paper | Path chosen | On contention |
| --- | --- | --- | --- |
| `static` | Pre-determined | Offline | Always uses that path and waits when it is busy. |
| `hybrid` | Fixed per app | Once per application, at admission | Always uses that path and waits when it is busy. This is the default when `-rs` is omitted. |
| `rerouting` | Hybrid NWC | Per application, with alternatives | Waits on its path, but switches to another of the application's candidate paths when waiting would miss the deadline. |
| `dynamic` | Adaptive WC | Per request | Work-conserving: only considers paths that are free now and takes the fastest of them. |
| `nwc` | Adaptive NWC | Per request | Non-work-conserving: takes the fastest path that can still meet the deadline, even if it must wait for it. Ties between equally fast paths go to the one with the least total waiting. |
| `mct` | Adaptive MCT | Per request | Non-work-conserving: takes the path with the earliest completion time (wait + duration), whatever its duration. |
| `fastest` | Adaptive Fastest | Per request | Like `nwc`, but restricted to the globally fastest path(s). If none of them can meet the deadline, the request is dropped. |

The dynamic strategies (`dynamic`, `nwc`, `mct`, `fastest`) choose among all simple paths that meet the application's minimum fidelity and deadlines.

### Status values (in `pga_results.parquet`)

- `completed`: generated required E2E EPR pairs within its budget time (PGA)
- `failed`: ran but didn’t generate enough pairs by the end of its PGA
- `drop`: cannot start/finish by deadline constraints (dynamic)

## CLI options

Run `python -m scheduling.main --help` for the full list. Common flags:

- `--config`, `-c`: Path to a network topology `.gml`.
- `--arrival-rate`, `-ar`: Mean arrival rate $\lambda$ for the Poisson process that releases applications. The number of applications is drawn from this rate over the observation horizon.
- `--inst`, `-i`: Mean number of releases per application ($I_a$); the actual number is Poisson-distributed (default: 100)
- `--epr MIN MAX`, `-e MIN MAX`: Range for EPR pairs requested per application ($q_a$)
- `--deadline MIN MAX`, `-d MIN MAX`: Range for the deadline multiplier $k$ ($k > 1$). Each application's budget is `k × (PGA duration on its fastest path)`, and each instance's absolute deadline is `release + budget` ($D_a$)
- `--ppacket`, `-pp`: Target probability to compute PGA duration ($p_{packet}$)
- `--memory`, `-m`: Memory multiplexing number of independent link-generation trials per slot ($m$)
- `--coherence`, `-co`: Memory coherence time in seconds, used to compute link fidelities (default: 0.020)
- `--t-cut`, `-tc`: Cutoff time in seconds: how long a generated pair is held before it is discarded (default: 0.001)
- `--pswap`, `-ps`: Bell State Measurement probability success ($p_{bsm}$)
- `--slot-duration`, `-sd`: Slot duration in seconds ($\tau$)
- `--routing`, `-r`: Path selection metric for `hybrid` and `rerouting`: `shortest` (Dijkstra), `smallest` (smallest bottleneck), `least` (least total capacity), `highest` (highest E2E fidelity, default)
- `--routing-strategy`, `-rs`: `static`, `hybrid`, `rerouting`, `dynamic`, `nwc`, `mct` or `fastest` (see [Routing strategies](#routing-strategies))
- `--graph`, `-g`: Graph source: `gml` (use the `--config` file), `fat` (fat tree), `clos` (leaf-spine), `dragonfly`, or `waxman` (random Waxman graph). When omitted, the `--config` file is used
- `--seed`, `-s`: RNG seed for reproducibility (NumPy)
- `--output`, `-o`: Output directory root (default: `results`)

## Output

Each run creates a new folder:

- `results/seed_<seed>/runN/`

Files written into the run folder:

- `link_utilization.csv`: per-link busy time and utilization over the observed makespan
- `link_waiting.csv`: per-link waiting totals, average waiting time, average queue length
- `pga_results.parquet`: per-attempt (PGA) logs (arrival/start/burst/completion/waiting/status, etc...)
- `summary.csv`: makespan, throughput, ratios, waiting stats, utilization stats, etc.
- `params.json`: parameters used for the run, plus runtime and run number

## Network topologies

The network topology configurations are stored as `.gml` files in `configurations/network/`.

- `configurations/network/basic/`: Simple topologies
  - `Chain.gml`: Chain (5 nodes)
  - `Mesh.gml`: Mesh (6 nodes)
  - `Ring.gml`: Ring (7 nodes)
  - `Star.gml`: Star (7 nodes)
  - `Dumbbell.gml`: Dumbbell (8 nodes)

- `configurations/network/advanced/`: Real-world network topologies from Internet Topology Zoo.

Each `.gml` file contains:

- **Graph metadata**: name, directed flag, statistics (nodes, links, degree)
- **Nodes**: id, label, longitude (lon), latitude (lat) for geographic positioning
- **Edges**: source, target, distance (dist)

### Generated topologies

`--graph` can also build data-center topologies (see `utils/graph_generator.py`). Applications are drawn between end nodes only, and switches/routers act as repeaters. With the default sizes:

| `-g` | Topology | Default size |
| --- | --- | --- |
| `fat` | Fat tree with `k` pods | `k = 4`: 16 end nodes, 20 switches, diameter 6 |
| `clos` | Leaf-spine (two-tier Clos) | 4 spines, 4 leaves, 4 end nodes per leaf: 16 end nodes, diameter 4 |
| `dragonfly` | Dragonfly with `a·h + 1` fully connected groups | `a = 4`, `h = 1`, `p = 1`: 5 groups, 20 end nodes, diameter 5 |
| `waxman` | Random Waxman graph | — |

### Visualizing topologies

To plot and visualize a network topology:

```bash
python -m utils.plots_graph
```

Then enter the path to the GML file (e.g., `configurations/network/basic/Star.gml`, `configurations/network/advanced/Garr201201.gml`).

| Basic                            | Advanced                            |
| -------------------------------- | ----------------------------------- |
| ![Basic topology](docs/star.png) | ![Advanced topology](docs/garr.png) |

## Example commands

### Dynamic scheduler (online)

```bash
python -m scheduling.main \
  -g gml \
  -c configurations/network/basic/2_equal_paths.gml \
  -i 100 \
  -e 2 2 \
  -d 2 2 \
  -pp 0.9 \
  -m 200 \
  -ps 0.6 \
  -sd 0.0001 \
  -s 42 \
  -ar 1.0 \
  -rs static \
  -r shortest
```

### Adaptive path selection NWC on a dragonfly

```bash
python -m scheduling.main \
  -g dragonfly \
  -i 300 \
  -e 2 2 \
  -d 10 10 \
  -m 100 \
  -ps 0.5 \
  -ar 1.0 \
  -rs nwc
```

## Acknowledgements

The network topology configurations (`configurations/network/advanced/*.gml`) were obtained from **topohub** (https://github.com/piotrjurkiewicz/topohub) based on the Internet Topology Zoo, and are used here for research and simulation purposes.

## References

<a id="1">[1]</a>
T. R. Beauchamp, H. Jirovská, S. Gauthier and S. Wehner, "Extended Abstract: A Modular Quantum Network Architecture for Integrating Network Scheduling with Local Program Execution," IEEE INFOCOM 2025 - IEEE Conference on Computer Communications Workshops (INFOCOM WKSHPS), London, United Kingdom, 2025, pp. 1-7, doi: 10.1109/INFOCOMWKSHPS65812.2025.11152936.

# PRiR O08 — Automatic CPU / GPU Selection

Automatic CPU vs GPU selection for **map**, **reduce**, and **filter**. OpenMP (Numba), CUDA (Numba), and MPI suites plug in behind a shared Strategy/Factory contract; threshold and ML selectors choose the device.

See [PROJECT_DESCRIPTION.txt](PROJECT_DESCRIPTION.txt) and [IMPLEMENTATION_PLAN.md](IMPLEMENTATION_PLAN.md).

## Status

**Phase 0 contract frozen** — shared ABCs, registries, CLI, CSV schema, `SequentialBackend`, `MockBackend`, `JobExecutor`, `ForcedSelector`.

Person 1 and Person 2 can work in parallel from here.

## Team split

| Person 1 | Person 2 |
|----------|----------|
| `OpenMPBackend`, `CudaBackend`, `ThresholdSelector` | `MpiJobRunner`, suites, `MLSelector`, `ml/` |

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
pytest
```

## CLI (frozen contract)

```text
python -m prir.cli --op map|reduce|filter --n N --mode cpu|omp|cuda|auto|auto-ml|mock_cpu|mock_gpu
                  [--threads K] [--timing transfer|resident] [--log results/run.csv]
                  [--seed S] [--threshold T] [--calib-phase NAME]

python scripts/run_calibration.py --suite suites/calibrate.json --log results/calibration.csv

mpirun -n P python -m prir.mpi.runner --suite suites/test.json --log results/mpi.csv
```

Examples:

```bash
python -m prir.cli --op map --n 1000 --mode cpu --log results/run.csv
python -m prir.cli --op filter --n 5000 --mode mock_gpu --threshold 0.0
```

`auto` / `auto-ml` / `cuda` land on later tracks (`SelectorNotReady` / `BackendNotReady` until then).

### OpenMP (Track A1)

```bash
pip install -e ".[dev,omp]"
python -m prir.cli --op map --n 1048576 --mode omp --threads 4 --log results/run.csv
python scripts/omp_thread_sweep.py --log results/omp_thread_sweep.csv
```

## Contract checklist (Phase 0)

| Item | Value |
|------|--------|
| Dtype | `float64` (`prir.types.DEFAULT_DTYPE`) |
| Reduce / array rtol | `1e-5` (`REDUCE_RTOL`) |
| Map | `y = x*x + 0.5*x` |
| Reduce | sum |
| Filter | keep `x > threshold` |
| CSV columns | see `prir.types.CSV_COLUMNS` (14 fields, fixed order) |
| Mock timing | `t_ms = alpha + beta * n` (`mock_cpu` vs `mock_gpu` coeffs in `backends/mock.py`) |
| Registries | `OperationRegistry` / `BackendRegistry` / `SelectorRegistry` + `prir.bootstrap.ensure_defaults()` |

## Layout

```
src/prir/     package (ops, backends, selectors, runtime, mpi, cli)
ml/           train / metrics (Person 2)
suites/       JSON job suites
scripts/      calibration / report helpers
results/      run logs (gitignored)
docs/         report
tests/        pytest
```

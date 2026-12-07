# Online forecasting and monitoring of LoRaWAN link quality under concept drift — code and configurations

Anonymised artefact accompanying the paper (under review). It reproduces every number, table and figure of the
paper from a public dataset; no other data are used.

## 1. Data (public, not redistributed here)
Goldoni et al., *Computer Networks* 202 (2022) 108627, doi:10.1016/j.comnet.2021.108627, licence CC BY-SA 4.0.
```
git clone https://github.com/emanueleg/lora-rssi.git /tmp/lora-rssi
mkdir -p data/raw/goldoni2022
cp /tmp/lora-rssi/vineyard-2021_data/* data/raw/goldoni2022/
```
Expected files: `sensors_data.csv`, `weather_data.csv`, `combined_hourly_data.csv`, `nodes_coordinates.txt`.
`data/raw/` is never modified; derived data go to `data/processed/`.

## 2. Environment
```
python3 -m venv .venv && . .venv/bin/activate
pip install -r code/requirements.txt
```
Main results: Python 3.14.7 (EXP09 also uses `pmdarima==2.1.1`). EXP00 (replication of the ARIMA/ARIMAX baseline study) used Python 3.10.12 with
`statsmodels==0.15.0` and `pmdarima==2.1.1`.

## 3. Run (from the repository root)
| Step | Command | Paper |
|---|---|---|
| Data statistics | `python3 code/src/data_stats/rssi_snr_stats.py` | Sec. III, V |
| EXP00 replication | `python3 code/src/exp00/replicate_rojasguerra2024.py` | Sec. VI-A |
| EXP01 static vs updated | `python3 code/src/run.py --config experiments/configs/EXP01.yaml` | Sec. VI-B |
| EXP02 injected drift | `python3 code/src/run.py --config experiments/configs/EXP02.yaml` | Sec. VI-B, Fig. 1 |
| RQ1 checks (bias, tests) | `python3 code/src/run.py --config experiments/configs/RQ1CHK.yaml` | Sec. VI-B |
| EXP03 forecaster vs baselines | `python3 code/src/run.py --config experiments/configs/EXP03.yaml` | Sec. VI-C, Table I, Fig. 2 |
| EXP04 drift monitors | `python3 code/src/run.py --config experiments/configs/EXP04.yaml` | Sec. VI-C, Fig. 3 |
| EXP05 cost | `python3 code/src/run.py --config experiments/configs/EXP05.yaml` | Sec. VI-C |
| EXP07 ablations, windowed ridge, decisions | `python3 code/src/run.py --config experiments/configs/EXP07.yaml` | Sec. VI |
| EXP08 forgetting factor, recursive ridge | `python3 code/src/run.py --config experiments/configs/EXP08.yaml` | Sec. VI-C, Table I |
| EXP09 causal ARIMAX (about 70 min) | `python3 code/src/run.py --config experiments/configs/EXP09.yaml` | Sec. VI-C, Table I |
| EXP10 pooled vs per-device ridge, level vs residual target | `python3 code/src/run.py --config experiments/configs/EXP10.yaml` | Sec. V, VI-C, Table I |
| EXP11 pooled online recursive ridge | `python3 code/src/run.py --config experiments/configs/EXP11.yaml` | Sec. VI-C, Table I |
| EXP12 margin-loss warnings | `python3 code/src/run.py --config experiments/configs/EXP12.yaml` | Sec. VI-C |
| Figures | `python3 code/src/plots/make_figures.py` | Figs. 1–3 |
| Table I | `python3 code/src/tables/make_tables.py` | Table I |

Run the steps in this order: RQ1CHK needs EXP02 and EXP03 outputs; EXP08 and EXP10 compare with EXP07 outputs; make_tables needs EXP03, EXP07–EXP11. Each experiment
writes CSV tables to `results/tables/` and the environment (versions, configuration, seeds) to `results/logs/`.
All experiments use seeds 0–4; the forecasters are deterministic, so seeds vary only the injected drift.
Run time on a laptop CPU: from seconds to about 15 minutes per experiment (parallel over seeds), except EXP09 (about 70 minutes).

## 4. Layout
- `code/src/common/` – regular hourly series and strictly causal features (shared by all experiments)
- `code/src/wamie/moe.py` – the forecaster: per-device RLS experts with forgetting and online gate
- `code/src/drift/` – synthetic drift injection and `river` detector wrappers
- `code/src/expNN/` – one module per experiment, dispatched by `code/src/run.py` from `experiments/configs/EXPNN.yaml`
- `code/src/plots/`, `code/src/tables/` – figures and LaTeX table, generated only from `results/tables/*.csv`

Licence of this code: to be added by the authors at publication.

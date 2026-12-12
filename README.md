# Data, not models: a data-centric diagnosis of federated intrusion detection in the IoT

Code, audit results and every logged run for the paper

> A. M. Al-madani, X. Ying. *Data, not models: a data-centric diagnosis of what limits federated intrusion detection in the Internet of Things.* Manuscript, 2026.

The study audits six public IoT intrusion-detection benchmarks (CICIoT2023, Edge-IIoTset, N-BaIoT, UNSW-NB15,
BoT-IoT, IoT-23), cleans them with one leakage-free protocol and answers four questions: how clean the data are
(RQ1), what accuracy the data allow (RQ2), whether a detector trained elsewhere helps a new site (RQ3) and how much
unlabelled traffic adds to a few labels (RQ4). It adds model-agnostic diagnostics: k-NN class purity, the Bayes-error
range implied by the 1-NN error (Cover-Hart bounds), a network-gap ratio for two networks with the same schema, and a
label-budget law (k95).

## Repository layout

| Path | Content |
|---|---|
| `code/audit.py` | RQ1 audit of the raw releases: duplicates, conflicting labels, raw per-class samples for the leakage test |
| `code/nbaiot_f32conf.py` | N-BaIoT single-precision collapse check |
| `code/build_sites.py` | Builds the six cleaned sites (`data/<site>.npz`) with the ontology descriptors of every feature |
| `code/ontology.py` | Feature ontology (direction, quantity, statistic, time window, layer, protocol) and hashed name descriptors |
| `code/fedsem.py` | Site loader with the clean split, schema-agnostic Set Transformer, FedAvg |
| `code/study.py` | Experiments e2 (leakage), e3 (in-site ceilings), e4a (same-schema transfer), e4b (cross-schema federated onboarding), e5 (label efficiency) |
| `code/e6_diagnostics.py` | e6 (per-class GBDT, k-NN purity, 1-NN Bayes-error range) and e7 (network gap UNSW-NB15 vs BoT-IoT, t-SNE map) |
| `code/pilots/` | Pilot scripts that preceded the study (reported for transparency, not used in the paper) |
| `results/study_e*.jsonl` | Every run reported in the paper (10 seeds per configuration; 5 for e7) |
| `results/tsne_netflow.npz` | t-SNE coordinates used in the network-gap figure |
| `results/pilots/` | Logs of the pilot runs |
| `audit/*.json` | Audit results of the raw releases |
| `data/*.json` | Metadata of the cleaned sites (rows in and kept, classes, families) |
| `paper/make_results.py` | Builds every table and number of the paper |
| `paper/make_figures.py` | Builds every figure and the numbers of the diagnostics |
| `paper/figs/overview.tex` | TikZ source of the overview diagram |

## Data

All benchmarks are public; the raw files are not redistributed. Place the prepared inputs under `raw/`:

* `raw/prepared/{ciciot,edge,nbaiot}.npz` - CICIoT2023 (Merged01-02 CSV), Edge-IIoTset (ML-EdgeIIoT CSV) and N-BaIoT, prepared with `prep_data.py` of the FedCTX-IoT repository (https://github.com/Almadani1992/fedctx_iot_code)
* `raw/netflow/{unsw,botiot}.npz` - NF-UNSW-NB15-v3 and NF-BoT-IoT-v3 (University of Queensland), prepared with `code/prep_sites.py` of the AFTA repository (https://github.com/Almadani1992/afta_iot_code)
* `raw/iot23_raw.npz` - IoT-23 cleaned Zeek connection logs, arrays `X`, `family`, `feats` (ports removed)
* `raw/edge_ml.csv`, `raw/nbaiot/*.tar.gz` - raw files used by the audit

## Reproduce

Run everything from the repository root.

```bash
pip install -r requirements.txt
for b in edge nbaiot unsw botiot; do python code/audit.py $b; done   # RQ1 audit
python code/build_sites.py                 # cleaned sites -> data/
python code/study.py e2 --seeds 0-9        # likewise e3, e4a, e4b, e5
python code/e6_diagnostics.py e6 e7        # data diagnostics
python paper/make_results.py               # tables and numbers
python paper/make_figures.py               # figures
```

Everything runs on a two-core CPU.

## License

MIT, see `LICENSE`.

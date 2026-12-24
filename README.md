# Sampling Precision and Model Choice in Budgeted Interactive Segmentation

**Public reproducibility snapshot v13 (0.13.0).**

Clone or download the repository. The directly accessible repository tree contains the full source implementation, the fixed 467-record four-model main numerical panel, all nine principal reference CSV files and twelve figure files. It contains neither the manuscript nor editor correspondence.

## Reproduce the principal analysis (no inference)

Use Python 3.12 and a fresh output path:

```bash
git clone https://github.com/D20241113919-cpu/paa-budgeted-interactive-segmentation.git
cd paa-budgeted-interactive-segmentation/github
python -m pip install -r requirements-replay.txt
python -m unittest discover -s tests -v
bash replay13.sh .. ../replay_out
```

The replay uses 102,740 stored interactive trajectories (1,027,400 nominal clicks) and compares with the included reference CSV outputs. The source includes an optional full CPU prediction route involving external assets. The author reports independently completing and passing that route; this publication session did not rerun models or independently authenticate the additional fresh-run logs. The archived measured-data verification does not establish GPU latency or native logits.

## Verified upstream access

On 2026-12-24 the direct public tree was anonymously cloned and checked. All 13 pinned primary input files and both pinned source archives were retrieved anonymously; their complete SHA-256 digests matched the frozen values. See the [upstream access and license verification](UPSTREAM_ACCESS_VERIFICATION.md) for exact URLs, sizes, digests, the RClicks fallback and limitations. No model inference is needed to reproduce the principal analysis.

## Scope and data rights

- `github/`: original project code under MIT; third-party input sources, notices, pinned hashes and restoration instructions in `data_manifests/ASSET_PROVENANCE.md`.
- `readout/panel.npz`: computed metrics, attributed time, area fractions, public benchmark grouping labels, ordinal indexing and off-target flags; not source imagery or annotations. Group labels are retained for exact seed reproducibility.
- `full/`, `fullfig/`: reference outputs and figures.
- Three selected supplementary aggregate report tables. Auxiliary historical input arrays and detailed traces remain outside this public snapshot.
- Raw imagery, original dataset coordinates and masks, pretrained weights, private experiment archives and communications are not distributed. Obtain external assets from their upstream sources under the applicable terms. No inference is required for the main replay. See `github/README.md` for complete instructions, verification boundaries and attribution.

This is a reproducibility repository, not a trained model or a journal submission.

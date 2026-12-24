# Sampling Precision and Model Choice in Budgeted Interactive Segmentation

Version 0.13.0, public reproduction snapshot. Code and data have separate distribution scopes. Running the saved-data analysis does not require a predictor, network access or any third-party image.

## Route A · numerical replay of the paper

Use Python 3.12. This public archive contains the main numerical companion alongside the github folder. From the archive root enter the github directory, then run the commands below. Use a new output folder.

    python -m pip install -r requirements-replay.txt
    python -m unittest discover -s tests -v
    bash replay13.sh .. ../replay_out

The main replay runs five panel jobs, checks source exclusion, aggregate scores and costs, then rebuilds nine CSV tables (including one extended deadline sensitivity) and twelve figure files. The clock check does not refit schedules. Reproduction has been checked with NumPy 2.3.5, pandas 2.2.3, SciPy 1.17.0, Matplotlib 3.10.8 and Pillow 13.0.0. CSV comparisons require absolute and relative tolerance 1e-12. Fonts and backend versions can affect graphics bytes. Test failures must be resolved before interpreting a changed result.

The input readout/panel.npz is a finite panel of 467 records, five starts, eleven policy-seed paths, ten nominal steps, three channels and four checkpoints. Channel order is IoU, actual clicks, cumulative attributed path seconds. The last axis is SAM 2.1 Tiny, SAM 2.1 Small, SimpleClick and RITM. The other arrays store foreground fraction, per-record setup time, panel, group, duplicate-photo index and off-target flags. Group labels are needed for reproducible randomization. The raw human coordinates, image pixels and masks are not required by this numerical route.

Each setting charges the pilot independently. A charged, reduced-budget oracle is diagnostic only. Both oracle fits use target components and cannot be deployed. Pilot group selection is by source family, with exact-image overlap checked. All other plans exclude target predictions during fitting. The trajectory caps are 2H, 3H and 5H, H being the group count. For time sensitivity the same multipliers apply to H(2+5k) seconds. The fixed planning prices are illustrative. The evaluation charges measured setup, policy work and batch-allocated decoder times. It cannot predict live wall-clock latency. The second timer study is a separate archived two-SAM experiment.

## Secondary results

The source scripts are included, alongside selected aggregate report tables (CPU_medians.csv, common_support.csv, equal_spend.csv). The historical auxiliary input arrays and detailed trace tables are not included in this public snapshot; access to private evidence remains subject to source rights. No pilot example is counted twice in the main panel.

## Route B · fresh predictions (optional; author-reported independent run)

Only use this optional route in a new, authorized Linux x86_64 environment. Read data_manifests/ASSET_PROVENANCE.md. Obtain CPU PyTorch 2.15.0+cpu and a compatible torchvision build. Install the remaining packages with requirements.txt. Verify the expected provider assets in paaeval/common.py. An unavailable pin, hash mismatch or licensing restriction can prevent exact regeneration. Never bypass a failed integrity check.

    bash scripts/restore_public.sh
    bash fresh_cpu.sh

The author reports independently executing and passing the complete fresh prediction route. This release session did not repeat model inference or independently inspect additional fresh-run logs. This route performs inference. The script reconstructs the frozen panel by official row ordinals, validates the registry digest and runs each model in its own process. See configs/core_cpu_formal_reference.json for batch sizes and threads. The output directory results/formal must be private. validate_run.py checks new CPU archives against the recorded configuration and recomputes overlap. join_run.py aligns the models and feeds the same statistical scripts. A new run cannot be authenticated against the old return ledger by its own hashes. Compare the new identifiers, observed scores and masks with the original evidence separately. Timing equality across devices is not expected. The optional native, CUDA and extension modules describe software capabilities only.

## Publication scope

The MIT license covers original project code. It grants no permissions to third-party data or weights. The public main numerical companion contains measured IoU, click counts, attributed times, foreground area fractions, group labels from the public benchmark taxonomy and ordinal image/group indexing needed for exact randomization. It contains no images, coordinates, masks, original image filenames, native logits, private archive, credentials, or correspondence. The complete private evidence and auxiliary inputs are not distributed. Review data_manifests/ASSET_PROVENANCE.md for source terms and attribution. Code repository: https://github.com/D20241113919-cpu/paa-budgeted-interactive-segmentation. Public-access test and independently authenticated fresh-run logs are separate from the author-reported run.

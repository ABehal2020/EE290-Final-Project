# Decoding individual finger flexion from ECoG

**Aditya Behal, Vi Ha Nguyen, Jun Xun Ong and Wooseok Jung** · EE 290 final project

We compared seven decoders on the held-out recordings from BCI Competition IV Dataset 4. Offline, the GRU tracked finger movement more closely than ridge regression (mean Pearson *r* of 0.596 versus 0.442). In a simulated finger-selection task using causal high gamma, ridge completed 85% of trials and the GRU completed 70%. The participants never saw the simulated hand.

![VirtualHand](report/figures/07_virtual_hand.gif)

## Reproduce the report

With Git, [Git LFS](https://git-lfs.com/) and [uv](https://docs.astral.sh/uv/) installed, run the following from a terminal.

~~~sh
git lfs install
git clone https://github.com/ABehal2020/EE290-Final-Project.git
cd EE290-Final-Project
uv sync --locked
uv run --locked python reproduce.py
~~~

The last command runs the saved GRUs on the held-out recordings, checks 18 subject-level results, and writes the seven figure sources, two report tables and checkpoint scores to `outputs/report/`. It runs on CPU by default. Use `--device mps` on Apple Silicon or `--device cuda` with a CUDA-enabled PyTorch installation. All inputs and checkpoints for this command are included in the clone.

For an interactive walkthrough, run `uv run --locked jupyter lab notebooks` and open either notebook.

| Notebook | What to run it for |
|---|---|
| [Checkpoint replay](notebooks/01_checkpoint_replay.ipynb) | Run the offline and causal GRUs, score ridge’s archived predictions against the same glove labels, and compare participants and random seeds. |
| [Report figures and tables](notebooks/02_report_figures_and_tables.ipynb) | Recreate the figures and tables from the recorded measurements. This notebook runs independently of the first. |

## Where each result comes from

Numbers follow the **EE edition** of the report. Figure links open the full source image. The manuscript crops Figures 3 and 6 to the panels discussed in the text.

| EE deliverable | Analysis | Measurements used |
|---|---|---|
| [Figure 1 · Streaming system](report/figures/07_system.png) | [Streaming features, decoders and actuator](scripts/07_closed_loop.py) | [CPU timing](report/data/timing.csv) and [task outcomes](report/data/task.csv) |
| [Figure 2 · Held-out performance](report/figures/04_comparison.png) | [Ridge versus GRU](scripts/04_comparison.py) | [Subject scores, seed ranges and chance levels](report/data/accuracy.csv) |
| [Figure 3 · Gain and offset](report/figures/04_gain_offset.png) | [Decomposition of R²](scripts/04_comparison.py) | [Per-finger correlation, gain and offset](report/data/gain_offset.csv) |
| [Figure 4 · Calibration on a new subject](report/figures/05_transfer.png) | [Cross-subject transfer](scripts/05_cross_subject.py) | [Calibration length, subject and seed](report/data/transfer.csv) |
| [Figure 5 · Virtual hand](report/figures/07_closed_loop.png) | [Actuation and window selection](scripts/07_closed_loop.py) | [Ten seconds of measured and decoded hand positions](report/data/hand_window.csv) |
| [Figure 6 · Finger-selection task](report/figures/07_task.png) | [Target, dwell and success rules](scripts/07_closed_loop.py) | [Per-subject outcomes and added latency](report/data/task.csv) |
| [Figure 7 · Delay and accuracy](report/figures/08_latency.png) | [Filter banks and output lag](scripts/08_tradeoffs.py) | [Filter configurations](report/data/filter_banks.csv) and [decoder lags](report/data/lag.csv) |
| [Table I · Test correlation by decoder and input](report/tables/decoder_accuracy.md) | [Linear models](scripts/02_linear_decoders.py), [neural models](scripts/03_neural_decoders.py) | [Test scores](report/data/accuracy.csv) |
| [Table II · Two causal decoders as systems](report/tables/causal_systems.md) | [Streaming](scripts/07_closed_loop.py), [engineering trade-offs](scripts/08_tradeoffs.py) | [Task outcomes](report/data/task.csv), [timing](report/data/timing.csv), [weight sizes](report/data/compute.csv), [filter delays](report/data/filter_banks.csv) and [robustness](report/data/robustness.csv) |

The four scored fingers are thumb, index, middle and little. In Figure 2 the GRU bars show seed 0 (*r* = 0.586 for LMP+HG), with whiskers spanning three seeds. Table I averages the three seeds (*r* = 0.596). The raw-voltage GRU had one seed. In Table II, task success is the mean of three subject-level success rates. CPU timings are measurements from the original run and depend on hardware. The [history-length experiment](report/data/history.csv) supplies the one-second GRU result discussed in the engineering section.

## Data and saved models

The [competition files](data/raw/) contain all three original MATLAB recordings and all three held-out label files. Git LFS stores the three large recordings. Each subject has 400 seconds of training data and 200 seconds of test data. Within `subN_comp.mat`, `train_data` and `test_data` are the 1-kHz ECoG arrays and `train_dg` is the training glove signal. The separate `subN_testlabels.mat` contains `test_dg`. The analysis averages 40 samples per bin.

The [12 GRU checkpoints](checkpoints/) include the model configuration, feature and target scalers, and fitted weights. For each subject the release includes all three offline LMP+HG seeds and the seed-0 causal GRU that drove the virtual hand. The [replay inputs](report/inputs/) contain the test LMP, offline and causal high gamma, and the original two ridge prediction arrays. The original ridge runs saved predictions. Their coefficients can be rebuilt with script 02.

Dataset providers: Kai J. Miller (University of Washington) and Gerwin Schalk (Wadsworth Center). See the [competition task description](https://www.bbci.de/competition/iv/desc_4.pdf), [original recordings](https://www.bbci.de/competition/iv/#dataset4), [test labels](https://www.bbci.de/competition/iv/results/) and [competition review](https://doi.org/10.3389/fnins.2012.00055). The FingerFlex comparison follows [Lomtev, Kovalev and Timchenko](https://arxiv.org/abs/2211.01960).

## Rebuild from the recordings

The optional rebuild runs preprocessing, model selection and training, transfer, streaming and engineering experiments. It writes new features to `data/processed/` and new models, predictions, tables and figures to `outputs/`. The costly stages are the wavelet features, network search, cross-subject fits and history sweep. A full run can take hours. Repeated runs reuse compatible checkpoints created in `outputs/models/`.

~~~sh
uv run --locked python rebuild.py all --device auto
~~~

Run a single stage by name, for example `uv run --locked python rebuild.py 01_preprocessing_features`. Run stages in the order listed by `python rebuild.py --help`. The stage numbers match those cited in the manuscript. [Evaluation](scripts/00_evaluation.py) defines the baseline and [preprocessing](scripts/01_preprocessing_features.py) builds the two signal paths. The [decoder implementations](src/finger_flexion/) are shared by training and replay.

To exercise the training code quickly, run `uv run --locked python scripts/smoke_training.py --device cpu`. This fits a small ridge model and runs two epochs of each neural architecture on 16 seconds of training data. It checks checkpoint save/load in a temporary directory. The same command accepts `mps` and `cuda`.

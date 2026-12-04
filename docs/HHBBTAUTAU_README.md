# SPANet jet assignment for HH→bbττ

This document describes the SPANet models that select the **H→bb jets** and the **VBF jets** in HH→bbττ events. It covers the input files, the jet collection, the truth labels, the training, how the two jet pairs are chosen, and how to use the trained model. It is meant to be detailed enough to reproduce the trainings and the results.

It describes the **v3 models** (November 2026): PNet inputs, 20 epochs with one cosine learning-rate decay, and two models split by event number (even/odd).

The training and the model do not depend on a particular analysis framework. We produced the input files with the ColumnFlow `hh2bbtautau` analysis, but any framework that can write the input files (section 3) and run a PyTorch model (section 11) can be used.

---

## 1. Overview

```
1. Input files                  2. This repository                                  3. Using the model

parquet files, one per   ──▶    convert_hh_bbtautau_parquet.py
sample:                         computes the truth labels, writes HDF5
- a jet collection                         │
- GenPart, GenJet, LHEPart                 ▼
- event, run, lumi              build_evenodd_hdf5.py
                                splits by event number into train / validation / test
                                           │
                                           ▼
                                python -m spanet.train
                                (SPANet's data loader reads the HDF5 files)
                                           │
                                           ▼
                                export_hh_bbtautau_spanet.py               ──▶    .pt2 model file
                                                                                  in:  jet features + mask
                                                                                  out: chosen jet pairs + scores
```

1. **Input files.** Parquet files with one row per event. They contain a jet collection, the generator-level collections needed for the truth, and the event number (section 3).
2. **This repository.**
   - The converter reads the parquet files and computes the truth labels by matching generator-level quarks to the jets (section 6). It writes HDF5 files in SPANet's format (section 7).
   - SPANet's data loader reads these HDF5 files for training and evaluation.
3. **Using the model.** The trained model is exported as one PyTorch file (`.pt2`). It takes the jets of an event and returns the chosen H→bb and VBF jets with their scores (section 11).

The network has two **branches**, one per jet pair:

| Branch | Names of its two jets (event file) | Meaning |
|---|---|---|
| `higgs_bb` | `b1`, `b2` | the two jets from the H→bb decay |
| `vbf` | `q1`, `q2` | the two VBF jets |

For each branch the network gives:

- an **assignment** probability for every jet pair: how likely this pair is the right one, if the pair is in the event;
- a **detection** probability: how likely it is that the pair is in the event at all.

The order of the two jets in a pair does not matter: (b1, b2) and (b2, b1) are the same pair.

---

## 2. Samples

Simulated signal samples of the CMS Run 3 HH→bbττ analysis for 2022 and 2023, in the UHH custom NanoAOD v14 format (`NanoAODv14UHH`). The dataset definitions (names, DAS paths, numbers of events) come from [cmsdb](https://github.com/uhh-cms/cmsdb):

| Era | cmsdb campaign | Short name |
|---|---|---|
| 2022 preEE | `run3_2022_preEE_nano_uhh_v14_trg_v15` | `22pre_v14` |
| 2022 postEE | `run3_2022_postEE_nano_uhh_v14_trg_v15` | `22post_v14` |
| 2023 preBPix | `run3_2023_preBPix_nano_uhh_v14_trg_v15` | `23pre_v14` |
| 2023 postBPix | `run3_2023_postBPix_nano_uhh_v14_trg_v15` | `23post_v14` |

Example DAS path (VBF HH SM, 2023 preBPix):

```
/VBFHHto2B2Tau_CV_1_C2V_1_C3_1_TuneCP5_13p6TeV_madgraph-pythia8/Run3Summer23MiniAODv4_NanoAODv14UHH-130X_mcRun3_2023_realistic_v15-v3/NANOAODSIM
```

The DAS paths of the other samples are in the cmsdb campaign files, under the dataset names below.

| Process | cmsdb dataset names | `process_type` |
|---|---|---|
| VBF HH | `hh_vbf_hbb_htt_kv1_k2v1_kl1_madgraph` (SM), `..._kv1_k2v0_kl1_...`, `..._kv1p74_k2v1p37_kl14p4_...`, `..._kv2p12_k2v3p87_klm5p96_...`, `..._kvm0p012_k2v0p03_kl10p2_...`, `..._kvm0p758_k2v1p44_klm19p3_...`, `..._kvm0p962_k2v0p959_klm1p43_...`, `..._kvm1p21_k2v1p94_klm0p94_...`, `..._kvm1p6_k2v2p72_klm1p36_...`, `..._kvm1p83_k2v3p57_klm3p39_...` | 1 |
| ggF HH | `hh_ggf_hbb_htt_kl0_kt1_powheg`, `..._kl1_kt1_...`, `..._kl2p45_kt1_...`, `..._kl5_kt1_...` | 0 |

- In total about 7.9 M VBF HH and 3.4 M ggF HH events pass the selection (section 3), for 2022 + 2023.
- Only signal is used in training (section 8.5).
- `process_type` is stored in the HDF5 files, but it is not used in the training.

---

## 3. Input files

### 3.1 What the converter needs

Parquet files, one row per event, with these columns:

| Columns | Used for |
|---|---|
| a jet collection (default name `SPANetJet`, section 4) with `pt`, `eta`, `phi`, `mass` and the tagger scores used as inputs | network inputs; the truth labels are positions in this collection |
| `GenPart.{pt,eta,phi,mass,pdgId,status,genPartIdxMother}` | H→bb truth (section 6.1) |
| `LHEPart.{pt,eta,phi,mass,pdgId,status}`, `GenJet.{pt,eta,phi,mass}` | VBF truth (section 6.2) |
| `event`, `run`, `luminosityBlock` | even/odd split |
| optional: `hhbtag`, `vbfjtag` per jet | only to compare with the existing taggers |

Apart from the jet collection, these are standard NanoAOD branches.

### 3.2 How we produced them

We used the ColumnFlow `hh2bbtautau` analysis: the reduced events (`cf.MergeReducedEvents`) with the default calibration, selection and reduction.

- The jets have the jet energy corrections applied.
- Only events that pass the analysis selection are kept: trigger, a lepton pair (eτh, μτh or τhτh), and the jet selection. So the training events are the events the analysis uses.
- The `SPANetJet` collection is built in the jet selection (section 4).

To produce the inputs another way: apply the analysis event selection, build the jet collection as in section 4, and write the columns of 3.1.

---

## 4. SPANetJets

`SPANetJet` is the jet collection the network sees, in training and when the model is applied.

**Why this collection?**

- SPANetJets are the same jets the existing VBF tagger (vbfjtag) uses: all jets that pass the cuts in 4.1, up to |η| < 4.7.
- The existing taggers each use only part of this list:
  - hhbtag only considers the central jets (|η| < 2.5) and picks the two b-jets;
  - vbfjtag then considers the remaining jets and picks the two VBF jets.
- SPANet chooses both pairs from the whole list at the same time. So the list must contain both the central b-jet candidates and the forward VBF candidates.

**Is this collection required?**

- No. The converter can use any jet collection in the parquet files (`--source-collection <name>`).
- The jets do not need to carry any truth information. The converter computes the truth labels by matching the generator-level quarks of the same event to the jets (section 6).
- The model has to be applied to the **same jet definition it was trained on**. Jets with different cuts look different to the network; a new definition means new input files and a new training.

### 4.1 Definition

A SPANetJet is an AK4 jet from the NanoAOD `Jet` collection (with jet energy corrections) that passes:

| Requirement | Value |
|---|---|
| Jet ID | tight (JetMET recommendation) |
| Distance to the selected leptons | ΔR > 0.5 to the selected τh (one in eτh/μτh, two in τhτh) and to the selected electrons and muons |
| Run-3 "horn" cut | jets with pT ≤ 50 GeV in the 2.5 < \|η\| < 3.0 region are removed (JetMET recommendation) |
| pT | > 20 GeV |
| \|η\| | < 4.7 |

There is no b-tag or other tagger requirement, and no pileup-ID requirement.

- The jets are **sorted by pT**, highest first. The network does not use the order, but the truth labels and the model output are positions in this sorted list.
- **At most 16 jets** go into the network. In our samples no event has more than 15 SPANetJets.

### 4.2 Tagger scores stored for comparison

The parquets also contain the scores of the existing taggers for each SPANetJet. They are only used to compare with SPANet, never as SPANet inputs.

- `hhbtag`: only central jets (|η| < 2.5) have a score.
- `vbfjtag`: every jet except the two chosen by hhbtag has a score.
- Jets without a score have −99999. The 2022 samples have no `vbfjtag` scores, so comparisons with the taggers use 2023 only.

---

## 5. Network inputs

### 5.1 Features

Event file `event_files/vbf_hh_bbtautau_pnet4.yaml`, eight features per jet:

| Feature | Preprocessing | Notes |
|---|---|---|
| `mass` | log(x + 1), then standardised | GeV |
| `pt` | log(x + 1), then standardised | GeV |
| `eta` | standardised | |
| `phi` | standardised | |
| `btagPNetB` | none | −1 for jets outside \|η\| < 2.5 |
| `btagPNetCvB` | none | −1 for jets outside \|η\| < 2.5 |
| `btagPNetCvL` | none | −1 for jets outside \|η\| < 2.5 |
| `btagPNetQvG` | none | −1 when there is no score (5.2) |

- "Standardised" means: minus the mean, divided by the standard deviation, both taken from the training file. SPANet computes them and stores them in the model, so the user never has to apply them.
- There are no event-level inputs (no leptons, taus or MET).
- The UParT scores are empty in the 2022–2023 samples, so they are not used.

Two other event files were used to compare input choices:

| Event file | Features |
|---|---|
| `vbf_hh_bbtautau_5features.yaml` | kinematics + DeepJet b-tag (`btagDeepFlavB`) |
| `vbf_hh_bbtautau_pnetb.yaml` | kinematics + PNet b-tag (`btagPNetB`) |

### 5.2 Missing scores, padding and mask

- **Missing tagger scores.** NanoAOD uses negative values when a tagger has no score: −1 for PNet B/CvB/CvL outside the tracker, and sometimes −10 for PNet QvG. The converter sets **every negative tagger value to −1**, so the network sees one value for "no score".
- **Padding.** Every event is filled up to 16 jets with zeros. The mask (`INPUTS/Source/MASK`) says which entries are real jets.

---

## 6. Truth definitions

The truth labels are **positions in the event's SPANetJet list** (0-based, pT order).

- A label is either complete (two different positions) or missing (both −1). There are no half labels.
- ΔR = √(Δη² + Δφ²), with Δφ taken in [−π, π].
- Code: `utils/convert_hh_bbtautau_parquet.py`. Checks: `utils/validate_hh_bbtautau_truth.py`.

### 6.1 H→bb jets (`b1`, `b2`)

1. **Find the two b-quarks.** In `GenPart`, take the particles with |pdgId| = 5 whose mother is a Higgs boson (|pdgId| = 25).
   - If at least two of them have `status == 23` (outgoing particles of the hard process), use those.
   - Otherwise use all of them.
   - Take the first two.
2. **Find their jets.** For each b-quark, find the closest SPANetJet in ΔR.
3. **Accept** the label only if both jets are within ΔR < 0.4 and they are two different jets.

So the label is a **reconstructed jet**, not the quark. It includes all detector effects, such as energy lost to neutrinos from b-decays. This is why the mass of the true jet pair is not exactly 125 GeV.

There is no label when:

- a b-quark has no SPANetJet within 0.4 (too soft, too forward, or its jet failed the cuts of 4.1);
- both b-quarks end up in the same jet (very boosted Higgs).

### 6.2 VBF jets (`q1`, `q2`)

VBF labels exist **only in VBF HH samples**. ggF HH events never have a VBF label, so they teach the network that there is often no VBF pair.

1. **Find the two VBF quarks.** In `LHEPart`, take the outgoing quarks of the hard process: `status == 1`, |pdgId| ≤ 6 and |pdgId| ≠ 5 (no gluons, no b-quarks). Take the first two.
2. **Quark → GenJet.** For each quark, find the closest `GenJet`. Both must be within ΔR < 0.4 and they must be two different GenJets.
3. **GenJet → SPANetJet.** For each GenJet, find the closest SPANetJet, leaving out the two H→bb label jets. Both must be within ΔR < 0.3 and they must be two different jets.

If any step fails, the event has no VBF label.

- The GenJet step is there because the LHE quark is the parton before showering. The GenJet is the particle-level jet that the reconstructed jet should match.
- Leaving out the H→bb jets in step 3 makes sure a jet is never both an H→bb jet and a VBF jet.

### 6.3 How often the labels exist

Test events, 2022 + 2023:

| Sample | H→bb label | VBF label | Both labels (all four quarks have a jet) |
|---|---|---|---|
| ggF HH | 62% | – | – |
| VBF HH | 63% | 38% | 22% |

On average an event has 3.3 (ggF) or 3.5 (VBF) SPANetJets.

### 6.4 Efficiency definitions

- **H→bb efficiency:** among events with an H→bb label, the fraction where the chosen H→bb pair is exactly the label pair. Giving no pair counts as wrong.
- **VBF efficiency:** among VBF HH events with **both** labels (all four quarks have a jet), the fraction where the chosen VBF pair is exactly the label pair. Without both b-jets the event cannot be used as a VBF HH→bbττ event anyway.
- **Both pairs right:** among VBF HH events with both labels, the fraction where both chosen pairs are exactly right.
- **Fake VBF pairs:** the fraction of ggF HH events (which have no VBF jets) where a VBF pair is claimed. For SPANet: VBF detection probability > 0.5. For vbfjtag: any pair.
- **Taggers, as used in the analysis:** hhbtag takes the two jets with the highest hhbtag score; then vbfjtag takes the two jets with the highest vbfjtag score among the rest.
- SPANet and the taggers are always compared on the same events.

The validation metric logged during training (`validation_vbf_accuracy`) uses all events with a VBF label, so it is lower than the VBF efficiency above.

---

## 7. HDF5 files

### 7.1 Content

```
INPUTS/Source/MASK                      bool  [N, 16]   which entries are real jets
INPUTS/Source/<feature>                 float [N, 16]   all jet features (kinematics, DeepJet, PNet, UParT)
INPUTS/Source/hhbtag, vbfjtag           float [N, 16]   optional, only for comparisons
TARGETS/higgs_bb/b1, b2                 int64 [N]       jet position or -1
TARGETS/vbf/q1, q2                      int64 [N]       jet position or -1
CLASSIFICATIONS/EVENT/process_type      int64 [N]       0 ggF, 1 VBF (not used in training)
METADATA/event, run, luminosityBlock    uint64 [N]      used for the even/odd split, not read by SPANet
```

All features are stored. The event file decides which ones the network uses.

### 7.2 Converting the parquet files

One HDF5 file per era and dataset (use `--process-type ggf` for ggF samples):

```bash
python utils/convert_hh_bbtautau_parquet.py <parquet directory of one dataset> \
    -o parts/<era>/<dataset>.h5 \
    --process-type vbf \
    --max-jets 16 \
    --extra-features hhbtag vbfjtag \
    --compression lzf
```

Default matching values: ΔR < 0.4 for b-quark → jet, ΔR < 0.4 for VBF quark → GenJet, ΔR < 0.3 for GenJet → jet.

`scripts/convert_vbf_hh_bbtautau_v2.sh` is the Slurm array script we used (one job per era and dataset). It contains paths of our cluster, so adapt it before using it (section 12).

### 7.3 Even/odd split

```bash
python utils/build_evenodd_hdf5.py parts/ --output-dir . --prefix vbf_ggf_ --val-fraction 0.1
```

This writes six files:

| File | Events |
|---|---|
| `vbf_ggf_even_train.h5` | even event numbers, 90% |
| `vbf_ggf_even_val.h5` | even event numbers, the other 10% (random) |
| `vbf_ggf_even_test.h5` | all odd event numbers |
| `vbf_ggf_odd_train.h5`, `_val.h5`, `_test.h5` | the same with even and odd swapped |

- The "even" model is trained on even event numbers and tested on odd ones, and the other way round. Each model is only ever applied to events it has not seen.
- hhbtag and vbfjtag use the same even/odd scheme.
- Size per model: about 5.0 M training events (1.5 M ggF, 3.5 M VBF), 0.56 M validation events, 5.6 M test events.

The Slurm script is `scripts/build_vbf_hh_bbtautau_v2_inputs.sh`.

---

## 8. Training

### 8.1 Command

For each parity (`even`, `odd`):

```bash
python -m spanet.train \
    -ef event_files/vbf_hh_bbtautau_pnet4.yaml \
    -of options_files/vbf_hh_bbtautau/v3_cosine20.json \
    -tf vbf_ggf_even_train.h5 \
    -vf vbf_ggf_even_val.h5 \
    -l <output directory> -n <run name> \
    -b 512 -g 1 \
    --val-check-interval 0.1
```

- `--val-check-interval 0.1` runs the validation every 0.1 epoch. This option was added in this fork.
- One training takes about 19 hours on one NVIDIA L40 GPU.
- `scripts/train_vbf_hh_bbtautau_v2_evenodd_gpu.sh` is the Slurm script we used. Settings are passed as environment variables, e.g. `PARITY=even OPTIONS_FILE=... EVENT_FILE=... VAL_CHECK_INTERVAL=0.1 sbatch scripts/train_vbf_hh_bbtautau_v2_evenodd_gpu.sh`. It contains paths of our cluster, so adapt it before using it (section 12).

### 8.2 Settings (`options_files/vbf_hh_bbtautau/v3_cosine20.json`)

| Setting | Value |
|---|---|
| Network | 128-dimensional transformer, 6 encoder layers, 3 extra layers per branch, 8 attention heads; 9.2 M parameters |
| Optimiser | AdamW, learning rate 3·10⁻⁴, 1 epoch warm-up, then one cosine decay over 20 epochs (no restarts) |
| Regularisation | dropout 0.2, weight decay 3·10⁻⁴, gradient clipping 1.0 |
| Event weights | per branch, events with and without the pair count equally |
| Events | events with only one pair, or none, are also used |
| Best checkpoint | the one with the highest validation H→bb accuracy |

### 8.3 Loss

For each branch:

```
L = − log P(true pair)          (only if the event has this label)
    + BCE(detection, label exists)
```

- The first term trains the assignment: the true pair should get a high probability.
- The second term trains the detection: it should be close to 1 when the label exists and close to 0 when it does not.
- The total loss is the sum over the two branches.

### 8.4 Chosen checkpoints

| Model | Best epoch | Validation H→bb accuracy |
|---|---|---|
| even | 14 | 97.06% |
| odd | 16 | 97.01% |

### 8.5 Why only signal

The model only selects jets. Background events have no H→bb or VBF pair, so they would only train the detection probabilities, which would then become a signal-vs-background classifier. That is the job of the analysis classifier. The ggF HH events already teach the VBF branch that there is often no VBF pair.

---

## 9. Choosing the two pairs

Each branch picks its best pair on its own, but a jet can only belong to one pair. The two pairs are chosen like this:

1. **Score each branch:** log P(best pair) + log P(detection). The H→bb branch gets **+3.6** extra.
2. **The branch with the higher score chooses first** and takes its best pair. On a tie, H→bb chooses first.
3. **The other branch** takes its best pair among the remaining jets. If fewer than two jets are left, it gets no pair.

- The +3.6 gives H→bb priority: H→bb keeps a jet both branches want, unless the VBF pair is e^3.6 ≈ 37 times more likely.
- The value comes from a scan: it is the smallest priority at which the H→bb efficiency is within 0.1 points of its maximum. In events where all four quarks have a jet, the VBF efficiency hardly depends on it (96.5% without priority, 96.4% with the maximum).
- The reported **assignment score** of a pair is its probability, counting (b1, b2) and (b2, b1) together.
- The options file still contains an older value (`"decoding_branch_offsets": {"higgs_bb": 3.8}`); for evaluation and export, 3.6 is given explicitly.

---

## 10. Evaluation and results

```bash
python utils/evaluate_hh_bbtautau_model.py <run directory>/version_0 \
    -o predictions_even_test.h5 \
    --split test --test-file vbf_ggf_even_test.h5 \
    --detection-weighted-offsets higgs_bb=3.6 --gpu
```

For each branch, the output contains the chosen pair, whether a label exists, whether the chosen pair is right, and the assignment and detection probabilities. `scripts/evaluate_vbf_hh_bbtautau_gpu.sh` is the Slurm version.

Results on 2023 test events, same events for SPANet and the taggers:

| | SPANet v3 | hhbtag + vbfjtag |
|---|---|---|
| H→bb, ggF HH | 95.7% | 93.1% |
| H→bb, VBF HH | 97.5% | 94.1% |
| VBF pair, VBF HH (all four quarks have a jet) | 96.4% | 89.0% |
| Both pairs right, VBF HH | 95.5% | 87.4% |
| Fake VBF pairs in ggF HH | 6.7% | 34.8% |

---

## 11. Using the trained model

### 11.1 Export

```bash
python utils/export_hh_bbtautau_spanet.py <run directory>/version_0 \
    --checkpoint <best checkpoint> \
    -o spanet_v3pnet_traineven_applyodd_dw3p6_v2.pt2 \
    --decoding detection_weighted --detection-weighted-offsets higgs_bb=3.6
```

This writes one `.pt2` file (PyTorch `torch.export`) per model. The pair choice of section 9 is built into the file, so it returns the final pairs. The file also does the preprocessing: the log transform, the standardisation, and setting negative tagger scores to −1 (section 5.2), so it takes raw NanoAOD values.

| File | Trained on | Apply to |
|---|---|---|
| `spanet_v3pnet_trainodd_applyeven_dw3p6_v2.pt2` | odd event numbers | even event numbers |
| `spanet_v3pnet_traineven_applyodd_dw3p6_v2.pt2` | even event numbers | odd event numbers |

### 11.2 Running it

For each event:

1. **Build the jet list:** the SPANetJets of section 4.1, sorted by pT, at most 16.
2. **Build the inputs:**
   - `features`: float32, shape `[events, 16, 8]`, the features of section 5.1 in exactly that order (`mass, pt, eta, phi, btagPNetB, btagPNetCvB, btagPNetCvL, btagPNetQvG`). Use the raw values; the model does the log, the standardisation and the −1 for missing tagger scores itself.
   - Fill missing jets with zeros.
   - `mask`: bool, shape `[events, 16]`, `True` for real jets.
3. **Pick the model:** even event numbers → `..._applyeven_...`, odd event numbers → `..._applyodd_...`.
4. **Run it:**

   ```python
   import torch

   model = torch.export.load("spanet_v3pnet_trainodd_applyeven_dw3p6_v2.pt2").module()
   hhb_idx, vbf_idx, hhb_det, vbf_det, hhb_assign, vbf_assign = model(features, mask)
   ```

5. **Read the output:**

| Output | Shape | Meaning |
|---|---|---|
| `hhb_idx` | `[events, 2]` | positions of the two H→bb jets in the jet list; −1 if no pair |
| `vbf_idx` | `[events, 2]` | positions of the two VBF jets; −1 if no pair |
| `hhb_det`, `vbf_det` | `[events]` | detection probabilities |
| `hhb_assign`, `vbf_assign` | `[events]` | assignment probability of the chosen pair |

The positions refer to the sorted jet list of step 1. To use the VBF pair only when SPANet thinks it exists, cut on `vbf_det` (e.g. > 0.5).

In the ColumnFlow `hh2bbtautau` analysis, these steps are done by the producer `hbt/production/spanet.py`. It writes the chosen jets as the collections `SPANetHHBJet` and `SPANetVBFJet`.

---

## 12. Files in this repository

| Purpose | Files |
|---|---|
| Parquet → HDF5 (truth labels) | `utils/convert_hh_bbtautau_parquet.py` |
| Truth checks | `utils/validate_hh_bbtautau_truth.py`, `utils/plot_hh_bbtautau_matching.py`, `notebooks/vbf_hh_bbtautau_truth_validation.ipynb` |
| Even/odd split | `utils/build_evenodd_hdf5.py` |
| Event files | `event_files/vbf_hh_bbtautau_pnet4.yaml` (v3), `vbf_hh_bbtautau_pnetb.yaml`, `vbf_hh_bbtautau_5features.yaml` |
| Training options | `options_files/vbf_hh_bbtautau/v3_cosine20.json` (v3) |
| Choosing the pairs | `spanet/network/prediction_selection.py` |
| Evaluation | `utils/evaluate_hh_bbtautau_model.py` |
| Export | `utils/export_hh_bbtautau_spanet.py` |
| Slurm scripts | `scripts/convert_vbf_hh_bbtautau_v2.sh`, `scripts/build_vbf_hh_bbtautau_v2_inputs.sh`, `scripts/train_vbf_hh_bbtautau_v2_evenodd_gpu.sh`, `scripts/evaluate_vbf_hh_bbtautau_gpu.sh` |

The Slurm scripts are the ones we used on our cluster. They contain our input/output directories, the repository path, and they start Python through `run.sh` (our container). To use them elsewhere, change these paths, or run the Python commands of sections 7–11 directly.

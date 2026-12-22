# CUB-200-2011 training dynamics and pruning

Use PowerShell from the project root with Python 3.10+, Git and SAS 9.4 with SAS/STAT. Start from a clean checkout; completed runs are skipped.

## Setup

1. Create a Python environment and download the DINOv3 source:

   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   python -m pip install torch torchvision numpy pandas pillow scipy
   git clone https://github.com/facebookresearch/dinov3.git .\dinov3
   New-Item -ItemType Directory -Force -Path .\weights, .\datasets
   ```

   For GPU support, use the [PyTorch installer](https://pytorch.org/get-started/locally/) for your CUDA version.

2. Request [DINOv3 weights from Meta](https://ai.meta.com/resources/models-and-libraries/dinov3-downloads/). From the approval email, download **ViT-S/16 distilled (LVD-1689M)**, not ViT-S+/16. Save it as `weights\dinov3_vits16_pretrain_lvd1689m.pth`.

3. Download [CUB-200-2011 from Caltech](https://data.caltech.edu/records/65de6-vp158). Extract it so `datasets\CUB_200_2011\` directly contains `images\`, `images.txt`, `image_class_labels.txt` and `train_test_split.txt`.

4. Set the local paths and cache the features once:

   ```powershell
   $env:DINOV3_REPO_DIR = (Resolve-Path .\dinov3).Path
   $env:DINOV3_WEIGHTS = (Resolve-Path .\weights\dinov3_vits16_pretrain_lvd1689m.pth).Path
   python features.py
   ```

## 1. Score the training samples (Python)

```powershell
python experiment.py score
python experiment.py export
```

## 2. Rank samples (SAS)

In all SAS blocks, replace `D:\sas_final_project\results` with the absolute path to your `results` folder on the SAS machine.

```sas
/* Explicit lengths prevent score/s10 through score/s19 being truncated. */
data dyn;
  length run $32;
  infile "D:\sas_final_project\results\score_per_sample.csv" dsd firstobs=2 truncover lrecl=32767;
  input run :$32. seed epoch image_id label correct loss p_true margin;
run;

proc sort data=dyn;
  by seed image_id epoch;
run;

/* ---- per-run, per-image statistics ---- */
data per_run;
  set dyn;
  by seed image_id;
  retain n_ep sum_loss late_sum late_n corr_sum sum_p sumsq_p sum_margin
         n_forget first_learned last_wrong prev;

  if first.image_id then do;
    n_ep=0; sum_loss=0; late_sum=0; late_n=0; corr_sum=0;
    sum_p=0; sumsq_p=0; sum_margin=0;
    n_forget=0; first_learned=.; last_wrong=0; prev=.;
  end;

  n_ep + 1;
  sum_loss + loss;
  corr_sum + correct;
  sum_p + p_true;
  sumsq_p + p_true**2;
  sum_margin + margin;
  if epoch > 37 then do; late_sum + loss; late_n + 1; end;

  if correct = 1 and missing(first_learned) then first_learned = epoch;
  if correct = 0 then last_wrong = epoch;
  if prev = 1 and correct = 0 then n_forget + 1;
  prev = correct;

  if last.image_id then do;
    mean_loss        = sum_loss / n_ep;
    late_mean_loss   = late_sum / late_n;
    error_rate       = 1 - corr_sum / n_ep;
    mean_confidence  = sum_p / n_ep;
    confidence_sd    = sqrt(max(0, sumsq_p / n_ep - (sum_p / n_ep)**2));
    mean_margin      = sum_margin / n_ep;
    forgetting_count = n_forget;
    if missing(first_learned) then first_learned = n_ep + 1;   /* never learned */
    epoch_stable     = ifn(correct = 1, last_wrong + 1, n_ep + 1);
    output;
  end;

  keep seed image_id label n_ep mean_loss late_mean_loss error_rate mean_confidence
       confidence_sd mean_margin forgetting_count first_learned epoch_stable;
run;

ods html5 close;
ods html5 path="D:\sas_final_project\results" (url=none)
          file="sas_difficulty.html" style=htmlblue;
ods graphics off;

/* Check that each of the 20 seeds has 5,394 images with 50 epochs each. */
proc freq data=per_run;
  tables seed n_ep;
run;

/* ---- average over the 20 scoring runs ---- */
proc means data=per_run noprint nway;
  class image_id label;
  var mean_loss late_mean_loss error_rate mean_confidence confidence_sd
      mean_margin forgetting_count first_learned epoch_stable;
  output out=sample_stats(drop=_type_ _freq_) mean=;
run;

/* ---- explore: which images look hardest? ---- */
proc sort data=sample_stats out=explore;
  by descending mean_loss;
run;
proc print data=explore(obs=20); run;

proc corr data=sample_stats;
  var mean_loss late_mean_loss error_rate forgetting_count epoch_stable;
run;

/* ---- composite difficulty score: mean percentile rank (higher = harder) ---- */
proc rank data=sample_stats out=ranked fraction ties=mean;
  var mean_loss late_mean_loss error_rate forgetting_count epoch_stable;
  ranks r_loss r_late r_err r_forget r_stable;
run;

data ranking;
  set ranked;
  score = mean(of r_loss r_late r_err r_forget r_stable);
  keep image_id score;
run;

/* ---- export the ranking for the retraining step ---- */
proc export data=ranking
            outfile="D:\sas_final_project\results\sas_ranking.csv"
            dbms=csv replace;
run;
ods html5 close;
```

## 3. Create the pruned datasets (Python)

```powershell
python experiment.py prune --ranking-csv .\results\sas_ranking.csv
```

Do not use `experiment.py all`: it replaces the SAS ranking with a Python ranking.

## 4. Retrain and summarize (Python)

```powershell
python experiment.py retrain
python experiment.py summarise
```

## 5. Compare final accuracies (SAS)

Run 5a through 5c in order in the same SAS session.

### 5a. Paired tests against baseline

```sas
/* Use the completed, corrected runs from experiment.py summarise. */
data s;
  length arm method $32;
  infile "D:\sas_final_project\results\summary.csv" dsd firstobs=2 truncover lrecl=32767;
  input arm :$32. method :$32. pct seed n_train n_excluded
        last_val_top1 last_val_top5 best_val_top1 best_epoch
        last_test_top1 best_test_top1;
  if arm in ("baseline", "dynamics_1", "dynamics_2", "dynamics_5",
             "random_1", "random_2", "random_5");
run;

ods html5 close;
ods html5 path="D:\sas_final_project\results" (url=none)
          file="sas_analysis.html" style=htmlblue;
ods graphics off;

/* Check for one observation per arm and seed. */
title "Evaluation runs by arm and seed";
proc freq data=s;
  tables arm*seed / list missing;
run;

title "Accuracy by arm";
proc means data=s n mean std min max maxdec=4;
  class arm;
  var last_val_top1 last_test_top1;
run;

/* Put all arms for the same seed on one row. */
proc sort data=s;
  by seed;
run;
proc transpose data=s out=val_wide(drop=_name_) prefix=val_;
  by seed;
  id arm;
  var last_val_top1;
run;
proc transpose data=s out=test_wide(drop=_name_) prefix=test_;
  by seed;
  id arm;
  var last_test_top1;
run;

data comparisons;
  merge val_wide test_wide;
  by seed;
  val_d1 = val_dynamics_1 - val_baseline;
  val_d2 = val_dynamics_2 - val_baseline;
  val_d5 = val_dynamics_5 - val_baseline;
  val_r1 = val_random_1 - val_baseline;
  val_r2 = val_random_2 - val_baseline;
  val_r5 = val_random_5 - val_baseline;
  test_d1 = test_dynamics_1 - test_baseline;
  test_d2 = test_dynamics_2 - test_baseline;
  test_d5 = test_dynamics_5 - test_baseline;
  test_r1 = test_random_1 - test_baseline;
  test_r2 = test_random_2 - test_baseline;
  test_r5 = test_random_5 - test_baseline;
  val_dr1 = val_dynamics_1 - val_random_1;
  val_dr2 = val_dynamics_2 - val_random_2;
  val_dr5 = val_dynamics_5 - val_random_5;
  test_dr1 = test_dynamics_1 - test_random_1;
  test_dr2 = test_dynamics_2 - test_random_2;
  test_dr5 = test_dynamics_5 - test_random_5;
run;

/* A one-sample test of the paired differences is a paired t-test. */
title "Validation: each pruning arm minus baseline";
proc ttest data=comparisons h0=0;
  var val_d1 val_d2 val_d5 val_r1 val_r2 val_r5;
run;
title "Test: each pruning arm minus baseline";
proc ttest data=comparisons h0=0;
  var test_d1 test_d2 test_d5 test_r1 test_r2 test_r5;
run;
title;
```

### 5b. Targeted versus random pruning

```sas
title "Validation: dynamics minus random";
proc ttest data=comparisons h0=0;
  var val_dr1 val_dr2 val_dr5;
run;
title "Test: dynamics minus random";
proc ttest data=comparisons h0=0;
  var test_dr1 test_dr2 test_dr5;
run;

/* Add the same baseline observations to each pruning level. */
data levels;
  set s;
  if arm = "baseline" then do;
    level = 1; output;
    level = 2; output;
    level = 5; output;
  end;
  else do;
    level = pct;
    output;
  end;
run;
proc sort data=levels;
  by level;
run;

title "Baseline vs dynamics vs random: test accuracy";
proc mixed data=levels;
  by level;
  class arm seed;
  model last_test_top1 = arm / ddfm=kr;
  random seed;
  lsmeans arm / diff cl adjust=tukey;
run;
title;
```

### 5c. Accuracy summary and Holm adjustment for the three targeted-versus-baseline test comparisons

```sas
/* Attach the baseline accuracy for the matching seed to every arm. */
data baseline;
  set s;
  where arm = "baseline";
  keep seed last_val_top1 last_test_top1;
  rename last_val_top1=base_val last_test_top1=base_test;
run;
data paired_all;
  merge s baseline;
  by seed;
  val_diff = last_val_top1 - base_val;
  test_diff = last_test_top1 - base_test;
run;

proc means data=paired_all noprint nway;
  class arm;
  var n_excluded last_val_top1 last_test_top1 val_diff test_diff;
  output out=summary_stats(drop=_type_ _freq_)
    mean(n_excluded)=removed
    mean(last_val_top1)=val_mean mean(last_test_top1)=test_mean
    mean(val_diff)=val_diff mean(test_diff)=test_diff
    std(val_diff)=val_sd std(test_diff)=test_sd
    n(val_diff)=val_n n(test_diff)=test_n;
run;

/* The interval and p-value are the standard two-sided paired t-test. */
data summary_estimates;
  set summary_stats;
  if arm ne "baseline" then do;
    val_se = val_sd / sqrt(val_n);
    test_se = test_sd / sqrt(test_n);
    val_low = val_diff - quantile("T", 0.975, val_n - 1) * val_se;
    val_high = val_diff + quantile("T", 0.975, val_n - 1) * val_se;
    test_low = test_diff - quantile("T", 0.975, test_n - 1) * test_se;
    test_high = test_diff + quantile("T", 0.975, test_n - 1) * test_se;
    val_p = 2 * probt(-abs(val_diff / val_se), val_n - 1);
    test_p = 2 * probt(-abs(test_diff / test_se), test_n - 1);
  end;
run;

/* Holm adjustment for the three dynamics-vs-baseline official test comparisons. */
proc sort data=summary_estimates(where=(arm in
    ("dynamics_1", "dynamics_2", "dynamics_5"))) out=holm;
  by test_p;
run;
data holm;
  set holm;
  retain previous 0;
  previous = max(previous, (4 - _n_) * test_p);
  test_holm_p = min(1, previous);
  keep arm test_holm_p;
run;
proc sort data=summary_estimates;
  by arm;
run;
proc sort data=holm;
  by arm;
run;
data accuracy_summary;
  merge summary_estimates holm;
  by arm;
  length validation_accuracy test_accuracy $12 validation_change test_change $48;
  validation_accuracy = cats(put(100 * val_mean, 8.2), "%");
  test_accuracy = cats(put(100 * test_mean, 8.2), "%");
  if arm = "baseline" then do;
    validation_change = "Reference";
    test_change = "Reference";
  end;
  else do;
    validation_change = cats(put(100 * val_diff, 8.2), " (",
                             put(100 * val_low, 8.2), ", ", put(100 * val_high, 8.2), ")");
    test_change = cats(put(100 * test_diff, 8.2), " (",
                       put(100 * test_low, 8.2), ", ", put(100 * test_high, 8.2), ")");
  end;
run;

title "Final accuracy: differences versus baseline in percentage points";
proc report data=accuracy_summary nowd;
  column arm removed test_accuracy test_change test_p test_holm_p
         validation_accuracy validation_change val_p;
  define arm / display "Arm";
  define removed / display "Images removed";
  define validation_accuracy / display "Validation accuracy";
  define validation_change / display "Validation difference (95% CI)";
  define val_p / display format=pvalue8.4 "Validation p";
  define test_holm_p / display format=pvalue8.4 "Test Holm p";
  define test_accuracy / display "Test accuracy";
  define test_change / display "Test difference (95% CI)";
  define test_p / display format=pvalue8.4 "Test p";
run;

proc export data=accuracy_summary outfile="D:\sas_final_project\results\sas_accuracy_summary.csv"
            dbms=csv replace;
run;
title;
ods html5 close;
```

Open `results\sas_analysis.html` for the report or `results\sas_accuracy_summary.csv` for the estimates and `test_holm_p` values.

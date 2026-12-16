# Getting started

Akort is a training lab for your own small and mid-sized models. It keeps the whole life
of a model in one place: datasets, labeling, training, sweeps, evaluation, the model
registry, exports, test inference sessions and retrieval (RAG) evaluation. It runs on one
machine with one accelerator, and several people can use it at once.

## The life of a model

1. **Dataset:** upload a file or import one, validate it, and get an immutable version
   with fixed train, validation and test splits.
2. **Training:** pick a template, a base model and a dataset version. A preflight checks
   that the job fits in memory before it is queued.
3. **Run:** watch logs, metrics and GPU memory live. Checkpoints are kept by policy.
4. **Evaluation:** measure the result on the test split or a gold set, against baselines,
   with confidence intervals.
5. **Model version:** a finished run becomes a version in the registry, with a model card.
6. **Export or session:** export the weights (adapter, merged, GGUF, Ollama, bundle) or
   try the model in a short inference session.

Every step records what it used, so a run can be traced back to its exact data, config,
code revision and container image.

## A tour of the interface

The sidebar follows the life of a model:

| Group | Items | Purpose |
|---|---|---|
| (top) | **Dashboard** | What needs you now: running jobs, items that need attention, recent runs, the machine's state |
| **Data** | **Datasets** · **Labeling** | Uploading, validating and versioning data; labeling projects |
| **Experiments** | **Training** (with **Sweeps** and **Compare**) · **Evaluations** · **Retrieval** | Starting and watching runs, comparing them, measuring |
| **Models** | **Models** (with **Inference**) · **Exports** | Versions, promotion, exports, inference sessions |
| **Administration** | **Approvals** · **Projects** · **Hardware** · **Infrastructure** · **Audit Log** · **Settings** | Approvals, projects, capacity planning, system health, accounts and settings |

- The project picker at the top of the sidebar sets the **active project**. Lists show
  that project, and new items are created in it.
- The search box in the top bar opens the command palette (`⌘K` or `Ctrl+K`): actions
  for the current page, pages, and live search over projects, datasets and runs.
- Two-key shortcuts start with `g`: `g d` Dashboard, `g v` Datasets, `g r` Training,
  `g n` New training run, `g m` Models. Press `?` for the full list.
- The language switch (EN/TR) is at the bottom of the sidebar. This guide follows it.

## Roles

Two kinds of roles decide what you can do:

- A **global role** on your account: Administrator, Security auditor, Platform operator,
  Researcher or Viewer (read-only).
- A **project role** on each project membership: Owner, Maintainer, Contributor,
  Approver or Viewer.

| Action | Viewer | Approver | Contributor | Maintainer | Owner |
|---|---|---|---|---|---|
| Read the project's data, runs and reports | ✓ | ✓ | ✓ | ✓ | ✓ |
| Start datasets, runs, sweeps, evaluations, exports, sessions | — | — | ✓ | ✓ | ✓ |
| Approve someone else's request | — | ✓ | — | ✓ | ✓ |
| Promote, publish to the Hub, delete, archive | — | — | — | ✓ | ✓ |
| Manage members and roles, archive the project | — | — | — | — | ✓ |

A button you have no permission for is not shown. There is no self-registration: an
administrator creates accounts in **Settings → Users**, or they are created on first
sign-in with single sign-on. Details: [Administration and security](/app/docs/yonetim).

## Your first model, step by step

This walk-through trains a small **text classifier** that labels log lines by attack type.
It is a good first run: the model is small, the form is short, and the result is easy to
read against a majority-class baseline.

1. **Sign in.** The dashboard's **Five steps to your first model** card tracks the same
   path: project, dataset, training, evaluation, export.
2. **Pick or create a project** in **Projects** → **Create project**. The project's domain
   (for example cybersecurity) decides which metrics evaluation highlights.
3. **Prepare a file.** For `text-classification`, every line is one JSON object with a
   `text` and a `label`:

   ```json
   {"text": "Failed password for root from 203.0.113.7 port 52144 ssh2", "label": "brute_force"}
   {"text": "GET /item.php?id=1' OR '1'='1 HTTP/1.1", "label": "sql_injection"}
   {"text": "Accepted publickey for deploy from 10.0.4.12 port 50122 ssh2", "label": "normal"}
   ```

   **Download sample file** on the upload screen gives a valid example for each format.
4. **Upload it:** [Datasets](/app/datasets) → **Create dataset**, choose the file, check
   the detected format, keep the 0.8 / 0.1 / 0.1 split with **Stratify by label**, then
   **Start validation**. The version goes from uploading to validating to ready.
5. **Start training:** **Train with this data** on the dataset page opens the
   [new run form](/app/runs/new) with the dataset and a matching template selected. Pick
   a base model, name the run and the output model, and read the **Summary and preflight**
   panel: it estimates memory and refuses a job that cannot fit.
6. **Watch the run** on its page: stage, logs, metrics, GPU memory and checkpoints.
7. **Evaluate:** on the finished run, start an evaluation on the test split. Compare the
   result with the majority-class baseline.
8. **Export:** the run created a model version. Open it in [Models](/app/models) to read
   its card, then export it or try it in an inference session.

> **Tip:** Accuracy can look high on imbalanced data. Read precision, recall and PR-AUC per
> class, and the confidence interval: a test split of 20 lines cannot tell two models apart.

## What to read next

- [Datasets and labeling](/app/docs/veri): formats, versions, splits and leakage.
- [How training works](/app/docs/egitim-nasil-calisir): the queue, preflight and containers.
- [Training templates](/app/docs/sablonlar): which template for which task.

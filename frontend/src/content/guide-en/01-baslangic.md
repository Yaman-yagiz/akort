# Getting started

This page is for someone who has never used Akort. It explains what the platform is for and
what it deliberately leaves out, the steps a model goes through from data to release, where
things are in the interface, and what your role lets you do. At the end you train and
evaluate a first model on a small dataset and learn how to read the result.

## What Akort is

Akort is a model training lab that runs on a single machine (the subtitle in the interface
says _Model Training Lab_). You fine-tune an existing model on your own data, measure the
result, compare it with earlier results, and turn the model into a file that can be used
outside the lab. All of this happens on your own hardware.

What the platform covers:

- Data: JSONL upload, line-by-line validation, a reproducible train/validation/test split,
  a leakage scan, and labeling inside the platform.
- Training: 12 versioned templates (LLM fine-tuning, text, audio, image and tabular
  classification, embeddings, rerankers, speech recognition and more), live metrics and
  hyperparameter sweeps.
- Measurement: evaluation against a baseline, 95% confidence intervals, gold sets and an LLM
  judge.
- Getting ready for release: model versions, a promotion gate, the two-person rule, exports
  and publishing to the Hugging Face Hub.
- Side branches: retrieval (RAG) measurement and inference sessions for development.

### Where your data lives

Uploaded data, checkpoints, evaluation outputs and exported files are kept in the object
store (MinIO) on the machine where the platform is installed. Records such as projects, runs
and versions are in a PostgreSQL database on the same machine. Training and evaluation also
run on that machine.

The steps that reach outside are known, and every one of them starts with an action of
yours:

- Publishing to the Hugging Face Hub: the weights and the model card leave the machine. The
  confirmation dialog says so. If the project has the two-person rule on, publishing also
  waits for a second person's approval.
- Importing data from a remote source (Hugging Face, Kaggle) and downloading a base model:
  here data comes in from outside. An administrator can turn off network egress for training
  jobs (`ALLOW_TRAINING_EGRESS=false`). The model must then already be in the cache; if it is
  not, the preflight check tells you.

> **Technical detail:** `COMPUTE_PROVIDER` in the installation decides how jobs run.
> `local-docker` is used on machines with NVIDIA cards and on the DGX Spark, and runs every
> job in its own container. `local-process` is for Apple Silicon Macs: Docker on macOS cannot
> reach the GPU, so the job runs as a subprocess on the host. `mock` is the demo mode. In the
> default installation the GPU queue runs one job at a time and the others wait their turn.
> The DGX Spark install profile has six slots: jobs run side by side as long as they fit in
> the memory budget. The [Infrastructure](/app/infrastructure) page shows which provider is
> active.

### What Akort deliberately does not do

| It does not                                                       | Why, and what to use instead                                                                                                                                                                                                                                     |
| ----------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **Serve** a model from an endpoint that stays up.                 | Production serving is out of scope. You export the model and run it in production on a separate system. To try it, open a time-limited **inference session** (120 minutes by default). See [Inference sessions](/app/docs/cikarim).                              |
| Offer a search service on the **Retrieval** page.                 | That page is for measurement and development. Its search endpoint is called only through the Akort API, with authorization, and by chat with documents. There you measure whether the retriever you trained really improves retrieval. See [RAG](/app/docs/rag). |
| **Run** code or commands you write.                               | There are only the 12 versioned templates, and you fill in their parameters. The container image and the entrypoint come from the template registry. No text from a user is ever run as a command. See [Templates](/app/docs/sablonlar).                         |
| **Make up** metrics.                                              | The numbers come from real runs. In demo (`mock`) mode, events recorded from a real run are replayed. Those runs carry a **DEMO** badge everywhere and cannot be promoted in the registry. You cannot start an evaluation in demo mode either.                   |
| **Show** an unmeasured value as if it were measured.              | Where an estimate is not possible, it says **Not measured**. Missing evidence is not hidden; it is shown with an **Incomplete evidence** badge.                                                                                                                  |
| Use an **external API** as the judge (LLM-as-judge).              | The judge is a model loaded on the machine, so your gold set does not go to a third party. See [Evaluation](/app/docs/degerlendirme).                                                                                                                            |
| **Anonymize** data automatically.                                 | The **De-identified** box is only a statement, and the person who uploads the data is responsible for it.                                                                                                                                                        |
| **Show** a saved secret again (for example a Hugging Face token). | Nobody, administrators included, can see the whole secret; only the last characters are shown, masked. You save a new value instead.                                                                                                                             |
| Run a **Bayesian hyperparameter search**.                         | Grid and random sweeps are available. See [Sweeps](/app/docs/taramalar).                                                                                                                                                                                         |

Some capabilities depend on the hardware. For example, 4-bit and 8-bit quantization need the
`bitsandbytes` library, which needs CUDA; on an Apple Silicon machine the preflight check
blocks that setting. Details are in [Hardware, memory and capacity](/app/docs/donanim).

The measurements in this guide (durations, memory use, tokens per second) were taken on one
of the three test machines Akort was developed on, and the text says which one: a Linux
workstation with an 8 GB RTX 4060 card, an NVIDIA DGX Spark, and an Apple Silicon MacBook
Pro. Their hardware is listed on
[Test environments](https://github.com/Yaman-yagiz/akort/blob/main/docs/test-environments.md).
These numbers show what happened on that machine; on your hardware the result can differ.

## The life of a model

```
Project
 └─ Dataset ──► Version (validated, locked, split)
        ▲                │
   (Labeling)            ▼
                Training = template + base model + parameters
                         │  preflight check → queue
                         ▼
                Run: live metrics, logs, checkpoints
                         ▼
                Model version (Draft)
                         ▼
                Evaluation (evaluation suite + baseline)
                         ▼
                Validated → promotion gate (gold set) → Promoted
                         ▼
                Export / Hugging Face Hub publication

Side branches: RAG measurement (is the retriever really good?)
               Inference session (try the model in a time-limited session)
```

Every step records what it used, so you can trace a run back to its exact data,
configuration, code revision and container image.

| Concept                         | What it means                                                                                                                                                                                                                                               | Details                                               |
| ------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ----------------------------------------------------- |
| **Project**                     | The top-level container for work: datasets, training runs, models and evaluations belong to a project. The **Domain** you pick when you create a project (Cybersecurity, Health, General) decides the evaluation metrics and warnings.                      | [Administration and security](/app/docs/yonetim)      |
| **Dataset** and **version**     | A dataset is a name and a format; the content lives in its versions. A version that passes validation becomes **Ready** and is locked. Changing the data means opening a new version, so the lineage of a model trained on the old version stays intact.    | [Datasets and labeling](/app/docs/veri)               |
| **Format**                      | The structure of each line (for example `text-classification`, `instruction`, `messages`). The format decides which templates can be used.                                                                                                                  | [Datasets and labeling](/app/docs/veri)               |
| **Split**                       | When a version is validated, its rows are divided once into train, validation and test splits. The same seed and the same content always give the same split. Training uses the train and validation splits; evaluation measures the test split by default. | [Datasets and labeling](/app/docs/veri)               |
| **Labeling** (optional)         | You label raw data inside the platform. The result is a new, immutable dataset version.                                                                                                                                                                     | [Datasets and labeling](/app/docs/veri)               |
| **Template**                    | A versioned, fixed training recipe; there are 12. You only fill in the parameters.                                                                                                                                                                          | [Training templates](/app/docs/sablonlar)             |
| **Base model**                  | The existing model you fine-tune, chosen from the catalog. The catalog shows which hardware each model was verified on.                                                                                                                                     | [How training works](/app/docs/egitim-nasil-calisir)  |
| **Parameters**                  | The template's settings: learning rate, epochs, batch and so on. The defaults come from the template, and the server adjusts them to what the machine can do. Values outside the allowed range are refused.                                                 | [Training parameters](/app/docs/egitim-parametreleri) |
| **Preflight check**             | A check that runs on the server on every change to the form: VRAM estimate, whether the data suits the template, disk, queue. If there is a blocking finding, the job is not queued.                                                                        | [How training works](/app/docs/egitim-nasil-calisir)  |
| **Training job and run**        | The training you queue produces a run. The run has live metrics, logs and checkpoints.                                                                                                                                                                      | [How training works](/app/docs/egitim-nasil-calisir)  |
| **Checkpoint**                  | Weights saved at given steps during training. The template's best-model metric decides which checkpoint is "best". The retention policy deletes everything except the best one and the last N.                                                              | [Training parameters](/app/docs/egitim-parametreleri) |
| **Sweep**                       | Runs several parameter combinations of the same template one after another (grid or random).                                                                                                                                                                | [Hyperparameter sweeps](/app/docs/taramalar)          |
| **Model** and **model version** | A model is the name of your fine-tuned model. A version is a record produced from a given checkpoint of a run. Its states are **Draft**, **Validated**, **Promoted** and **Archived**.                                                                      | [Models and publishing](/app/docs/modeller)           |
| **Evaluation suite**            | Fixes which split of which data version is measured, and with which metrics. Results measured with the same suite can be compared with each other.                                                                                                          | [Evaluation](/app/docs/degerlendirme)                 |
| **Baseline**                    | The reference a result is compared with: **Majority class**, **Random**, **Previous version** or **None**. Without a baseline you cannot tell whether an F1 value on its own is good or bad.                                                                | [Evaluation](/app/docs/degerlendirme)                 |
| **Gold set**                    | A project can have at most one. The promotion gate looks at the evaluation on this suite.                                                                                                                                                                   | [Evaluation](/app/docs/degerlendirme)                 |
| **Promotion and approval**      | A gate runs before a **Validated** version moves to **Promoted**. If the gate does not pass, promotion needs a written reason. With the two-person rule on, a second person must approve it on the [Approvals](/app/approvals) page.                        | [Models and publishing](/app/docs/modeller)           |
| **Export**                      | Turns a version into a form that can be used outside the lab: adapter only, merged safetensors, GGUF, a vLLM-ready package, an Ollama Modelfile, a zip bundle, or a Hugging Face Hub publication.                                                           | [Models and publishing](/app/docs/modeller)           |
| **RAG (Retrieval)**             | Measures the retrieval quality of an embedding or reranker model you trained, with a corpus, an index and a query set.                                                                                                                                      | [RAG and retrieval](/app/docs/rag)                    |
| **Inference session**           | You open a base model or a version you trained in a time-limited session. You try it on the chat screen, measure its capacity, and run evaluation suites against it.                                                                                        | [Inference sessions](/app/docs/cikarim)               |

## A tour of the interface

### The sidebar

The sidebar follows the order of the life cycle:

| Group                            | Items                                                                                           | Purpose                                                                                                                                                                            |
| -------------------------------- | ----------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| (no title)                       | **Dashboard**                                                                                   | What needs you in the project now: running jobs, items that need attention, recent runs, the best result per template, the machine's state.                                        |
| **Data**                         | **Datasets** · **Labeling**                                                                     | Uploading and validating data, versions, labeling projects.                                                                                                                        |
| **Experiments**                  | **Training** (with **Sweeps** and **Compare** under it) · **Evaluations** · **Retrieval**       | Starting and watching runs, comparing runs, measuring.                                                                                                                             |
| **Models**                       | **Models** (with **Inference** under it) · **Exports**                                          | Versions, promotion, exports, inference sessions.                                                                                                                                  |
| **Administration** (collapsible) | **Approvals** · **Projects** · **Hardware** · **Infrastructure** · **Audit Log** · **Settings** | Approval requests, project governance, capacity planning, system health, account and installation settings. **Audit Log** is visible only to administrators and security auditors. |

A few details worth knowing:

- The number next to **Training** is the count of runs in progress; the number next to
  **Approvals** is the count of pending approvals. Even when the **Administration** group is
  collapsed, the pending approval count shows on the group heading.
- The **Registry** is the _All versions_ view of the Models page, not a separate menu item.
- At the bottom of the sidebar is a small gauge for VRAM, **Queue length** and **Disk**. It
  is hidden on short screens; the same information is on the
  [Infrastructure](/app/infrastructure) page.
- The last row holds the buttons to collapse the sidebar, switch the theme and the language
  (TR/EN), and **Sign out**. When the sidebar is collapsed, the project picker and the
  sub-items (Sweeps, Compare, Inference) are hidden; reach them from the command palette or
  with shortcuts.
- On mobile the sidebar is a drawer that closes on its own when the page changes.

### The project picker

At the top of the sidebar, under the **Project** heading, there is a select box and an **All
projects** link. The project you pick becomes the _active project_. Lists are filtered to
it, and new records are created in it. The choice is stored in your browser. If you have not
picked one, the first project in the list is selected for you. You can also choose it on the
[Projects](/app/projects) page with a card's **Make active** button; on the active project's
card the button reads **Active project**.

> **Tip:** When you open a record that belongs to another project (for example when you
> press **Train with this data** on a dataset, or clone a run from another project), the
> active project switches to that record's project and a note on the screen says so. The job
> is queued in the record's own project.

### The top bar and the command palette

The search box in the middle of the top bar (_Search pages, projects, datasets or runs..._)
opens the command palette. You can also open it from anywhere with `⌘K` (`Ctrl+K` on Windows
and Linux). Results come in four groups:

- **On this page:** actions for the page you are on, for example **Compare this run** on a
  run, or **Cancel run** on a running job.
- **Actions:** for example **New run**, **Create dataset**, **Compare runs**, **Keyboard
  shortcuts**, the theme, **Toggle table density** and the language.
- **Pages:** every page in the sidebar.
- **Records:** live search over project, dataset and run names.

On the right of the top bar are the keyboard icon (**Keyboard shortcuts**), the **Guide**
link that opens this guide (a book icon), and a gear icon that goes to Settings.

### Keyboard shortcuts

Navigation shortcuts take two keys: first `g`, then a letter right after it. They do not
work while you are typing in a text field. Press `?` for the full list.

| Shortcut | Goes to   | Shortcut              | Goes to                              |
| -------- | --------- | --------------------- | ------------------------------------ |
| `g d`    | Dashboard | `g e`                 | Evaluations                          |
| `g v`    | Datasets  | `g q`                 | Retrieval                            |
| `g l`    | Labeling  | `g m`                 | Models                               |
| `g r`    | Training  | `g x`                 | Exports                              |
| `g n`    | New run   | `g a`                 | Approvals                            |
| `g w`    | Sweeps    | `g p`                 | Projects                             |
| `g c`    | Compare   | `g h` / `g i` / `g s` | Hardware / Infrastructure / Settings |

On the new run form, `Ctrl/⌘ + Enter` queues the job when the form is ready to be queued.

### Theme, language and density

- Theme: the moon/sun icon switches between the light and the dark theme.
- Language: the TR/EN button at the bottom of the sidebar changes the interface language.
  The choice is stored in the browser and is not sent to the server.
- Table density: change it in **Settings → Appearance** or from the command palette.

### This guide

Open the guide from any page with the **Guide** link in the top bar, or by typing "Guide" in
the command palette. On the left, the chapters are listed in four groups: **Getting
started**, **Building models**, **Running the platform** and **Reference**. The **Search the
guide…** box at the top searches every chapter. On wide screens, the **On this page** list
on the right jumps to the chapter's headings. The **Previous** and **Next** links at the end
of a chapter help you read in order. The guide follows the interface language: with the
Turkish interface you get the Turkish guide, with any other language this English guide.

While reading, these conventions apply:

- Button and field names in **bold** are exactly the text you see on the screen.
- Names in `code format` are API fields, configuration keys or template keys.
- There are four kinds of callout boxes. **Tip** is a practical suggestion. **Warning**
  points to a risk of losing data or work. **Note** is side information. **Technical
  detail** explains what happens in the background, for engineers.
- Sentences that describe the platform's behavior were written against the code. Where the
  text gives general machine learning knowledge, it says so.

## Roles

Two kinds of roles decide what you can do:

- A global role is given to your account: **Administrator**, **Security auditor**,
  **Platform operator**, **Researcher** or **Viewer** (a read-only account). It decides work
  across the organization and who can create projects.
- A project role is given to your project membership: **Owner**, **Maintainer**,
  **Contributor**, **Approver** or **Viewer**. It decides what you can do in that project.
  The person who creates a project is its owner.

| Action                                                                            | Viewer | Approver | Contributor | Maintainer | Owner |
| --------------------------------------------------------------------------------- | ------ | -------- | ----------- | ---------- | ----- |
| Read the project's datasets, runs and reports                                     | ✓      | ✓        | ✓           | ✓          | ✓     |
| Start datasets, runs, sweeps, evaluations, exports and inference sessions         | —      | —        | ✓           | ✓          | ✓     |
| Approve or reject a pending approval (except your own request)                    | —      | ✓        | —           | ✓          | ✓     |
| Promote, publish to the Hub, delete and archive (data, runs, checkpoints, models) | —      | —        | —           | ✓          | ✓     |
| Manage members and project roles, archive the project                             | —      | —        | —           | —          | ✓     |

Administrators manage the two-person rule, quotas and users. Administrators and platform
operators manage credentials (secrets), webhooks, the model catalog and infrastructure
operations; a platform operator reaches project data only in projects they are a member of,
and only as far as their project role allows. The [Audit Log](/app/audit) is open to
administrators and security auditors. Your organization can also define its own roles. The
details and the full table are in
[Administration and security](/app/docs/yonetim#users-and-roles).

- If you lack the permission for an action, its button (**Start training**, **Create
  dataset**, **Create suite** and so on) is not shown to you. If you open the page by its
  address, it says which permission is needed.
- There is no self-registration. An administrator creates accounts in **Settings → Users**.
  When single sign-on (SSO) is on, a user is created on their first sign-in.
- If you cannot see a project, ask an administrator or the project owner to add you as a
  member.
- API tokens never carry administrator rights. A token works only in the projects its owner
  is a member of, and only within its scope.

> **Note:** Two-step verification (MFA), API tokens, SSO, quotas and the two-person rule are
> described in [Administration and security](/app/docs/yonetim). An installation can require
> MFA for some roles (`MFA_REQUIRED_ROLES`). A user in such a role who has no MFA is sent to
> the setup screen after entering their password, before they get into the application.

## Your first model, step by step

In this section you train a small text classifier: a model that labels log lines by attack
type. This is a good first try because:

- The model is small (_BERTurk Base (cased)_ in the catalog is an encoder of about 110
  million parameters), so training takes far less time than fine-tuning an LLM.
- It needs no tokenization preview, so the form stays short.
- The result reads clearly against the **Majority class** baseline.

Before you start: your project role in the project you work in must be at least
**Contributor** (an administrator has rights in every project). To create a new project,
your global role must be **Researcher** or **Administrator**. The platform must not be in
demo (`mock`) mode, otherwise you cannot start the evaluation in the last step.

> **Tip:** The **Five steps to your first model** card on the [Dashboard](/app) is a short
> map of this path: Project → Dataset → Training → Evaluation → Export. It shows which step
> is done and what comes next, and has a button for each step.

### 1. Sign in

On the landing page press **Sign in**, and on the **Sign in** screen fill in **Email** and
**Password**. If single sign-on (SSO) is on, there is also a _"Sign in with …"_ button with
the identity provider's name. If your account has two-step verification, a 6-digit code is
asked for after the password. After you sign in, the **Dashboard** opens.

### 2. Pick or create a project

If the project you want to work in is shown in the sidebar's project picker, skip this step.
Otherwise:

1. Go to the **All projects** link (or **Administration → Projects**) and press **Create
   project**.
2. Fill in **Project name**. For this example, _Cybersecurity_ is the right **Domain**.
   **Description** is optional.
3. After creating it, check that the project is selected in the project picker.

> **Note:** The domain changes what evaluation puts first. Class imbalance is typical in
> cybersecurity, so the platform highlights measures such as PR-AUC and the FPR at a fixed
> TPR instead of accuracy. See [Evaluation](/app/docs/degerlendirme).

### 3. Prepare the data file

In the `text-classification` format every line is one JSON object with two fields: `text`
(at least 3 characters) and `label`. A sample `logs.jsonl`:

```json
{"text": "Failed password for root from 203.0.113.7 port 52144 ssh2", "label": "brute_force"}
{"text": "GET /item.php?id=1' OR '1'='1 HTTP/1.1", "label": "sql_injection"}
{"text": "Accepted publickey for deploy from 10.0.4.12 port 50122 ssh2", "label": "normal"}
{"text": "GET /search?q=%3Cscript%3Ealert(1)%3C/script%3E HTTP/1.1", "label": "xss"}
{"text": "Session opened for user backup by (uid=0)", "label": "normal"}
```

- `label` can be text or a number. On lines with more than one label, `label` is a list and
  the data counts as _multi-label_.
- The file picker accepts files ending in `.jsonl` and `.json`. Every line must hold one
  JSON object.
- If you are not sure what structure a format expects, the **Download sample file** button
  on the upload screen gives a sample file for that format.

> **Warning:** One bad line (a missing `label`, text shorter than 3 characters, broken JSON)
> makes the whole version **Invalid**. Validation errors are listed with line number, code
> and explanation.

> **Tip:** Evaluation measures the test split. With a test ratio of 0.1, a 50-line file puts
> about 5 lines in the test split, and a number measured on that few has a very wide
> confidence interval. As a general rule, start with at least a few dozen examples per
> class. This is not a limit the platform sets; it is what makes the measurement mean
> something.

### 4. Upload and validate the dataset

1. On the [Datasets](/app/datasets) page, press **Create dataset**.
2. **1 · File:** choose your file or drop it in. The platform detects the format from the
   first lines, previews them, and says how many of the sample lines pass validation. The
   **Can be trained with:** line lists the templates that accept this format. The file is
   not uploaded yet at this point.
3. **2 · Format:** filled in with the detected format (`text-classification`). If you pick
   a different format by hand, the form warns that validation will probably fail.
4. **3 · Details:** **Dataset name** comes from the file name. **Classification** is
   _Internal_ by default. Fill in **License**, **Retention note** and **De-identified** as
   needed.
5. **4 · Split:** **Train ratio** 0.8, **Validation ratio** 0.1, **Test ratio** 0.1 and
   **Seed** 42. The ratios must add up to 1. Keep **Stratify by label** on: every split
   then keeps the class ratios, and rare classes do not disappear from the test split.
6. Press **Start validation**.

The platform creates the dataset and its first version (v1), uploads the file and queues
validation. Then the dataset's detail page opens. The version's status moves from
**Uploading** to **Validating** to **Ready** (or **Invalid**).

The detail page has the **Details**, **Statistics**, **Files**, **Versions**,
**Datasheet** and **Dataset card** tabs. Look at the **Statistics** tab before training:
**Label distribution** shows imbalance, and **Leakage scan** shows near duplicates between
the train split and the evaluation splits. If there are near duplicates, evaluation results
can look better than they really are.

> **Technical detail:** Files larger than 8 MB are uploaded in 8 MB parts. Validation runs on
> the `cpu` queue. When validation passes, the version is locked (immutable) and its content
> hash and split hash are stored. The same content and the same seed always give the same
> split, so the hash tells you whether two runs were measured on the same test split.

### 5. Understand versions

The first version (v1) was created together with the dataset. To change the data, the **New
version** button on the detail page opens an empty version. You upload files in the
**Files** tab and validate them, and the earlier versions stay as they were. Training can
start only from a version that is **Ready**.

Details (importing from a remote source, audio and image data with a manifest, the
datasheet, labeling): [Datasets and labeling](/app/docs/veri).

### 6. Fill in the new run form

There are three ways to open the form: the **Train with this data** button on the dataset
detail page (the dataset and a suitable template come preselected), the **Start training**
button on the [Training](/app/runs) page, or the `g n` shortcut. The
[New run](/app/runs/new) page is a single page divided into sections. On the left (at the
top on a narrow screen) is a strip for moving between sections, and on the right is the
sticky **Summary and preflight** panel.

**What do you want to do?** The templates are listed as cards in groups (**Text generation
(LLM)**, **Text understanding**, **Audio**, **Image**, **Tabular**, **Evaluation**). When the
form opens empty, `llm-sft-lora` is selected. From the **Text understanding** group, pick the
text classification card (`text-classification`, described as _"Assign labels to texts"_).
The **Compatible data: N** badge on a card shows how many datasets in this project suit that
template. The same section has two name fields:

- **Run name** (required), for example `log-classification-v1`.
- **Name of the model to produce**, for example `log-classifier`. Fill in this field.

> **Warning:** If **Name of the model to produce** is left empty, no model version is
> created when training finishes. You can create the version later from the run page (step
> 9), but exports and promotion need a version.

**Dataset:** only datasets in a format the template accepts are listed. Pick yours. The
**Version** list shows only **Ready** versions, and one is selected for you.

**Base model:** the list is filtered for the chosen task. Every row says which hardware the
model was verified on (_verified on this machine_, _measured on …_ or _not verified_). The
**Only models verified on this machine** filter narrows the list. If no model is verified on
this machine, the platform lists all models and notes that the VRAM estimate is less
certain. Pick _BERTurk Base (cased)_.

**Settings:** the defaults come from the template, and the server adjusts them to what the
machine can do. Some of this template's defaults: `num_epochs` 3, `learning_rate` 2e-5,
`per_device_batch_size` 16, `max_seq_length` 256, and `metric_for_best_model` = `f1_macro`
as the metric that picks the best checkpoint. The (i) button next to parameters that have a
description opens what the parameter does and its **Effect**. Ticking the **Advanced
settings (N)** box shows the advanced fields too. Leave the defaults alone on the first try.
When to change what is in [Training parameters](/app/docs/egitim-parametreleri).

### 7. Read the preflight check and the previews

Every time you change something in the form, the server recalculates two things.

The **Summary and preflight** panel (on the right):

- Summary rows: the task, the data, the base model, the **Machine** that will take the job,
  and the **Training backend** that will actually be used.
- VRAM gauge: the estimated memory and how it splits (weights, activations, optimizer,
  gradients and so on). The zones are **Safe**, **Tight** and **Over capacity**. If the
  capacity is exceeded, the job is not queued. The **Apply** button writes a suggestion into
  the form in one click.
- **Estimated steps** and **Estimated time:** the time comes from similar runs measured on
  this hardware. If no run with this template, model and hardware has completed yet, it says
  **Not measured**; the first run produces that measurement.
- **Before queueing:** a list of what is missing (run name, dataset version, base model and
  so on). Clicking an item takes you to its section.
- Findings: blocking ones come first under **Cannot be queued**, then warnings and notes.
  Findings with a known fix show **Fix: …** and an **Apply** button. When everything is in
  order it says _"Checks passed. The run can be queued."_

Typical findings you may see:

| Finding                                                                                                                          | What it means                                                                                                |
| -------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------ |
| The dataset version is in the … state. Validation has to finish first.                                                           | The version is not **Ready** yet.                                                                            |
| Estimated VRAM is … against a capacity of …. This configuration cannot be queued.                                                | The batch, sequence length or model does not fit. Apply the suggestions.                                     |
| … near-duplicate train/eval pairs found; evaluation results may be optimistic.                                                   | The leakage scan found near duplicates.                                                                      |
| Jobs in the queue: …. GPU concurrency is 1, so this job will wait its turn.                                                      | Not a blocker; the job joins the queue.                                                                      |
| This job will reserve ~…; … of the budget is free right now (…). It waits in the queue and starts on its own when room frees up. | Not a blocker. With several slots, running jobs and sessions hold memory; the job starts when there is room. |
| Disk usage is … against a threshold of …. New jobs are not queued; clean up old checkpoints.                                     | Old checkpoints need to be cleaned up.                                                                       |
| Network egress is off and '…' is not in the shared Hugging Face cache (…).                                                       | The model must first be downloaded to the cache, or network egress must be allowed for this job.             |

The **What actually runs** panel (below the form) is the configuration file the training
container will receive, generated by the same server code as the real run. Next to it are
**Image**, **Entrypoint**, **Queue**, **Runs as**, **Mounts** and **Exit codes**. Secret
values are not shown; only the variable's name and where it comes from.

The **Get code** button in the **Summary and preflight** panel gives ready-made code to
repeat the same setup through the API. The token is not written into the code; it is read
from the `$AKORT_TOKEN` environment variable.

When you are ready, press **Queue run** (or `Ctrl/⌘ + Enter`). A _"Training queued."_
notice appears and the run's page opens.

> **Technical detail:** The preflight check does not run only in the interface. When the
> queue request arrives, the server runs the same check again and refuses the job with a
> `preflight_failed` error if there is a blocking finding. The configuration is checked for
> type and range against the template's schema. A value outside the range is not accepted,
> even if it was typed into the form.

### 8. Watch the run

The top of the run page shows the status, the stage and summary numbers.

- Status: **Queued**, **Preparing**, **Running**, **Completed**, **Failed**, **Cancelled** or
  **Disconnected**. While the run is queued, **Queue position** is shown.
- Stages: Loading model → Tokenizing → Preprocessing → Training → Evaluating → Saving →
  Done.
- Numbers: while it runs, **Step** (with a progress bar), **Estimated time left**, the epoch
  and **Throughput**. When the run ends, **Total duration** and **Primary metric** take their
  place. **Peak VRAM** and the average GPU utilization are always shown; if the job's peak
  host RAM was measured, it sits under them.

Tabs:

| Tab                    | Contents                                                                                                                                                               |
| ---------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **Metrics**            | Live charts: the primary metric first, then the evaluation, training (loss, learning rate) and system groups.                                                          |
| **Evidence**           | **Reproducibility** (image, accelerator, commit, split hash, library versions) and **Preflight calibration** (how far the measured peak memory was from the estimate). |
| **Report**             | Resource usage and a one-piece run report (**Download Markdown**).                                                                                                     |
| **Logs**               | The live log stream: a level filter, **Search in logs**, **Auto-scroll**.                                                                                              |
| **Checkpoints**        | Saved steps, with the **Best** and **Protected** badges.                                                                                                               |
| **Generation samples** | For text generation templates, prompt and output pairs generated during training.                                                                                      |
| **Configuration**      | The run's summary record (template, seed, duration, MLflow run, provider) and the full configuration sent to the job.                                                  |

The first three tabs carry what you need to make a decision. The other four are raw records
and sit one click deeper. The **Reproduction bundle** button in the page header downloads a
bundle with the git commit, library versions, the configuration, the seed, the data hashes
and the measurements.

> **Technical detail:** Metrics, logs and stage changes are pushed to the page by the server
> (Server-Sent Events). The page does not poll; the server sends each new event as it
> happens.

If something goes wrong:

- **Cancel run:** the container finishes the current step, writes a checkpoint and exits
  cleanly.
- On a **Failed** run, the **Likely cause** and **What to do** explanations are shown with
  the last error lines. **Clone and fix** opens the form with the same settings. When memory
  runs out (OOM), the platform can lower the configuration once on its own and queue the job
  again. The run then shows an **Auto-downscale applied** note.
- When a run is **Disconnected**, **Resume from checkpoint** continues from the last
  checkpoint.

Details: [How training works](/app/docs/egitim-nasil-calisir).

### 9. Find the model version

When the run completes, a **Next step** strip appears at the top.

- If you gave a **Name of the model to produce**, training has created a version in the
  **Draft** state from the best checkpoint. The strip shows a button such as
  _log-classifier v1_. The note under the **Primary metric** box on the run page,
  _"Saved model: best checkpoint (step N)"_, tells you which step the version came from.
- If you did not give a model name, use the **Create version** button on the strip. In the
  dialog, choose **Existing model** or **New model**.

The version page has the **Details**, **Evaluations**, **Files**, **Exports** and **Model
card** tabs. You can also find the same versions on the [Models](/app/models) page.

### 10. Create an evaluation suite

An evaluation suite fixes which data is measured and with which metrics. You can create it
while training is still running.

1. On the [Evaluations](/app/evaluations) page, press **Create suite**.
2. Enter a **Suite name**, for example `log-test`.
3. Choose `text-classification` as the **Task type**.
4. In the **Datasets** and **Version** fields, choose the dataset you trained on and the same
   **Ready** version.
5. If you want the project's promotion gate to use this suite, tick **Gold set**. A project
   can have only one gold set.
6. Press **Create**.

Choosing the same version is safe here, because the suite measures the **test** split, which
training never saw. Training uses only the train and validation splits. If the test split is
empty, the suite is not created and the platform tells you which splits have rows; the
evaluation does not quietly switch to another split.

> **Technical detail:** In a suite created from this dialog, the primary metric is
> `f1_macro` for text classification and `eval_loss` for other tasks. The measured split is
> `test`, and the default baseline is `majority`. The suite version is a fingerprint computed
> from its settings. Results of two suites with different settings cannot be compared
> directly.

### 11. Start the evaluation

You can start the evaluation from the **Evaluate** button on the run page, from the version
page, or from the **Start evaluation** button on the Evaluations page. In the dialog you
choose:

- **Evaluated:** **Model version** (or **Inference session**, if a session is ready).
- **Model version:** _log-classifier v1_.
- **Evaluation set:** the suite that matches the task is marked **recommended**. If the
  suite's task type does not match the model's, the dialog says the result may not mean
  much.
- **Baseline:** for classification, **Majority class** is a good start. The choices are
  **Majority class**, **Random**, **Previous version** and **None**.

Press **Start evaluation**. An _"Evaluation queued."_ notice appears.

> **Note:** If you start an evaluation from the run page without creating a version, the best
> checkpoint is evaluated. That result is not tied to a model version and does not count at
> the promotion gate.

### 12. Read the results

The headline metrics are at the top of the evaluation report. Under every metric are two
lines:

- The baseline difference reads like _"Δ vs Majority class +…"_. It shows how far the model
  beats a simple rule that answers the most frequent class for every row. If the difference
  is small, the model may not have learned much from the data.
- The evidence line, for example `n=51 samples · 95% CI [0.414, 0.677] · measured`, shows how
  many examples the number was measured on, and its confidence interval. If the interval is
  wide, a small difference between two versions may be noise.

Tabs: **Results** (a confusion matrix with **Precision**, **Recall** and **F1** per class),
**PR-AUC**, **Calibration**, **Error analysis**, **Trend**, **Example diff**, and **Judge**
if a judge was used. The **PR-AUC** and **Calibration** tabs appear only when the data for
them exists. On a first read, look at the confusion matrix: which classes get mixed up?
Clicking a cell opens the examples in it. Then read the **Most wrong examples** list on the
**Error analysis** tab (actual label, prediction, score). From general experience, mistakes
made with the highest scores more often point to a data or labeling problem than to the
model.

> **Tip:** Accuracy can look high on imbalanced data. Read precision, recall and PR-AUC per
> class, and the confidence interval: a test split of 20 lines cannot tell two models apart.

After you read the report, the **Next step** strip shows the **Go to version** and **Open
promotion gate** buttons. Promotion is possible only from a version in the **Validated**
state: first **Mark as validated** on the version page, then the promotion gate. The gate,
promotion and exports are described in [Models and publishing](/app/docs/modeller). What the
metrics mean, and confidence intervals, are in [Evaluation](/app/docs/degerlendirme).

### A first run with an LLM: what changes

The same path works for a language model. These things change:

- Template: `llm-sft-lora` in the **Text generation (LLM)** group. It accepts the
  `instruction`, `messages` and `sharegpt` formats. A line in the `instruction` format looks
  like this (`input` is optional and can be `null`):

  ```json
  {
    "instruction": "Explain the attack type in this log line.",
    "input": "Failed password for root from 203.0.113.7",
    "output": "A password-guessing (brute force) attack on the root account over SSH."
  }
  ```

- Base model: a small model from the catalog, for example _Qwen2.5 0.5B Instruct_. If the
  model is in a gated Hugging Face repository, an administrator must enter a Hugging Face
  token in **Settings → Credentials**; otherwise the preflight check tells you.
- Tokenization preview: required for the `llm-sft-lora`, `llm-orpo-lora` and
  `llm-continued-pretrain` templates. In the **Tokenization and label-mask preview** section,
  press **Generate preview**. Look at the chat template applied, the tokens and the parts
  that enter the loss, then press **Approve preview**. When you change anything in the
  settings, the approval is dropped and you must approve the preview again.
- Memory: VRAM matters much more here. On an Apple Silicon machine, 4-bit and 8-bit
  quantization are not available, and the server adjusts the defaults for that. The info box
  on the form says what changed and why.
- Evaluation: create the suite with the `llm-sft` task type. The primary metric is
  `eval_loss`. The **Majority class** and **Random** baselines are computed only for
  classification; here, compare with **Previous version**.

> **Technical detail:** The preview approval is not kept only in the interface. When the job
> is queued, the server checks that the preview's fingerprint matches the preview it
> generates itself for this template, data version, base model and configuration. A
> fingerprint that does not match is refused.

## Checklist

1. You know your role, and the right project is selected.
2. Your data file carries the required fields of the chosen format, and every line is valid.
3. The version is **Ready**, and you looked at the label distribution and the leakage scan
   on the **Statistics** tab.
4. **Name of the model to produce** is filled in on the run form.
5. The **Summary and preflight** panel has no blocking finding, and the VRAM gauge is
   **Safe** or **Tight**.
6. The run is **Completed**, and there is a model version.
7. The evaluation was made against a baseline, and you read the `n` and the confidence
   interval on the evidence line.

## What to read next

- Preparing your data, formats, versions and labeling:
  [Datasets and labeling](/app/docs/veri)
- How a training run works in the background, the queue, preflight and failure types:
  [How training works](/app/docs/egitim-nasil-calisir)
- Why and when to change settings such as the learning rate, batch and LoRA:
  [Training parameters](/app/docs/egitim-parametreleri)
- What each of the 12 templates does and what data it needs:
  [Training templates](/app/docs/sablonlar)
- Trying several settings systematically: [Hyperparameter sweeps](/app/docs/taramalar)
- Metrics, baselines, confidence intervals and the judge: [Evaluation](/app/docs/degerlendirme)
- The promotion gate, export targets and Hub publishing:
  [Models and publishing](/app/docs/modeller)
- Measuring a retriever: [RAG and retrieval](/app/docs/rag) · Trying a model:
  [Inference sessions](/app/docs/cikarim)
- Memory estimates and hardware limits: [Hardware, memory and capacity](/app/docs/donanim)
- Users, MFA, tokens, quotas and the two-person rule:
  [Administration and security](/app/docs/yonetim)
- Terms in the [Glossary](/app/docs/sozluk); where you get stuck,
  [FAQ and troubleshooting](/app/docs/sss)

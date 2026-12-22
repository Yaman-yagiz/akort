/**
 * English interface strings. This is the DEFAULT language; `tr` is a fully
 * supported second language. Both files must carry the same key set — the
 * `i18n-parity` test and the CI lint step fail otherwise.
 */
export const en = {
  app: {
    name: 'Akort',
    tagline: 'Model Training Lab',
    loading: 'Loading...',
    error: 'Something went wrong',
    retry: 'Try again',
    refresh: 'Refresh',
    save: 'Save',
    typeToConfirm: 'Type to confirm:',
    cancel: 'Cancel',
    close: 'Close',
    create: 'Create',
    edit: 'Edit',
    delete: 'Delete',
    archive: 'Archive',
    search: 'Search',
    filter: 'Filter',
    clear: 'Clear',
    copy: 'Copy',
    copied: 'Copied',
    copyFailed: 'Could not copy to the clipboard; select the text and copy it.',
    download: 'Download',
    back: 'Back',
    next: 'Next',
    previous: 'Previous',
    firstPage: 'First page',
    lastPage: 'Last page',
    confirm: 'Confirm',
    yes: 'Yes',
    no: 'No',
    none: 'None',
    all: 'All',
    details: 'Details',
    optional: 'optional',
    required: 'required',
    unknown: 'Unknown',
    total: 'Total',
    of: '/',
    page: 'Page',
    showMore: 'Show more',
    showLess: 'Show less',
    empty: 'No records',
    notFound: 'Not found',
    forbidden: 'Not permitted',
    unauthorizedTitle: 'You do not have access to this page',
    unauthorizedBody: 'Contact the project administrator to request access.',
    permissionRequired:
      'This page needs the “{{permission}}” permission. Ask the project owner or an administrator.',
    theme: { dark: 'Dark theme', light: 'Light theme' },
    live: 'live',
    demoBadge: 'DEMO',
    demoTooltip: 'Produced by the mock provider; cannot be promoted to the registry.',
    filterOptions: 'Filter options',
    increase: 'Increase',
    decrease: 'Decrease',
    computeProviderPublic:
      'Chosen at install time (COMPUTE_PROVIDER); shown on the Infrastructure page after sign-in.',
  },

  nav: {
    dashboard: 'Dashboard',
    projects: 'Projects',
    datasets: 'Datasets',
    labeling: 'Labeling',
    models: 'Models',
    runs: 'Training',
    sweeps: 'Sweeps',
    evaluations: 'Evaluations',
    registry: 'Registry',
    approvals: 'Approvals',
    exports: 'Exports',
    rag: 'Retrieval',
    inference: 'Inference',
    hardware: 'Hardware',
    infrastructure: 'Infrastructure',
    audit: 'Audit Log',
    settings: 'Settings',
    docs: 'Guide',
    sections: { work: 'Work', model: 'Model', system: 'System' },
    pages: {
      newDataset: 'New dataset',
      dataset: 'Dataset',
      labelingWorkspace: 'Labeling workspace',
      newRun: 'New training run',
      newSweep: 'New sweep',
      run: 'Training run',
      compare: 'Compare runs',
      evaluation: 'Evaluation',
      modelVersion: 'Model version',
      inferenceSession: 'Inference session',
    },
  },

  docs: {
    title: 'Guide',
    subtitle: 'A step-by-step manual for the platform and the ML/LLM concepts behind it.',
    chapters: 'Chapters',
    chapter: 'Chapter',
    onThisPage: 'On this page',
    searchPlaceholder: 'Search the guide…',
    searchLabel: 'Search the guide',
    searching: 'Searching…',
    noResults: 'No results. Try a different word.',
    results_one: '{{count}} result',
    results_other: '{{count}} results',
    previous: 'Previous',
    next: 'Next',
    missing: 'This chapter was not found.',
    readMore: 'Read more in the guide',
  },
  notFound: {
    title: 'Page not found',
    description: 'There is no page at this address. The link may be outdated or mistyped.',
    toDashboard: 'Back to dashboard',
    back: 'Go back',
    home: 'Home page',
    paletteHint: 'Looking for something? Search every page and record from the command palette.',
    openPalette: 'Open command palette',
  },

  sweeps: {
    parallel: 'Hyperparameter effect',
    parallelHint:
      'Each line is a trial. Color carries the metric magnitude; dashed lines produced no metric.',
    worse: 'worse',
    better: 'better',
    indistinguishable:
      '{{count}} more trials are within that margin of the winner; in practice they are indistinguishable.',
    failedTrials: '{{count}} trials failed',
    budgetAndReproduction: 'Budget and reproduction',
    totalTime: 'Total time',
    meanTime: 'Mean per trial',
    maxTime: 'Longest trial',
    queuedOfRequested: 'Queued / requested',
    rejectedCombinations:
      '{{count}} combinations were rejected at preflight; that part of the search never happened.',
    title: 'Hyperparameter sweeps',
    subtitle: 'Run one template across configurations and put the results side by side.',
    designTitle: 'Every trial is an ORDINARY training job',
    designHint:
      'There is no second executor: each trial passes through preflight, the memory ledger, the disk threshold, the queue and the retention policy exactly as any other job. The machine’s memory limit therefore holds by construction (trials run side by side while slots and memory allow, otherwise one after another), and a trial behaves no differently from a job started on its own.',
    list: 'Sweeps',
    name: 'Name',
    create: 'Start sweep',
    created: 'Sweep started',
    empty: 'No sweeps yet',
    emptyHint: 'Pick a template and a search space to start the first sweep.',
    strategy: 'Strategy',
    strategies: { grid: 'Grid (every combination)', random: 'Random (seeded)' },
    trials: 'Trials',
    rank: 'Rank',
    metric: 'Metric',
    metricHint:
      'Only metrics the template actually reports are listed; the platform decides the direction (higher or lower is better).',
    noMetric: 'no result',
    downscaledRetry: 'downscaled retry',
    configuration: 'Configuration',
    leaderboard: 'Leaderboard',
    leaderboardHint:
      'Trials without a metric are NOT dropped; they go last and take no rank: "bad result" and "no result" are not the same thing. Click a row to open that trial\u2019s training detail.',
    noTrials: 'No trials in this sweep',
    noTrialsHint: 'Every combination may have been refused at preflight; see the list below.',
    best: 'Best value',
    margin: 'Winning margin',
    marginHint: 'Difference between first and second.',
    range: 'Spread',
    rangeHint: 'Difference between the best and the worst trial.',
    scored: 'Scored trials',
    scoredHint: 'Trials that produced a metric / total.',
    narrowMargin: 'The winning margin is narrow',
    narrowMarginHint:
      'The gap between first and second ({{margin}}) is under 10% of the spread across trials ({{range}}). This ranking may change on the next seed; repeat it before making a lasting decision.',
    definition: 'Definition',
    seed: 'Seed',
    seedHint: 'Determines which combinations the random strategy picks.',
    maxTrials: 'Max trials',
    maxTrialsHint: 'If the grid exceeds this number the sweep is REFUSED, not truncated.',
    searchSpace: 'Search space',
    searchSpaceHint:
      'JSON mapping from field name to values. Either a list ({"lr": [1e-5, 5e-5]}) or a range ({"lora_r": {"min": 8, "max": 32, "count": 3}}).',
    invalidJson: 'The search space is not valid JSON.',
    rejected: 'Refused combinations',
    rejectedHint:
      'Configurations preflight did not accept are not dropped silently; they stay here with their reason.',
    noRejected: 'No refused combinations',
    noRejectedHint: 'Every combination in the search space was queued.',
    status: 'Status',
    statuses: { running: 'Running', completed: 'Completed', failed: 'No result' },
    cancel: 'Stop sweep',
    cancelTitle: 'Stop this sweep?',
    cancelDescription:
      '{{count}} queued or running trials will be cancelled. Finished trials and their results are kept.',
    cancelConsequence:
      'Queued trials are cancelled immediately; the running trial finishes its current step, writes a checkpoint and stops.',
    cancelled: 'Sweep stopped',
    delete: 'Delete sweep',
    deleteTitle: 'Delete this sweep?',
    deleteDescription:
      'Trials that never ran (cancelled while queued, refused by preflight) are deleted with the sweep. Trials that ran stay on the Training runs page as ordinary runs, with their checkpoints, metrics and model versions. This cannot be undone.',
    deleted: 'Sweep deleted',
    deletedDetailNoneKept: '{{deleted}} trials that never ran were deleted.',
    deletedDetail:
      '{{deleted}} trials that never ran were deleted; {{kept}} stayed on the Training runs page.',
    rankBy: 'Ranking metric',
    rankByHint: 'Changing the metric does not rerun any trial; it only changes the ranking.',
    metricChanged: 'Ranking metric updated',
    metricMissing: 'None of the finished trials produced “{{metric}}”',
    metricMissingHint:
      'So no trial was ranked. Re-rank by one of the metrics the trials produced: {{options}}',
    form: {
      title: 'New hyperparameter sweep',
      subtitle:
        'Runs the same template with different hyperparameters one after another; every trial is an ordinary training job.',
      taskDescription:
        'Choose the template to sweep. Evaluation-only is not a training template, so it is not listed.',
      namePlaceholder: 'lr-sweep',
      modelNameHint:
        'The trials’ model versions are registered under this name; if empty, the sweep name is used.',
      spaceTitle: 'Search space',
      spaceDescription:
        'Each row is a field and the values to try. Grid tries every combination; random tries a seeded subset.',
      boundFieldsNote:
        'Fields that determine the tokenization preview (chat template, system prompt, packing…) cannot be swept; set them in the fixed settings.',
      fieldLabel: 'Swept field {{n}}',
      choose: 'Choose a field',
      mode: 'Value format',
      list: 'List',
      range: 'Range',
      values: 'Values',
      min: 'Min',
      max: 'Max',
      count: 'Count',
      log: 'Logarithmic',
      logHint:
        'For fields swept across orders of magnitude (learning rate): 3 values from 1e-5 to 1e-3 become 1e-5, 1e-4, 1e-3.',
      addRow: 'Add field',
      removeRow: 'Remove the {{field}} row',
      asJson: 'Search space sent to the server (JSON)',
      rowErrors: {
        field: 'Choose a field.',
        duplicate_field: 'This field is already swept in another row.',
        empty: 'Enter at least one value.',
        number: 'Values must be numbers (e.g. 2e-5, 0.0001), separated by commas or spaces.',
        integer: 'This field needs whole numbers.',
        duplicate_value: 'The same value is given twice; the same trial would run twice.',
        range_order: '“Min” must be smaller than “Max”.',
        range_count: 'Count must be a whole number from 2 to 10.',
        range_log: 'A logarithmic range needs a “Min” above zero.',
      },
      fixedTitle: 'Fixed settings',
      fixedDescription:
        'Settings that stay the same in every trial (e.g. epochs, max_steps). Swept fields are hidden here.',
      previewDescription:
        'This template requires an approved tokenization and label-mask preview before queuing. One approval covers every trial.',
      searchTitle: 'Strategy and ranking',
      gridHint:
        'Grid tries every combination; the search space decides the number of trials (at most {{limit}}).',
      lowerIsBetter: 'Lower is better for this metric.',
      higherIsBetter: 'Higher is better for this metric.',
      planTitle: 'Trial plan',
      planDescription:
        'Every combination went through the same preflight used when a training run starts; nothing has been created yet.',
      planIdle: 'Choose a template and at least one valid search field.',
      planPending: 'Computing the plan…',
      planSummary: '{{viable}} / {{requested}} trials can be queued',
      planCommon: 'Problem that stops every trial',
      rejectedTrials: 'Combinations rejected for their own reason',
      planEstimate:
        'Estimated time from measured history: {{duration}} (measured for {{count}} of {{viable}} trials).',
      planNoEstimate: 'No time estimate: this setup has not been measured on this hardware yet.',
      vram: 'VRAM',
      verdict: 'Preflight',
      trialOk: 'Will be queued',
      trialRejected: 'Refused',
      submitHint: '{{count}} trials will be queued one after another.',
      blockers: {
        name: 'Give the sweep a name.',
        template: 'Choose a template.',
        space: 'The search space needs at least one valid field.',
        preview: 'Generate and approve the tokenization preview.',
        noViable: 'No trial can be queued; see the reasons in the plan.',
        plan: 'Waiting for the trial plan.',
        planError: 'The trial plan could not be built; the reason is shown in the plan panel.',
      },
    },
  },

  landing: {
    heroTitle: 'Run your own models from a single lab',
    heroSubtitle:
      'Datasets, training, evaluation and export — the whole loop, designed around the memory of the machine it runs on.',
    cta: 'Sign in',
    capabilitiesTitle: 'Capabilities',
    capabilities: {
      dataTitle: 'Data management',
      dataBody:
        'Format validation at upload time, deterministic splits, leakage scanning and a dataset card.',
      trainTitle: 'Training',
      trainBody:
        'Versioned templates, defaults chosen for the available memory (4-bit when needed), live log and metric streams, resume from checkpoint.',
      vramTitle: 'VRAM preflight',
      vramBody:
        'Estimated memory use before training starts; a configuration over capacity is never queued.',
      evalTitle: 'Evaluation',
      evalBody:
        'Mandatory baselines, domain-specific metrics, error analysis and a gold-set promotion gate.',
      exportTitle: 'Export',
      exportBody: 'Adapter, merged safetensors, GGUF and vLLM-verified output.',
      auditTitle: 'Audit',
      auditBody: 'An immutable audit log, secret redaction and role-based authorization.',
    },
    architectureTitle: 'Architecture',
    architectureBody:
      'The frontend talks only to the API. Training runs in a separate worker container using allowlisted templates. Large files live in object storage.',
    securityTitle: 'Security principles',
    security: {
      noShell: 'The API never runs an arbitrary shell or Docker command, under any circumstances.',
      secrets: 'Secrets stay server-side; they appear in no response and no log line.',
      audit: 'Destructive operations require name confirmation and a role check.',
      network: 'The training container has restricted network access.',
    },
    liveStatus: 'Live infrastructure status',
    statusUnreachable: 'Not reachable',
    gpuLabel: 'GPU',
    gpuValue: 'The cards in this machine · measured from the host machine',
    providerLabel: 'Provider',
    queueLabel: 'Queue',
  },

  auth: {
    loginTitle: 'Sign in',
    loginSubtitle: 'Sign in to reach the lab.',
    email: 'Email',
    password: 'Password',
    submit: 'Sign in',
    logout: 'Sign out',
    invalidCredentials: 'Wrong email or password.',
    sessionExpired: 'Your session expired. Please sign in again.',
    changePassword: 'Change password',
    currentPassword: 'Current password',
    newPassword: 'New password',
    passwordChanged: 'Password updated.',
    otherSessionsClosed: 'Sessions on other devices were signed out.',
    passwordMin: 'The password must be at least 8 characters.',
    mfa: {
      verifyTitle: 'Two-step verification',
      verifySubtitle: 'Enter the 6-digit code from your authenticator app.',
      verifyRecoverySubtitle: 'Enter one of your saved recovery codes.',
      setupTitle: 'Set up two-step verification',
      setupSubtitle:
        'Two-step verification is required for your role. Your session opens once setup is complete.',
      codesTitle: 'Recovery codes',
      code: 'Verification code',
      recoveryCode: 'Recovery code',
      recoveryHint: 'Each recovery code can be used only once.',
      useRecovery: 'Use a recovery code',
      useApp: 'Use the app code',
      verify: 'Verify',
      confirm: 'Verify and turn on',
      next: 'Continue',
      back: 'Back to sign-in',
      expired: 'The verification step expired; sign in again.',
      scan: 'Scan the QR code with an authenticator app (Google Authenticator, Microsoft Authenticator, 1Password…), then enter the code it shows.',
      qrAlt: 'Two-step verification QR code',
      manual: 'If you cannot scan the QR code, enter this key in the app:',
      account: 'Account: {{issuer}} · {{account}}',
      copySecret: 'Copy key',
      copied: 'Copied to clipboard',
      codesSubtitle:
        'If you lose access to your phone, sign in with these codes. Each works once and will not be shown again; store them somewhere safe.',
      copyCodes: 'Copy',
      downloadCodes: 'Download (.txt)',
      saved: 'I have saved these codes somewhere safe',
      continue: 'Continue',
      codesFileHeader: 'Akort recovery codes ({{account}}). Each code works once.',
    },
  },

  enterprise: {
    sso: {
      or: 'or',
      button: 'Sign in with {{provider}}',
      defaultProvider: 'Corporate SSO',
      failed: 'Single sign-on could not be completed. Please try again.',
      errors: {
        local_models_disabled:
          'No local model directory is configured: set LOCAL_MODELS_DIR in .env to an absolute path and restart the services.',
        local_model_path_invalid: 'The path must be absolute.',
        local_model_not_found: 'The path was not found.',
        local_model_path_outside:
          'The path is outside the configured local model directories or contains a symlink that leaves the root.',
        local_model_unrecognized:
          'This path is not a model: it must be a Hugging Face folder (config.json + .safetensors) or a .gguf file.',
        local_upload_bad_name: 'Invalid file name.',
        local_upload_bad_type:
          'This file cannot be uploaded: only model files are accepted; pickle weights and .py files are refused for security.',
        local_upload_bad_layout:
          'Choose a single .gguf file or a Hugging Face folder with config.json and at least one .safetensors file.',
        local_upload_too_large: 'The upload is too large.',
        local_upload_disk_full: 'There is no room on the server disk for this upload.',
        local_upload_not_found: 'Upload not found (it may have been cancelled or expired).',
        local_upload_chunk_too_large: 'The chunk is too large.',
        local_upload_offset_mismatch:
          'The chunk does not start where expected; the upload will resume.',
        local_upload_size_mismatch: 'The chunk exceeds the declared file size.',
        local_upload_incomplete: 'The upload is not complete; some files are missing.',
        local_upload_exists: 'The target directory already exists.',
        base_model_not_local:
          'Hugging Face catalog entries are not deleted here; only local models.',
        base_model_in_use:
          'This model is in use (open session, training, version or RAG index); stop the sessions first.',
        local_model_files_not_owned:
          'Only the files of a model uploaded from the browser are deleted; the server directory and the Ollama store are left alone.',
        gguf_not_embeddable:
          'A GGUF model cannot produce embeddings; pick an embedding model with a Hugging Face folder for the index.',
        inference_engine_needs_llamacpp:
          'A GGUF model is served only by llama.cpp; leave the engine on Automatic.',
        inference_engine_needs_gguf:
          'llama.cpp serves only GGUF models from the catalog; leave the engine on Automatic.',
        oidc_disabled: 'Single sign-on is disabled on this installation.',
        oidc_discovery_failed: 'The identity provider could not be reached.',
        oidc_issuer_mismatch: 'The identity provider configuration does not match.',
        oidc_state_invalid: 'The sign-in request is invalid or expired. Start again.',
        oidc_nonce_mismatch: 'The sign-in response does not belong to this request. Start again.',
        oidc_token_invalid: 'The identity provider response could not be verified.',
        oidc_token_missing: 'The identity provider returned no identity token.',
        oidc_exchange_failed: 'The code exchange with the identity provider failed.',
        oidc_email_missing: 'The identity provider did not return an email.',
        oidc_email_unverified: 'Your email is not verified at the identity provider.',
        oidc_domain_not_allowed: 'This email domain is not allowed to use single sign-on.',
        oidc_local_account_exists:
          'A local account with this email exists. For security it is not linked automatically; contact your administrator.',
        oidc_handoff_invalid: 'The sign-in code expired. Please sign in again.',
        oidc_missing_code: 'The identity provider did not complete the sign-in.',
        access_denied: 'The identity provider denied access.',
      },
    },
    tokens: {
      title: 'API tokens',
      subtitle: 'Scoped, expiring tokens for CI pipelines and scripts.',
      create: 'Create token',
      createHint: 'The token is shown only once; the server stores only its hash.',
      name: 'Name',
      nameHint: 'Say where it is used: "gitlab-ci training".',
      scopes: 'Scopes',
      lifetime: 'Lifetime (days)',
      lifetimeHint: 'There are no non-expiring tokens; at most 365 days.',
      neverAdmin:
        'A token never carries admin rights; user, secret, audit and approval actions cannot be done with a token.',
      viewerLimited:
        'A read-only account (Viewer, Security auditor) can only create read-scoped tokens.',
      createdTitle: 'Token created',
      shownOnce: 'This token will NOT be shown again. Copy it now and store it safely.',
      savedIt: 'I saved it',
      usage: 'Use it in the request header:',
      emptyTitle: 'No tokens yet',
      emptyBody: 'Create a token so a CI pipeline can start training or read results.',
      active: 'Active',
      revokedState: 'Revoked',
      expired: 'Expired',
      expires: 'Expires',
      lastUsed: 'Last used',
      never: 'Never',
      revoke: 'Revoke token',
      revokeWarning:
        'Every script using this token loses access immediately. This cannot be undone.',
      revoked: 'Token revoked.',
    },
    approvals: {
      pageTitle: 'Approvals',
      pageSubtitle:
        'Two-person rule: promotion and publishing wait for someone other than the requester.',
      pending: 'Pending',
      history: 'History',
      request: 'Request approval',
      requested: 'Approval requested',
      requestedHint:
        'It runs when someone else with approval permission in the project approves it.',
      ruleTitle: 'This project requires two-person approval',
      ruleHint:
        'Promotion is not applied directly: an approval request is created and, when someone else approves, the gate is re-evaluated AT THAT MOMENT and it runs.',
      ruleHintPublish:
        'Publishing does not start directly: an approval request is created and is queued when someone else approves.',
      ruleActive: 'The two-person rule is on for this project. Create an approval request instead.',
      ruleOff:
        'The two-person rule is off for this project; promotion and publishing run directly.',
      requestedBy: 'Requested by {{who}} · {{when}}',
      waitingForOther: 'Waiting for someone else to approve',
      publishNeedsPermission:
        'Only someone with publish permission (Maintainer, Owner, Administrator) can approve a Hub publication; you can reject it.',
      overrideReason: 'Gate justification',
      approve: 'Approve',
      reject: 'Reject',
      cancel: 'Cancel request',
      approveTitle: 'Approve and run',
      approveHint:
        'Approving runs the action immediately. The gate is re-evaluated now; if the dossier has gaps the request fails.',
      approveAndRun: 'Approve and run',
      rejectTitle: 'Reject request',
      rejectHint: 'The requester needs to know what to fix; a reason is required.',
      note: 'Note',
      noteRequired: 'Write a reason for the rejection.',
      approved: 'Approved and executed.',
      rejected: 'Request rejected.',
      cancelled: 'Request cancelled.',
      failedTitle: 'The last approval request could not be executed',
      noneTitle: 'No pending approvals',
      noneBody: 'Promotion or publishing requests appear here.',
      selectProject: 'Select a project first',
      selectProjectHint: 'Approvals are per project; pick one from the top bar.',
      openVersion: 'Open version',
      action: 'Action',
      requester: 'Requester',
      decider: 'Decided by',
      actions: {
        model_version: { promote: 'Promotion', publish: 'Hub publish' },
      },
      pendingTitle: {
        model_version: {
          promote: 'Promotion awaits approval',
          publish: 'Hugging Face Hub publish awaits approval',
        },
      },
      status: {
        pending: 'Pending',
        executed: 'Executed',
        rejected: 'Rejected',
        cancelled: 'Cancelled',
        failed: 'Failed',
      },
    },
    governance: {
      open: 'Governance',
      title: '{{name}} · governance',
      tab: 'Rules and quotas',
      adminOnly:
        'Only an administrator changes these; the person bound by a rule cannot turn it off.',
      twoPerson: 'Two-person rule',
      twoPersonHint: 'Promotion and Hub publishing wait for someone other than the requester.',
      twoPersonBadge: 'Two-person rule',
      gpuQuota: 'Monthly GPU-hour quota',
      gpuQuotaHint: 'When exceeded, new training is not queued; running jobs are not stopped.',
      storageQuota: 'Storage quota (GiB)',
      storageQuotaHint:
        'Checkpoint, artifact, export and dataset files. When exceeded, new training is not queued.',
      unlimited: 'Unlimited',
      usage: 'Usage this month',
      usageHint:
        'GPU-hours count from the start of the calendar month; storage is undeleted checkpoint, artifact, export and dataset files.',
      gpuUsed: 'GPU-hours',
      storageUsed: 'Storage',
      hours: 'hours',
      exceeded: 'Exceeded',
      saved: 'Governance settings saved.',
      invalidLimit: 'Enter a number of 0 or more, or leave it empty for no limit.',
    },
    members: {
      projectRole: 'Project role',
      accountRole: 'Account role',
      projectRoleFor: 'Project role for {{email}}',
      roleChanged: 'Project role updated: {{role}}.',
      tab: 'Members',
      hint: 'The project role decides what a member can do in this project. Read-only accounts (Viewer, Security auditor) never write, whatever the role. Administrators reach every project.',
      emailPlaceholder: 'person@example.com',
      add: 'Add',
      added: 'Member added.',
      empty: 'No members yet.',
      remove: 'Remove member',
      removeWarning:
        'The person loses access to this project. Records they created are not deleted.',
      removed: 'Member removed.',
    },
    webhooks: {
      title: 'Webhooks',
      subtitle:
        'Event notifications: run finished, gate blocked, disk full, approval pending, monitoring alert.',
      create: 'Add webhook',
      created: 'Webhook added.',
      name: 'Name',
      url: 'URL',
      urlHint:
        'The full URL is stored encrypted and never shown again. Loopback addresses are always blocked, and internal addresses too unless the installation allows them (WEBHOOK_ALLOW_PRIVATE_TARGETS).',
      project: 'Scope',
      projectHint: 'Leave empty to receive events from every project (and disk alerts).',
      allProjects: 'All projects',
      secret: 'Signing secret',
      secretHint:
        'At least {{count}} characters. The receiver must have the same secret; it is never shown again.',
      generate: 'Generate',
      secretGenerated: 'Secret generated and copied to the clipboard.',
      secretGeneratedShown:
        'Secret generated but could not be copied; it is shown in the field, select and copy it.',
      events: 'Events',
      eventNames: {
        run_completed: 'A training run finished successfully.',
        run_failed: 'A training run failed or its worker disappeared.',
        run_time_limit_risk: 'The projected end of a training run exceeds the job time limit.',
        run_auto_resumed:
          'A training run that hit the time limit resumed from its last checkpoint.',
        gate_blocked: 'The promotion or publish gate stopped a version.',
        disk_threshold: 'The disk threshold was exceeded; new jobs are not queued.',
        approval_requested: 'An action is waiting for approval.',
        approval_decided: 'An approval request was approved, rejected or failed.',
        alert_firing:
          'A monitoring alert fired (disk, GPU temperature, queue backlog, API errors).',
        alert_resolved: 'A monitoring alert resolved.',
      },
      verifyTitle: 'How the receiver verifies the signature',
      verifyBody:
        'Every request carries X-Akort-Signature and X-Akort-Timestamp. The signature covers the timestamp, so an old request cannot be replayed.',
      lastDelivery: 'Last delivery',
      active: 'Active',
      sendTest: 'Send test notification',
      testQueued: 'Delivery queued.',
      history: 'Delivery history',
      historyTitle: '{{name}} · deliveries',
      historyHint: 'Failed deliveries are retried 5 times with increasing delays.',
      noDeliveries: 'No deliveries yet.',
      event: 'Event',
      attempts: 'Attempts',
      error: 'Error',
      when: 'When',
      redeliver: 'Redeliver',
      delete: 'Delete webhook',
      deleteWarning:
        'No more notifications go to this address; its delivery history is deleted too.',
      deleted: 'Webhook deleted.',
      emptyTitle: 'No webhooks yet',
      emptyBody: 'Notify a channel when training finishes or a gate blocks.',
      status: {
        pending: 'Pending',
        delivered: 'Delivered',
        retrying: 'Will retry',
        failed: 'Failed',
        skipped: 'Skipped',
      },
    },
    audit: {
      exportHint: 'Action and date filters apply. The export itself is recorded.',
      exported: 'Audit log downloaded.',
    },
  },

  dashboard: {
    title: 'Dashboard',
    subtitle: 'The lab right now',
    activeTrainings: 'Active training runs',
    noActiveTrainings: 'No training is running right now.',
    queueStatus: 'Queue status',
    recentRuns: 'Recent runs',
    bestMetrics: 'Best metrics',
    totalGpuHours: 'Total GPU hours',
    counts: {
      datasets: 'Datasets',
      models: 'Models',
      runs: 'Runs',
      promoted: 'Promoted versions',
      exports: 'Exports',
    },
    diskUsage: 'Disk usage',
    vramUsage: 'VRAM usage',
    checkpointSpace: 'Checkpoint space',
    plannedBudget: 'Preflight capacity',
    capacitySource: {
      node: 'measured node',
      nodeUnified: 'measured node, unified memory',
      profile: 'hardware profile',
    },
    startTraining: 'Start training',
    emptyTitle: 'Nothing here yet',
    emptyBody: 'Create a project and a dataset first, then start your first training run.',
  },

  projects: {
    title: 'Projects',
    subtitle: 'Keep your work separated per project',
    create: 'Create project',
    name: 'Project name',
    slug: 'Short name (slug)',
    description: 'Description',
    domain: 'Domain',
    domains: { cybersecurity: 'Cybersecurity', health: 'Health', general: 'General' },
    domainHint: 'The domain determines which evaluation metrics and warnings apply.',
    emptyTitle: 'No projects yet',
    emptyBody: 'Start by creating your first project.',
    stats: {
      datasets: 'Datasets',
      models: 'Models',
      runs: 'Runs',
      active: 'Active',
    },
    archiveWarning:
      'Type the project name exactly to archive it. This action is written to the audit log.',
    created: 'Project created.',
    updated: 'Project updated.',
    archived: 'Project archived.',
    archive: 'Archive project',
    archiveConsequence:
      'The project disappears from lists. Datasets, runs, model versions, exports and audit records are NOT deleted; turn on “Show archived” to see it and restore it.',
    showArchived: 'Show archived',
    archivedBadge: 'Archived',
    archivedOn: 'Archived on {{date}}',
    unarchive: 'Restore',
    unarchived: 'Project restored from the archive.',
    makeActive: 'Make active',
    activeProject: 'Active project',
    governanceForbidden: 'You are not allowed to see this information.',
    governanceLoadFailed: 'Could not load this information.',
  },

  datasets: {
    import: {
      title: 'Import a dataset from a remote source',
      subtitle:
        "The source is inspected first (columns and sample rows are read; nothing is saved). Imported rows go through the platform's own validation pipeline.",
      ref: 'Source id',
      refHint: 'Format: owner/dataset-name',
      inspect: 'Inspect',
      split: 'Config / split',
      file: 'File in archive',
      columns: 'Columns',
      sample: 'Sample row',
      mapping: 'Field mapping',
      mappingMissing: 'Import cannot start until these fields are mapped: {{fields}}',
      limit: 'Row limit',
      limitHint: 'One import must not fill the disk; the cap is 200,000.',
      longField:
        'Column “{{column}}” averages {{chars}} characters in the sample rows. It lengthens the prompt; if it fills the max sequence length (default 1024 tokens) the answer is cut and that example cannot be trained. If this text is needed to find the answer, use RAG instead of carrying long context in the prompt.',
      allRows: 'Import all rows ({{rows}})',
      allRowsUnknown: 'Import all rows (at most {{max}})',
      keepColumns: 'Keep extra columns',
      keepColumnsHint:
        'Selected columns are not used in training; they stay on each row as extra fields. Use them for split grouping (group_by), as a RAG corpus context prefix or as the source text of a query set.',
      dropDuplicates: 'Drop duplicate rows',
      dropDuplicatesHint:
        'Rows whose mapped and kept fields are identical are imported once. For example when building a RAG corpus from the 240 law texts behind 13,954 questions.',
      allRowsHint:
        'Every row of the source is imported. Turn it off to choose how many rows to take.',
      totalRows: 'The source has {{rows}} rows in total.',
      tooManyRows:
        'The source has {{rows}} rows; one import takes at most {{max}}. The first {{max}} rows will be imported.',
      start: 'Import',
      queued: 'Import queued',
    },
    title: 'Datasets',
    subtitle: 'Validated on upload, splits computed exactly once',
    create: 'Create dataset',
    name: 'Dataset name',
    description: 'Description',
    modality: 'Modality',
    modalities: { text: 'Text', audio: 'Audio', image: 'Image', tabular: 'Tabular' },
    taskType: 'Task type',
    format: 'Format',
    formatHint: 'The format determines which training templates can be used.',
    license: 'License',
    tags: 'Tags',
    classification: 'Classification',
    classifications: {
      public: 'Public',
      internal: 'Internal',
      confidential: 'Confidential',
      restricted: 'Restricted',
    },
    classificationHint:
      'For restricted datasets the download link is short-lived and every access is audited.',
    retentionNote: 'Retention note',
    deidentified: 'De-identified',
    deidentifiedHint:
      'The platform does not de-identify anything automatically; that is the uploader’s responsibility.',
    versions: 'Versions',
    version: 'Version',
    newVersion: 'New version',
    upload: 'Upload file',
    uploadHint: 'Choose a JSONL file. Large files are uploaded in parts.',
    uploading: 'Uploading',
    validating: 'Validating',
    warningsTitle: 'Warnings',
    validate: 'Start validation',
    revalidate: 'Revalidate',
    statuses: {
      uploading: 'Uploading',
      validating: 'Validating',
      ready: 'Ready',
      invalid: 'Invalid',
    },
    rowCount: 'Rows',
    size: 'Size',
    contentHash: 'Content hash',
    splitHash: 'Split hash',
    split: 'Split',
    splitConfig: 'Split settings',
    trainRatio: 'Train ratio',
    validationRatio: 'Validation ratio',
    testRatio: 'Test ratio',
    stratifyBy: 'Stratify by',
    groupBy: 'Group by',
    seed: 'Seed',
    leakageThreshold: 'Leakage threshold',
    stats: 'Statistics',
    labelDistribution: 'Label distribution',
    lengthStats: 'Length distribution',
    leakage: 'Leakage scan',
    leakageNone: 'No near-duplicates found between train and eval.',
    leakageFound: '{{count}} near-duplicate pairs found.',
    leakageWarning:
      'Evaluation results may look optimistic. Consider removing the overlapping examples.',
    duplicates: 'Duplicate rows',
    validationErrors: 'Validation errors',
    errorLine: 'Line',
    errorCode: 'Code',
    errorMessage: 'Message',
    preview: 'Preview',
    card: 'Dataset card',
    cardEdit: 'Edit card',
    cardGenerated: 'Auto-generated',
    cardEdited: 'Edited',
    files: 'Files',
    downloadUrl: 'Download link',
    urlExpires: 'The link is valid for {{seconds}} seconds.',
    emptyTitle: 'No datasets yet',
    emptyBody: 'Start by uploading a JSONL file.',
    archiveWarning: 'Type the dataset name exactly to delete it.',
    created: 'Dataset created.',
    createdUploadFailed:
      'Dataset created, but the file upload or validation did not finish. Upload the file again in the Files tab.',
    fileUploaded: 'File uploaded.',
    validationStarted: 'Validation queued.',
    lineage: 'Lineage',
    derivedFrom: 'Derived from version',
    listVersionCount_one: '{{count}} version',
    listVersionCount_other: '{{count}} versions',
    listAllVersions: 'See all versions ({{count}})',
  },

  flows: {
    nextSteps: {
      title: 'Next step',
      evaluate: 'Evaluate',
      goToVersion: 'Go to version',
      openGate: 'Open promotion gate',
      mockHint: 'DEMO run: evaluation needs real weights, so it is not offered here.',
      postProcessing:
        'Training finished; the model version and the reproducibility package are being prepared. They appear here within a few seconds.',
    },
    stageRail: {
      label: 'Run stages',
      state: {
        complete: 'done',
        active: 'in progress',
        failed: 'failed here',
        stopped: 'stopped here',
        pending: 'not reached',
      },
    },
    stats: {
      totalDuration: 'Total duration',
      primaryMetric: 'Primary metric',
    },
    failure: {
      title: 'Run failed',
      cause: 'Likely cause',
      fix: 'What to do',
      excerpt: 'Last error lines from the log',
      clone: 'Clone and fix',
      allLogs: 'All logs',
      guide: {
        host_oom: {
          cause:
            'The container exceeded the host RAM and the kernel stopped it (not GPU memory). The platform limits each job to the RAM that was free when it started; another job running at the same time, a browser or a large model load narrows that room.',
          fix: 'Retry once the concurrent jobs have finished and close large applications on the machine. Lowering the batch size is usually not enough: model loading and data live in host RAM. The limit is set with `TRAINING_JOB_MEMORY_LIMIT_MB` (Guide: How training works).',
        },
        oom: {
          cause: 'The GPU ran out of memory: the batch, sequence length or model did not fit.',
          fix: 'Clone the run and lower the batch size or max sequence length; enable gradient checkpointing or pick a quantized setting. The VRAM estimate in the form updates as you change them.',
        },
        data_error: {
          cause:
            'The training data could not be read in the format the template expects (missing field, bad label, broken line).',
          fix: 'Open the dataset version, run validation and fix the reported lines; then clone the run with the corrected version.',
        },
        non_finite_loss: {
          cause:
            'The loss or gradient norm became NaN and the weights broke. Most often: examples whose whole answer is cut at the max sequence length because the prompt is too long; also a too-high learning rate or fp16 overflow.',
          fix: 'Check the “answer truncated” warning in the tokenization preview: raise the max sequence length or drop the field that makes the prompt long (e.g. input) from the mapping. A lower learning rate and bf16 also help.',
        },
        post_processing: {
          cause:
            'Training itself finished; a step after it (reproducibility pack, model version or log archive) failed.',
          fix: 'The checkpoints are intact. Create the model version from the Checkpoints tab if it is missing; the rest can be retried without retraining.',
        },
        runtime: {
          cause:
            'The training container stopped with an error from the training code or a library.',
          fix: 'Read the error lines below: they usually name the setting at fault (for example a metric name). Clone the run and change that setting.',
        },
        orphaned: {
          cause:
            'The worker stopped sending heartbeats; the process or the machine was interrupted.',
          fix: 'Resume from the last checkpoint. If it keeps happening, check the machine on the Infrastructure page.',
        },
        infrastructure: {
          cause:
            'The platform could not start or reach the training container (image, disk, network).',
          fix: 'Check free disk space and the node status on the Infrastructure page. Resume if there is a checkpoint, otherwise clone the run.',
        },
        disk_full: {
          cause:
            'The disk passed the stop threshold during training; the platform stopped training after writing a checkpoint.',
          fix: 'Free space by deleting old checkpoints, exports or dataset versions, then resume from the last checkpoint.',
        },
        validation: {
          cause: 'The configuration was rejected before training started.',
          fix: 'Clone the run; the form shows which field is invalid.',
        },
        unknown: {
          cause: 'The run did not report a specific error code.',
          fix: 'Read the log lines below and in the Logs tab, then clone the run to retry.',
        },
      },
    },
    metrics: {
      primary: 'Primary metric: {{key}}',
      primaryBadge: 'Primary',
      lowerBetter: 'lower is better',
      higherBetter: 'higher is better',
      singlePoint: 'single measurement · step {{step}}',
      empty: 'No metrics have been recorded for this run yet.',
      systemHint: 'Durations, speeds, counters and optimizer state — not quality measures.',
      groups: {
        evaluation: 'Evaluation',
        training: 'Training',
        system: 'System',
      },
      all: 'All metrics ({{count}})',
      allHint: 'Grouped; identical eval_x / eval/x duplicates are shown once.',
    },
    evaluate: {
      description: 'Scores the model on an evaluation set and reports it against a baseline.',
      target: 'Evaluated',
      version: 'Model version',
      suite: 'Evaluation set',
      recommended: 'recommended',
      checkpointHint:
        'A checkpoint result is not tied to a model version and does not count for the promotion gate.',
      noVersions: 'No model version to evaluate',
      noVersionsHint: 'Create a version from a completed run first.',
      goToRuns: 'Go to trainings',
      noSuites: 'This project has no evaluation set',
      noSuitesHint: 'An evaluation set fixes the data and metrics every version is scored on.',
      taskMismatch:
        'This set is for "{{suite}}" but the model is "{{model}}"; the result may not be meaningful.',
      baselineHint: 'The result is reported as a difference from this baseline.',
      baselineGenHint:
        'Majority and random baselines are only computed for classification; compare against the previous version instead.',
      judgeFromSuite: 'LLM-as-judge is configured on the set.',
      judgeRuntime: 'Where the judge runs',
      judgeSessionOption: 'In session: {{name}} ({{engine}})',
      judgeLocal: 'Load in the evaluation container (transformers, bf16)',
      judgeSessionHint:
        'Scoring is sent to the session in parallel; the judge is not reloaded. Keep the session open until the evaluation ends.',
      judgeLocalHint:
        'The judge is reloaded in the container for every evaluation and calls run one by one.',
      judgeNoSession:
        'No ready session serves this judge model; the judge will load in the container. Open a session to score in parallel and faster. Judges catalogued for inference only (such as NVFP4) need a session.',
      targetKinds: {
        version: 'Model version',
        session: 'Inference session',
      },
      session: 'Inference session',
      sessionHint:
        "Predictions come from the session's endpoint (e.g. NVFP4 vs BF16 on the same set). The endpoint gives no logits, so loss is not measured; only generation sets (llm-sft) are listed.",
    },
    evaluations: {
      target: 'Evaluated',
      headline: 'Headline metric',
      deltaVs: 'Δ vs {{baseline}}',
      sessionTarget: 'session',
    },
    createVersion: {
      description: 'Registers a checkpoint of "{{run}}" as a model version.',
      model: 'Model',
      existing: 'Existing model',
      new: 'New model',
      newHint:
        'If no model has this name in the project, it is created with the run’s task type and base model.',
      noCheckpoint: 'This run has no usable checkpoint',
      noCheckpointHint:
        'A version needs weights. The run may have ended before writing a checkpoint, or the checkpoints were cleaned up.',
      notes: 'Notes',
      created: 'Version v{{version}} created.',
    },
    version: {
      validate: 'Mark as validated',
      validated: 'Version marked as validated.',
      draftTitle: 'Draft versions cannot be promoted',
      draftHint:
        'Promotion is only allowed from a validated version. Mark it as validated after reviewing the evaluation.',
      notEvaluated: 'This version has not been evaluated',
      notEvaluatedHint: 'The promotion gate reads the gold-set evaluation of this version.',
    },
    decision: {
      title: 'Decision',
      training: 'Training (primary metric)',
      evaluation: 'Latest evaluation',
      evaluateGold: 'Evaluate on the gold set',
      vsIncumbent: 'Against the promoted version',
    },
    readiness: {
      title: 'Ready to promote',
      score: '{{passed}}/{{total}} ready',
      optional: 'optional',
      open: 'Open',
      state: {
        ok: 'done',
        todo: 'to do',
        warn: 'needs a reason',
        blocked: 'blocked',
        info: 'info',
        loading: 'checking',
      },
      goldEvaluated: 'Evaluated on the gold set',
      goldMissing: 'Not evaluated on the gold set',
      otherEvaluations: '{{count}} evaluation(s) on other sets',
      evaluationRunning: 'Evaluation in progress',
      noGold: 'The project has no gold set',
      noGoldHint: 'Without a gold set the gate passes without a measurement.',
      gateOpen: 'Promotion gate passes',
      gateOverride: 'Gate passes only with a written reason',
      gateBlocked: 'Promotion gate blocks',
      dossierComplete: 'Compliance dossier complete',
      dossierMissing: 'Compliance dossier: {{count}} item(s) missing',
      draft: 'Status: draft (not validated)',
      status: 'Status: {{status}}',
      license: 'Base model license: {{license}}',
      exports: '{{count}} export(s)',
      noExports: 'No export yet',
      twoPerson: 'Promotion needs a second person’s approval.',
    },
    lineage: {
      dataset: 'Dataset',
      run: 'Run',
      checkpoint: 'Checkpoint',
      version: 'Version',
      exports: 'Exports',
    },
    promote: {
      caption: 'Candidate compared with the promoted version',
      metric: 'Metric',
      candidate: 'Candidate',
      incumbent: 'Promoted',
      incumbentVersion: 'Promoted (v{{version}})',
      delta: 'Difference',
      verdict: 'Verdict',
      better: 'Better',
      worse: 'Worse',
      noise: 'Within noise',
      noDifference: 'No difference',
      overlap: 'intervals overlap',
      noOverlap: 'intervals do not overlap',
      pairedDifference: 'Paired difference (95%)',
      pairedExcludesZero: 'excludes 0 over {{count}} shared samples',
      pairedIncludesZero: 'includes 0 over {{count}} shared samples',
      latency: {
        title: 'Latency',
        p50_ms: 'Latency p50 (ms)',
        p95_ms: 'Latency p95 (ms)',
        mean_ms: 'Latency mean (ms)',
      },
      sampleCount: 'n = {{count}}',
      mdd: 'smallest detectable difference {{value}}',
      underpowered: 'too few samples',
      noSignificance:
        'No confidence interval was recorded; whether the difference is real is unknown.',
    },
    models: {
      noVersions: 'No version yet.',
      completedRuns: 'Completed trainings: {{count}}',
      goToRuns: 'All trainings',
    },
  },

  palette: {
    title: 'Command palette',
    placeholder: 'Search pages, projects, datasets or runs...',
    actions: 'Actions',
    pages: 'Pages',
    records: 'Records',
    context: 'On this page',
    compareRuns: 'Compare runs',
    requestPromotion: 'Request promotion approval',
    runPromoteGate: 'Run the promotion gate',
    toggleDensity: 'Toggle table density',
    compareThisRun: 'Compare this run',
    hint: 'Command palette',
  },
  trainingForm: {
    instructionMix: {
      title: 'Instruction-retention mix',
      description:
        'General instruction examples are mixed into the domain data so the model keeps following language and format instructions. General examples keep their own format and system prompt. Recommended for multi-epoch, single-pattern training.',
      dataset: 'General instruction dataset',
      version: 'Version',
      off: 'Off',
      ratio: 'Mix ratio',
      ratioHint: 'Share of general examples in the training set (0.01–0.5). Usually 0.1–0.2.',
      keptVersion: 'Selected version: {{id}}… (pick a dataset to change it)',
      summary:
        '{{mixed}} general examples will be mixed into {{domain}} domain examples ({{share}}% of the training set).',
    },
    stepNav: 'Form sections',
    sections: {
      task: 'Task',
      data: 'Data',
      model: 'Base model',
      config: 'Settings',
      preview: 'Preview',
    },
    taskTitle: 'What do you want to do?',
    taskDescription:
      'Pick a task; dataset and base model options are filtered by it. The badge on each card shows how many compatible datasets this project has.',
    groups: {
      llm: 'Text generation (LLM)',
      text: 'Text understanding',
      audio: 'Audio',
      image: 'Image',
      tabular: 'Tabular',
      evaluation: 'Evaluation',
      other: 'Other',
    },
    templateNames: {
      'asr-whisper-lora': 'Whisper LoRA (ASR)',
      'audio-classification': 'Audio Classification',
      'cross-encoder-rerank': 'Reranking (Cross-Encoder)',
      'embedding-finetune': 'Embedding Fine-tuning',
      'evaluation-only': 'Evaluation Only',
      'llm-continued-pretrain': 'LLM Continued Pre-training (CPT)',
      'llm-orpo-lora': 'LLM Preference Optimization (ORPO / DPO / KTO)',
      'llm-sft-lora': 'LLM SFT (QLoRA/LoRA)',
      'tabular-classification': 'Tabular Classification (Gradient Boosting)',
      'text-classification': 'Text Classification',
      'token-classification': 'Named Entity Recognition (NER)',
      'vision-classification': 'Image Classification',
    },
    templateHints: {
      'llm-sft-lora':
        'Teach a language model to answer in your format from instruction or chat data.',
      'llm-orpo-lora':
        'Align a model to preferred behaviour with chosen/rejected answer pairs (after SFT).',
      'llm-continued-pretrain':
        'Extend the model’s domain vocabulary and knowledge with raw domain text.',
      'text-classification': 'Assign labels to texts (e.g. log line -> attack type).',
      'token-classification': 'Tag entities in text (IP, host, user, CVE...).',
      'embedding-finetune':
        'Train an embedding model that pulls similar texts together (search, clustering).',
      'cross-encoder-rerank': 'Re-rank search results by scoring query-document pairs.',
      'asr-whisper-lora': 'Adapt the Whisper speech-to-text model to your own recordings.',
      'audio-classification': 'Classify audio clips (e.g. alert severity).',
      'vision-classification': 'Classify images (e.g. screenshot type).',
      'tabular-classification':
        'Predict a class from numeric and categorical columns; no GPU needed.',
      'evaluation-only': 'Evaluate an existing model without training.',
    },
    compatibleCount: 'Compatible data: {{count}}',
    noCompatible: 'Needs data',
    needData: 'No suitable dataset?',
    createDataset: 'Create dataset',
    dataTitle: 'Dataset',
    dataDescription: 'Only datasets in a format this task accepts are listed: {{formats}}.',
    datasetPlaceholder: 'Select a dataset',
    noReadyVersion:
      'This dataset has no ready (validated) version yet; wait for validation to finish.',
    formatSynced: 'The data format ({{format}}) was written to the configuration automatically.',
    modelTitle: 'Base model',
    modelDescription:
      'The list is filtered by the selected task. Each row shows which hardware the verification was measured on.',
    model: {
      placeholder: 'Select a base model',
      verifiedOnly: 'Only models verified on this machine',
      verifiedHere: 'verified on this machine',
      verifiedOn: 'measured on {{gpu}}',
      unverified: 'not verified',
      thisMachine: 'this machine',
      fallbackAll:
        'No model is verified on this machine ({{machine}}); showing all models. Their measurements were taken on other hardware ({{gpus}}), so the VRAM estimate is less certain.',
      fallbackAllNoGpu:
        'No model is verified on this machine ({{machine}}); showing all models. The VRAM estimate is less certain for unverified models.',
      fallbackTask:
        'No catalogue model is tagged for this task; showing all models of this modality.',
      empty:
        'The catalogue has no model for this modality. You can add a Hugging Face model from the Hardware page.',
      noneVerified:
        'No model is verified on this GPU ({{machine}}), so the list is empty. Turn the filter off to see all models.',
      turnOffFilter: 'Turn off the filter',
    },
    configTitle: 'Settings',
    configDescription:
      'Defaults come from the template and are adjusted on the server to this machine’s capabilities. The (i) button explains each parameter.',
    advancedToggle: 'Advanced settings ({{count}})',
    hardwareNote:
      'This machine is {{machine}} ({{backend}}): no bitsandbytes. Defaults were adjusted for it: {{changes}}.',
    previewNeedsSelection: 'Select a dataset and a base model to generate the preview.',
    summary: {
      title: 'Summary and preflight',
      task: 'Task',
      dataset: 'Data',
      model: 'Base model',
      trainingBackend: 'Training backend',
      machine: 'Machine',
      notSelected: 'not selected',
      steps: 'Estimated steps',
      duration: 'Estimated time',
      notMeasured: 'Not measured',
      durationRange: 'Range {{low}} – {{high}}',
      durationBasis: 'n={{count}} similar runs measured on this hardware',
      durationOverhead: 'includes setup and evaluation overhead ({{overhead}})',
      durationScaled:
        'Past runs used different settings; scaled by the effective batch difference.',
      reasons: {
        no_history:
          'No completed run with this template + model + hardware yet; the first run will measure it.',
        no_steps: 'Select a dataset version to compute the step count.',
        unknown_hardware: 'The node that will run the job is unknown; no time estimate.',
      },
      vramPending: 'Select a base model for the VRAM estimate.',
      vramNotApplicable: 'This template does not need a GPU memory estimate.',
      getCode: 'Get code',
      shortcut: 'Ctrl/⌘ + Enter',
    },
    checklist: {
      title: 'Before queueing',
      remaining: '{{count}} missing',
      done: 'Done',
      missing: 'Missing',
      project: 'Select a project at the top',
      task: 'Task selected',
      dataset: 'Dataset version',
      baseModel: 'Base model',
      name: 'Run name',
      preview: 'Tokenization preview approved',
    },
    fix: {
      apply: 'Apply',
      applied: 'Fix applied',
      label: 'Fix: {{changes}}',
    },
    clone: {
      title: 'Clone of {{name}}',
      defaultName: '{{name}}-clone',
      notice:
        'The form was filled with the template, dataset, base model and configuration of {{name}}. Change what you need and queue it as a new job.',
      failed: 'The job to clone could not be read; the form opened with defaults.',
    },
    code: {
      title: 'Get code',
      description:
        'Reproduce this setup through the API. The body is exactly what the "Queue run" button sends.',
      language: 'Language',
      tokenNote:
        'The token value is never written into the code; it is read from the $AKORT_TOKEN environment variable. Create the token with only the scopes it needs.',
      tokenHint: 'Create a token under Settings > API tokens and export it as AKORT_TOKEN.',
      previewHint:
        'This template requires an approved tokenization preview; generate it first and review the output.',
      createToken: 'Create API token',
      copied: 'Copied',
    },
    trainWithThis: 'Train with this data',
    trainWithThisHint: 'Opens the new run form with a template that accepts this dataset.',
    projectSwitched:
      'The active project was switched to the record’s project; the job will be queued there.',
    dataset: {
      fileTitle: '1 · File',
      fileDescription:
        'Choose your JSONL file. The format is detected from the first lines and previewed; the file is only uploaded when you submit the form.',
      drop: 'Choose a file or drop it here',
      dropHint: 'JSONL; one JSON object per line. Large files are uploaded in chunks.',
      change: 'Click to change, or drop another file',
      emptyFile: 'The file looks empty.',
      detecting: 'Detecting format...',
      detected: 'Detected format: {{format}}',
      undetectedTitle: 'Format could not be detected',
      undetected:
        'The lines do not carry the required fields of any known format. Pick the format below; the sample file shows the expected structure.',
      validRows: '{{valid}}/{{total}} sample lines pass the platform’s validation.',
      rowError: 'Line {{line}}: {{message}}',
      trainsWith: 'Can be trained with:',
      otherCandidates: 'Other possible formats: {{formats}}',
      preview: 'First {{count}} lines',
      moreColumns: '· +{{count}} more columns',
      formatTitle: '2 · Format',
      formatDescription: 'Filled from the detected format; change it if needed.',
      formatPlaceholder: 'Select a format',
      formatMismatch:
        'The selected format ({{selected}}) differs from the detected one ({{detected}}); validation will likely fail.',
      requiredKeys: 'Required fields',
      example: 'Example line',
      downloadSample: 'Download sample file',
      noSample: 'No sample file for this format.',
      sampleMediaNote:
        'The sample contains only the manifest; audio/image files are needed separately.',
      detailsTitle: '3 · Details',
      splitTitle: '4 · Split',
      splitHint:
        'Reproducible split: the same seed and the same content always produce the same train/validation/test partition.',
      splitSum: 'Total {{sum}} ✓',
      splitSumInvalid: 'The ratios must add up to 1 (currently {{sum}}).',
      stratifyLabel: 'Stratify by label',
      stratifyHint:
        'Class proportions are kept in every split; rare classes do not vanish from test.',
      groupBySpeaker: 'Group by speaker',
      groupHint: 'Recordings of the same speaker stay in one split, preventing leakage.',
    },
    params: {
      activation: 'Activation',
      algorithm: 'Algorithm',
      append_eos: 'Append EOS to documents',
      apply_vad_trim: 'Trim silence (VAD)',
      augmentation: 'Augmentation',
      baseline: 'Baseline',
      baseline_model_version_id: 'Baseline model version',
      beta: 'Beta (preference weight)',
      bf16: 'bf16 compute',
      bnb_4bit_compute_dtype: '4-bit compute dtype',
      bnb_4bit_use_double_quant: 'Double quantization',
      categorical_encoding: 'Categorical encoding',
      chat_template_source: 'Chat template source',
      class_weighting: 'Class weighting',
      color_jitter: 'Color jitter',
      colsample_bytree: 'Columns per tree',
      compute_calibration: 'Compute calibration',
      compute_feature_importance: 'Compute feature importance',
      compute_permutation_importance: 'Compute permutation importance',
      custom_chat_template: 'Custom chat template',
      cutmix_alpha: 'CutMix alpha',
      dataloader_workers: 'Data loader workers',
      dataset_format: 'Dataset format',
      deterministic: 'Deterministic execution',
      early_stopping_patience: 'Early stopping patience',
      early_stopping_rounds: 'Early stopping rounds',
      early_stopping_threshold: 'Early stopping threshold',
      eos_token: 'EOS token',
      error_analysis_top_n: 'Error analysis samples',
      eval_every_n_steps: 'Evaluate every (steps)',
      eval_k_values: 'Evaluation k values',
      freeze_backbone_layers: 'Frozen backbone layers',
      freeze_encoder: 'Freeze encoder',
      freeze_encoder_layers: 'Frozen encoder layers',
      generation_max_new_tokens: 'Generation length (tokens)',
      gradient_accumulation_steps: 'Gradient accumulation steps',
      gradient_checkpointing: 'Gradient checkpointing',
      ignore_outside_in_metrics: "Ignore 'O' in metrics",
      image_size: 'Image size (px)',
      instruction_guard: 'Instruction-following guard',
      instruction_guard_every_n_steps: 'Instruction check interval (steps)',
      instruction_guard_max_drop: 'Allowed instruction drop',
      label_all_subtokens: 'Label all subtokens',
      label_scheme: 'Label scheme',
      label_smoothing: 'Label smoothing',
      language: 'Language',
      learning_rate: 'Learning rate',
      logging_every_n_steps: 'Log every (steps)',
      lora_alpha: 'LoRA alpha',
      lora_dropout: 'LoRA dropout',
      lora_r: 'LoRA rank (r)',
      loss: 'Loss function',
      lr_scheduler: 'Learning-rate schedule',
      margin: 'Margin',
      max_depth: 'Max tree depth',
      max_duration_seconds: 'Max clip duration (s)',
      max_grad_norm: 'Gradient clipping norm',
      max_label_length: 'Max label length',
      max_samples: 'Max samples',
      max_seq_length: 'Max sequence length (tokens)',
      max_steps: 'Max steps',
      max_vram_mb: 'VRAM soft limit (MB)',
      method: 'Method',
      metric_for_best_model: 'Best-model metric',
      min_child_samples: 'Min samples per leaf',
      min_duration_seconds: 'Min clip duration (s)',
      missing_strategy: 'Missing-value strategy',
      mixup_alpha: 'MixUp alpha',
      modules_to_save: 'Modules to save',
      n_estimators: 'Number of trees',
      neftune_noise_alpha: 'NEFTune noise',
      negatives_per_query: 'Negatives per query',
      normalize_embeddings: 'Normalize embeddings',
      num_epochs: 'Epochs',
      num_leaves: 'Number of leaves',
      optim: 'Optimizer',
      packing: 'Pack samples',
      pad_token: 'Pad token',
      padding_side: 'Padding side',
      per_device_batch_size: 'Batch size per device',
      pooling: 'Pooling',
      precompute_ref_log_probs: 'Precompute reference log-probs',
      problem_type: 'Problem type',
      quantization: 'Quantization',
      random_horizontal_flip: 'Random horizontal flip',
      random_resized_crop: 'Random resized crop',
      reg_lambda: 'L2 regularisation (lambda)',
      report_normalized_wer: 'Report normalized WER',
      retention: 'Checkpoint retention',
      sample_every_n_steps: 'Sample every (steps)',
      sample_max_new_tokens: 'Sample length (tokens)',
      sample_prompts: 'Sample prompts',
      sample_temperature: 'Sample temperature',
      save_every_n_steps: 'Save checkpoint every (steps)',
      seed: 'Seed',
      spec_augment: 'SpecAugment',
      subgroup_field: 'Subgroup field',
      subsample: 'Row subsample',
      system_prompt: 'System prompt',
      target_modules: 'Target modules',
      training_backend: 'Training backend',
      target_modules_preset: 'Adapter layers',
      target_sample_rate: 'Target sample rate (Hz)',
      task: 'Task',
      tpr_operating_points: 'TPR operating points',
      train_embeddings: 'Train embeddings',
      train_on_completions_only: 'Train on completions only',
      triplet_margin: 'Triplet margin',
      turkish_normalization: 'Turkish normalization',
      use_feature_cache: 'Feature cache',
      warmup_ratio: 'Warmup ratio',
      weight_decay: 'Weight decay',
    },
    /** Value the server picks when left empty (ConfigForm placeholder). */
    listPlaceholder: 'One value per line',
    listMax: 'at most {{max}} lines',
    autoPlaceholders: {
      lora_dropout: 'Automatic: Unsloth 0, Hugging Face 0.05',
    },
  },
  hyper: {
    instruction_guard: {
      what: 'At every evaluation step it runs the same instruction probe as the session (12 language, format and length instructions, temperature 0) against the current model. The baseline is the base model with the adapter turned off.',
      effect:
        '`measure`: writes the result as the `eval/instruction_pass_rate` metric and a log line. `stop`: stops training when the number of passed probes falls by more than the allowed drop from the baseline; that step’s checkpoint is not saved and the last good checkpoint is restored. Loss-based early stopping cannot see this collapse.',
      note: 'Each measurement takes 12 generations, about 40 s on Apple Silicon with a 1.5B model. The check interval can be set separately; it cannot be turned on when both intervals are 0.',
    },
    instruction_guard_every_n_steps: {
      what: 'How often the instruction probe runs, in steps. 0: the evaluation interval is used.',
      effect:
        'Because it is separate from evaluation, validation loss is not measured; only the 12 probes run. In `stop` mode the adapter weights are kept in memory at every passing check, so the last good state can be restored even with infrequent saves.',
      note: 'In the legal SFT, instruction following collapsed within the first 100 steps; in `stop` mode use a small value such as 50.',
    },
    instruction_guard_max_drop: {
      what: 'In `stop` mode, how many probes may be lost relative to the baseline (out of 12).',
      effect:
        '0: a single loss stops training. Larger values stop later. With a baseline of 5/12 and a drop of 2, training stops once fewer than 3 probes pass.',
    },
    learning_rate: {
      what: 'Step size applied to the optimizer update. For LoRA only the adapter matrices are updated, so the usable range is 1–2 orders of magnitude higher than full fine-tuning.',
      effect:
        'Too high: loss spikes or diverges, and with bf16 you may see NaN. Too low: loss decreases but the adapter underfits and the run wastes GPU hours. Typical LoRA range is 1e-4 to 3e-4; preference optimisation (ORPO/DPO) needs far lower, around 5e-6.',
      note: 'Scales with effective batch size. If you double batch × accumulation, roughly √2 the learning rate rather than leaving it unchanged.',
    },
    per_device_batch_size: {
      what: 'Number of samples per forward/backward pass on one device. This is the single biggest driver of activation memory.',
      effect:
        'Raising it increases VRAM roughly linearly with sequence length and usually improves throughput until the GPU saturates. Lowering it is the first lever against OOM.',
      note: 'On 8 GB this is effectively pinned to 1 for 7B models; use gradient accumulation to reach a usable effective batch.',
    },
    gradient_accumulation_steps: {
      what: 'Number of micro-batches accumulated before one optimizer step. Effective batch = per_device_batch_size × this value.',
      effect:
        'Raising it gives the gradient-noise benefit of a larger batch at nearly constant VRAM, at the cost of proportionally longer wall-clock per optimizer step. Total steps drop by the same factor.',
      note: 'Changes the meaning of every step-based setting: save_every_n_steps, eval_every_n_steps and warmup are counted in optimizer steps, not micro-batches.',
    },
    num_epochs: {
      what: 'Number of passes over the training split.',
      effect:
        'More epochs keep reducing training loss but validation loss turns upward once the adapter starts memorising. On small instruction sets (under ~2k rows) overfitting usually appears in epoch 2–3.',
      note: 'Ignored when max_steps is set.',
    },
    max_steps: {
      what: 'Hard cap on optimizer steps. Overrides num_epochs.',
      effect:
        'Useful for a bounded smoke test or when the dataset is large enough that a full epoch is not affordable. The LR scheduler is built against this number, so changing it changes the decay curve.',
    },
    lr_scheduler: {
      what: 'Shape of the learning-rate decay over training.',
      effect:
        '`cosine` decays smoothly to near zero and is the default for LoRA; `linear` is slightly more aggressive early; `constant` keeps the rate fixed and is mostly useful when resuming or probing. `constant_with_warmup` only ramps up.',
      note: 'With `constant` the final steps still take full-size updates, which tends to leave the adapter noisier at the end.',
    },
    warmup_ratio: {
      what: 'Fraction of total steps spent ramping the learning rate from 0 to its peak.',
      effect:
        'Too little warmup with a high LR destabilises the first updates, especially with 4-bit weights where the quantisation error is already a perturbation. Too much wastes steps at a rate too low to learn.',
      note: '0.03 is a reasonable default for runs of a few hundred steps; short runs (<100 steps) benefit from 0.1.',
    },
    weight_decay: {
      what: 'L2 penalty applied to trainable parameters by the optimizer.',
      effect:
        'On LoRA the trainable set is tiny and already low-rank, so decay has far less regularising effect than in full fine-tuning; values above ~0.1 usually just slow convergence.',
      note: 'Often left at 0 for LoRA. Use lora_dropout or fewer epochs for regularisation instead.',
    },
    max_grad_norm: {
      what: 'Global gradient-norm clipping threshold applied before the optimizer step.',
      effect:
        'Lowering it suppresses loss spikes from outlier batches at the cost of slower progress. Raising it above ~5 effectively disables clipping.',
      note: 'If you see intermittent loss spikes on a noisy dataset, clipping to 0.5 is a cheaper fix than lowering the learning rate.',
    },
    optim: {
      what: 'Optimizer implementation and its state precision.',
      effect:
        '`paged_adamw_8bit` keeps optimizer state in 8-bit and pages it to host RAM under pressure — this is what makes 7B QLoRA fit in 8 GB. `adamw_torch` keeps fp32 state and costs roughly 8 bytes per trainable parameter. `adafactor` drops the second moment to save memory at some convergence cost.',
      note: 'Paged optimizers require CUDA. On Apple Silicon or CPU the platform falls back to `adamw_torch` automatically.',
    },
    seed: {
      what: 'Seed for weight init, data shuffling and dropout masks.',
      effect:
        'Changing it changes the run. Two runs with different seeds on a small dataset can differ by several points of F1 — that spread is information, not noise to hide.',
      note: 'The dataset split has its own seed and is fixed at validation time, so changing this does not change which rows are in train/eval.',
    },
    deterministic: {
      what: 'Forces deterministic CUDA kernels (`torch.use_deterministic_algorithms`).',
      effect:
        'Makes a run reproducible at the cost of throughput (typically 10–30% slower). A kernel without a deterministic implementation does not error; it logs a warning (`warn_only`) and that step may not be exactly reproducible.',
      note: 'Turn it on when you are comparing two configurations and need the difference to be attributable to the change, not to kernel nondeterminism.',
    },
    gradient_checkpointing: {
      what: 'Discards intermediate activations in the forward pass and recomputes them during backward.',
      effect:
        'Cuts activation memory by roughly the square root of layer depth — typically 40–60% less VRAM — in exchange for about 30% longer step time.',
      note: 'Mandatory on 8 GB for anything above ~3B. Turning it off is the fastest way to gain speed when you have headroom.',
    },
    max_seq_length: {
      what: 'Token budget per example. Longer examples are truncated.',
      effect:
        'Attention memory grows with the square of this value; activation memory grows linearly. Halving it is usually a bigger VRAM win than halving batch size.',
      note: 'Check the tokenization preview first: truncating below your data’s actual length silently cuts the answer off and teaches the model to stop early.',
    },
    max_vram_mb: {
      what: 'Soft ceiling used by the preflight estimator, not a hard limit enforced by the driver.',
      effect:
        'Estimates above this produce a `high_vram_pressure` warning; estimates above the device capacity block queueing entirely.',
    },
    quantization: {
      what: 'Precision the base model weights are loaded in. The adapter itself always trains in bf16/fp16 — quantisation applies to the frozen base.',
      effect:
        '`auto` (the default) decides in preflight: `none` (bf16 LoRA) when the model fits in bf16, otherwise `4bit-nf4` (QLoRA). `4bit-nf4` costs ~0.55 bytes/param and is the only way a 7B fits in 8 GB. `8bit` roughly doubles that with slightly better fidelity. `none` (no quantization, bf16 on CUDA) costs 2 bytes/param and is the highest quality but caps you at ~1.5B on 8 GB.',
      note: 'When the model is served (session, merge, GGUF) the adapter is attached to a bf16 base. A QLoRA adapter also learns the 4-bit base’s rounding error, so quality can drop on bf16 (measured: ROUGE-L 1.000 on the 4-bit base, 0.470 on bf16). When memory allows, bf16 LoRA trains at the same precision the model is served with. bitsandbytes formats require CUDA.',
    },
    bnb_4bit_compute_dtype: {
      what: 'Precision used for the matmul after de-quantising 4-bit weights on the fly.',
      effect:
        '`bfloat16` has the same exponent range as fp32 and tolerates the outlier activations common in transformers. `float16` has more mantissa but a narrow range and can overflow to inf in deep stacks.',
      note: 'Use bfloat16 on Ampere and newer. On older cards without bf16 support, float16 plus a lower learning rate is the safer combination.',
    },
    bnb_4bit_use_double_quant: {
      what: 'Quantises the per-block quantisation constants themselves.',
      effect:
        'Saves roughly 0.4 bits per parameter — about 0.3 GB on a 7B model — with quality loss small enough that it is hard to measure.',
      note: 'Essentially free on 8 GB. There is no strong reason to turn it off.',
    },
    bf16: {
      what: 'Runs the training compute in bfloat16 with fp32 master weights.',
      effect:
        'Roughly halves activation memory and speeds up matmuls on tensor cores versus fp32, with no practical loss for LoRA.',
      note: 'Requires Ampere (sm_80) or newer. The platform disables it automatically when CUDA is unavailable.',
    },
    lora_r: {
      what: 'Rank of the low-rank update. Trainable parameters scale linearly with it.',
      effect:
        'r=8–16 is enough for style and format adaptation. Raising to 32–64 helps when teaching genuinely new capability or a new domain vocabulary, at the cost of more memory and a higher tendency to overfit small datasets.',
      note: 'Rank interacts with dataset size more than with model size: a 500-row set rarely justifies r above 16.',
    },
    lora_alpha: {
      what: 'Scaling numerator for the adapter output; the applied scale is alpha / r.',
      effect:
        'Holding alpha/r constant while changing r keeps the effective update magnitude stable. Raising alpha alone amplifies the adapter’s influence, which behaves much like raising the learning rate.',
      note: 'The common convention is alpha = 2×r. The platform rejects alpha < r because that combination scales the update down below its own rank budget.',
    },
    lora_dropout: {
      what: 'Dropout applied to the adapter input during training.',
      effect:
        'The main regulariser available to LoRA. 0.05–0.1 helps on small datasets; above ~0.2 it starts to slow convergence noticeably.',
      note: 'Left empty, it follows the backend that runs the training: 0 on Unsloth (its fast LoRA path is used only with dropout 0), 0.05 on Hugging Face. A value you enter is used as is. Disabled at inference, so it has no effect on exported weights.',
    },
    training_backend: {
      what: 'Which engine loads the base model and builds the LoRA layers: Hugging Face (Transformers + PEFT) or Unsloth.',
      effect:
        'Unsloth uses its own Triton kernels on NVIDIA GPUs and typically trains LoRA/QLoRA faster with less memory. Tokenizer, data processing, checkpoints and the saved adapter are identical, so evaluation and every export work the same. `auto` picks Unsloth when the node has an NVIDIA GPU and the Unsloth image, the quantization is 4-bit or none and the model architecture is supported; otherwise Hugging Face.',
      note: 'Unsloth needs the `-unsloth` images (make build-training-unsloth). Its fast LoRA path is used only with lora_dropout 0; an empty dropout becomes 0 on Unsloth. 8-bit quantization always trains with Hugging Face.',
    },
    target_modules_preset: {
      what: 'Which linear layers receive adapters.',
      effect:
        '`attention` (q,k,v,o) is the lightest and usually enough for style. `attention+mlp` adds the feed-forward projections and is the default — it is where most factual capacity lives. `all-linear` covers everything and costs the most memory.',
      note: 'Going from attention to attention+mlp roughly doubles trainable parameters and is usually the better spend before raising rank.',
    },
    modules_to_save: {
      what: 'Modules trained in full precision alongside the adapters, typically embeddings and the LM head.',
      effect:
        'Needed when the tokenizer gains new tokens or the target domain uses vocabulary the base model tokenises poorly. Costs full-parameter memory for those modules, which on a large vocabulary is substantial.',
      note: 'On 8 GB, adding embed_tokens to a 7B model is usually not affordable.',
    },
    train_on_completions_only: {
      what: 'Masks the prompt tokens out of the loss so only the assistant turn is learned.',
      effect:
        'On instruction tuning this is usually what you want: without it the model also learns to generate the user’s question, which wastes capacity and can make it ramble before answering.',
      note: 'Mutually exclusive with packing — packing concatenates examples and destroys the prompt/completion boundary.',
    },
    packing: {
      what: 'Concatenates short examples into full-length sequences instead of padding each one.',
      effect:
        'Large throughput win on datasets with short rows — the GPU stops spending time on padding. Typically 2–4× faster on instruction data.',
      note: 'Safe for continued pretraining where every token is in the loss. Unsafe with completion-only masking.',
    },
    neftune_noise_alpha: {
      what: 'Magnitude of uniform noise added to embedding vectors during training (NEFTune).',
      effect:
        'Acts as a regulariser that empirically improves instruction-following verbosity and diversity. Values of 5–10 are typical; too high degrades factual accuracy.',
      note: 'Set to 0 to disable. Effects are most visible on small instruction sets.',
    },
    method: {
      what: 'Preference optimisation algorithm.',
      effect:
        '`orpo` needs no reference model and fits 8 GB — it folds the preference term into the SFT loss. `dpo` is the better-studied objective but wants a reference model. `kto` works with binary desirable/undesirable labels rather than pairs.',
      note: 'On 8 GB, ORPO is the only one that comfortably fits for models above ~3B.',
    },
    beta: {
      what: 'In ORPO the weight of the odds-ratio term relative to the SFT loss; in DPO/KTO the temperature on the implicit reward.',
      effect:
        'Higher beta pushes harder away from the rejected response but risks degrading general fluency. Lower beta keeps the model close to its SFT behaviour and changes preferences less.',
      note: '0.1 is the common starting point for both families.',
    },
    precompute_ref_log_probs: {
      what: 'Computes reference log-probabilities in a pass before training and caches them.',
      effect:
        'Removes the second model from the training loop entirely, trading VRAM for one extra dataset pass and disk cache.',
      note: 'Only valid while the reference stays fixed; changing the base model invalidates the cache.',
    },
    train_embeddings: {
      what: 'Also trains embed_tokens and lm_head in full precision.',
      effect:
        'Lets the model adapt its token representations to domain vocabulary. Costs full-parameter memory for two large matrices and increases the risk of catastrophic forgetting.',
      note: 'Worth it when the domain has many terms the base tokenizer splits badly; not worth it for stylistic adaptation.',
    },
    append_eos: {
      what: 'Appends the end-of-sequence token to each document before packing.',
      effect:
        'Without it, packed documents blur into each other and the model never learns where a document ends — generations tend to run on.',
    },
    class_weighting: {
      what: 'Reweights the loss inversely to class frequency.',
      effect:
        '`balanced` raises recall on minority classes at the cost of precision and overall accuracy. On a 99/1 split it is often the difference between a model that never predicts the rare class and one that does.',
      note: 'Changes the operating point, not the ranking quality. If you only care about ranking (PR-AUC), thresholding afterwards is often cleaner.',
    },
    label_smoothing: {
      what: 'Softens hard 0/1 targets: the true class gets (1−ε)+ε/K and every other class ε/K (PyTorch `label_smoothing`, K classes).',
      effect:
        'Reduces overconfidence and usually improves calibration; typically costs a little raw accuracy. Values of 0.05–0.1 are common.',
      note: 'Useful when you will threshold on predicted probability, because it makes those probabilities more honest.',
    },
    label_all_subtokens: {
      what: 'Whether every wordpiece of a word carries the label, or only the first.',
      effect:
        'Labelling only the first subtoken is the standard convention and matches how entity-level metrics are computed. Labelling all of them makes the loss denser but can bias the model toward starting a new entity at every subtoken.',
      note: 'When enabled the platform converts continuation B- tags to I- so the BIO chain stays valid.',
    },
    ignore_outside_in_metrics: {
      what: 'Excludes the `O` label from F1 aggregation.',
      effect:
        'In typical NER data 60–90% of tokens are `O`. Including it inflates F1 to the point where a model that predicts nothing but `O` looks good.',
      note: 'Only affects the `flat` label scheme (token-level F1). With BIO/IOB2, seqeval measures at entity level and `O` is never counted.',
    },
    freeze_encoder_layers: {
      what: 'Number of lowest transformer blocks kept frozen.',
      effect:
        'Lower layers encode general lexical and syntactic features that rarely need to change. Freezing 4–6 layers cuts memory and speeds training with little accuracy cost on small datasets.',
    },
    negatives_per_query: {
      what: 'Cap on how many negative documents per query enter training.',
      effect:
        'More negatives sharpen the decision boundary but skew the loss toward the negative class and slow each epoch. Hard negatives matter far more than many easy ones.',
    },
    loss: {
      what: 'Objective used to fit relevance scores.',
      effect:
        '`binary_cross_entropy` treats each pair independently and is the safest default. `mse` fits graded labels directly. `margin_ranking` optimises the ordering within a batch, which is closer to what nDCG measures.',
    },
    image_size: {
      what: 'Input resolution after resizing. Must match what the backbone was pretrained at, or the position embeddings are interpolated.',
      effect:
        'Compute and activation memory scale with the square of this value. Going 224 → 448 is roughly 4× the cost.',
      note: 'Higher resolution helps only when the discriminative detail is actually small in the frame.',
    },
    augmentation: {
      what: 'Preset intensity for training-time image transforms.',
      effect:
        'Stronger augmentation reduces overfitting on small sets but slows convergence and can destroy the signal if the discriminative feature is colour or exact position.',
      note: 'Applied to the training split only; validation always uses deterministic resize and centre crop so the measurement is stable.',
    },
    mixup_alpha: {
      what: 'Beta-distribution parameter for blending two images and their labels.',
      effect:
        'Acts as a strong regulariser and improves calibration. Typically needs more epochs to converge; 0.2–0.4 is a common range.',
      note: 'Disabled for multi-label problems, where mixing targets is not well defined.',
    },
    cutmix_alpha: {
      what: 'Beta parameter for pasting a rectangular patch of one image onto another.',
      effect:
        'Like mixup but preserves local texture, which usually suits convolutional backbones better. The label weight is recomputed from the actual pasted area.',
    },
    dataloader_workers: {
      what: 'Number of CPU processes decoding and transforming images.',
      effect:
        'With image data the bottleneck is usually the CPU, not the GPU. Too few workers leave the GPU idle; too many contend for memory and can stall on small machines.',
      note: 'A reasonable starting point is the number of physical cores minus one.',
    },
    algorithm: {
      what: 'Model family used for tabular classification.',
      effect:
        '`lightgbm` is fastest and handles categoricals natively. `xgboost` is comparable and handles NaN natively. `random_forest` needs no tuning but is usually a point or two behind. `logistic_regression` is a linear baseline worth having.',
      note: 'None of these use the GPU. The run still waits in the training queue like any other run, but it leaves VRAM free.',
    },
    n_estimators: {
      what: 'Maximum number of boosting rounds (trees).',
      effect:
        'More trees keep reducing training error; validation error flattens then rises. With early stopping enabled this is effectively an upper bound rather than a target.',
    },
    num_leaves: {
      what: 'Maximum leaves per tree in LightGBM — the main capacity knob for leaf-wise growth.',
      effect:
        'Raising it fits finer interactions and overfits faster. The usual guidance is to keep it below 2^max_depth.',
      note: 'Interacts strongly with min_child_samples; raise both together on large datasets.',
    },
    min_child_samples: {
      what: 'Minimum samples required in a leaf.',
      effect:
        'The main anti-overfitting control for tree models. Raising it produces smoother, more general trees; lowering it lets the model carve out tiny regions, which on imbalanced data often means memorising individual minority rows.',
    },
    early_stopping_rounds: {
      what: 'Stops boosting after this many rounds without validation improvement.',
      effect:
        'Removes the need to tune n_estimators precisely. Set to 0 to disable, in which case the full n_estimators is always used.',
      note: 'Requires a validation split; without one the setting has no effect.',
    },
    categorical_encoding: {
      what: 'How string columns are turned into model inputs.',
      effect:
        '`native` lets LightGBM/XGBoost split on categories directly and is usually best. `ordinal` assigns integers, which imposes a false ordering on linear models but is harmless for trees. `one_hot` is correct for linear models but explodes column count on high-cardinality fields.',
      note: 'Logistic regression cannot use `native`; the platform rejects that combination.',
    },
    missing_strategy: {
      what: 'How empty numeric cells are handled.',
      effect:
        '`native` passes NaN through so the tree can learn a dedicated split direction — missingness is often itself informative. `median` and `zero` impute and destroy that signal.',
      note: 'Only LightGBM and XGBoost support `native`; the platform imputes automatically for the others and logs that it did.',
    },
    compute_permutation_importance: {
      what: 'Measures importance by shuffling each feature and observing the score drop.',
      effect:
        'More trustworthy than split-count importance, which is biased toward high-cardinality features. Costs one full evaluation pass per feature per repeat.',
      note: 'Expensive on wide datasets — disable it when you have hundreds of columns.',
    },
    eval_every_n_steps: {
      what: 'Optimizer-step interval between validation passes.',
      effect:
        'Frequent evaluation gives a finer loss curve and catches overfitting earlier, but each pass costs a full forward over the validation split.',
      note: 'Set to 0 to disable evaluation during training entirely.',
    },
    save_every_n_steps: {
      what: 'Optimizer-step interval between checkpoints.',
      effect:
        'Shorter intervals lose less work when a run dies, but each checkpoint costs disk and upload time. Retention policy then deletes all but the best and last N.',
    },
    logging_every_n_steps: {
      what: 'How often loss and throughput are emitted.',
      effect:
        'Affects only the granularity of the live chart and the event volume; it has no effect on training itself.',
    },
    metric_for_best_model: {
      what: 'Metric used to decide which checkpoint is “best”.',
      effect:
        'Determines which checkpoint survives retention and which one a model version is created from. Choosing accuracy on imbalanced data will select a checkpoint that ignores the minority class.',
    },
    problem_type: {
      what: 'Single-label (softmax over classes) versus multi-label (independent sigmoid per class).',
      effect:
        'Changes the loss function and the meaning of the output. Single-label forces the probabilities to sum to one; multi-label lets zero or several classes fire.',
    },
  },
  training: {
    noCompatibleDataset:
      'No ready dataset in this project matches this template. Accepted formats: {{formats}}',
    title: 'Training',
    subtitle: 'Templates are versioned; you only fill in the parameters',
    start: 'Start training',
    newRun: 'New run',
    jobName: 'Run name',
    template: 'Template',
    templates: 'Templates',
    baseModel: 'Base model',
    verifiedOnly: 'Verified models only',
    initFrom: 'Start from a previous version',
    initFromHint:
      'The run starts from that version\u2019s weights (SFT \u2192 DPO). This is NOT a resume: the optimizer is rebuilt and the step counter starts at 0. Leave empty to start from the base model.',
    initFromNone: 'Start from the base model',
    datasetVersion: 'Dataset version',
    modelName: 'Name of the model to produce',
    modelNameHint: 'Leave empty to skip creating a model version.',
    priority: 'Queue priority',
    priorityHint: '1–1000; a smaller value is more urgent. Default 100.',
    priorityInvalid: 'Enter a whole number between 1 and 1000.',
    config: 'Configuration',
    notStarted: 'This job has not started; there is no run data yet.',
    report: 'Report',
    reportTitle: 'Run report',
    reportHint:
      'Gathers what is spread over five tabs into one piece and writes the warnings derived from the numbers. It produces no new number; an unmeasured field says "not measured".',
    reportDownload: 'Download Markdown',
    resources: 'Resource usage',
    totalTokens: 'Total tokens',
    totalTokensHint: 'Estimate derived from average speed',
    totalFlops: 'Total FLOPs',
    gpuHours: 'GPU-hours',
    energy: 'Energy',
    energyNotMeasured: 'Not measured',
    energyPowerNotReported:
      'The hardware reports no power reading (Apple MPS and some NVIDIA cards without a power counter).',
    energyRunInProgress: 'The run is still going; total energy is computed when it ends.',
    energyTelemetryExceedsRun:
      'Power telemetry extends past the run; the run’s share cannot be separated, so no total is claimed.',
    energyPartialCoverage:
      'Telemetry covers only {{percent}}% of the run; no total energy is claimed.',
    energyNoWindow: 'No uninterrupted measurement window.',
    carbon: 'Carbon',
    carbonHint: '{{region}} grid, {{intensity}} g/kWh ({{year}} annual average)',
    advanced: 'Advanced settings',
    preflight: 'Preflight check',
    preflightOk: 'Checks passed. The run can be queued.',
    preflightBlocked: 'Cannot be queued',
    estimatedVram: 'Estimated VRAM',
    hostRamEstimate: 'Estimated host RAM (Unsloth): {{value}}',
    hostRamEstimateHint:
      'Unsloth keeps layer boundaries in host RAM instead of the GPU; with long contexts host RAM is the limit.',
    capacity: 'Capacity',
    vramBreakdown: 'VRAM breakdown',
    vramZone: { green: 'Safe', yellow: 'Tight', red: 'Over capacity' },
    vramMethod: { analytic: 'analytic estimate', calibrated: 'calibrated by measurement' },
    suggestions: 'Suggestions',
    applySuggestion: 'Apply',
    estimatedSteps: 'Estimated steps',
    tokenization: {
      title: 'Tokenization and label-mask preview',
      description:
        'Before training starts, check the applied chat template, the tokens, and which parts enter the loss.',
      generate: 'Generate preview',
      regenerate: 'Regenerate',
      approve: 'Approve preview',
      approved: 'Preview approved',
      approveRequired: 'This template requires an approved preview before training can start.',
      renderedText: 'Rendered template',
      tokens: 'Tokens',
      inLoss: 'In loss',
      notInLoss: 'Masked (outside loss)',
      special: 'Special token',
      tokenCount: 'Token count',
      lossTokens: 'Loss tokens',
      lossRatio: 'Loss ratio',
      truncated: 'Will be truncated',
      padToken: 'pad_token',
      eosToken: 'eos_token',
      bosToken: 'bos_token',
      paddingSide: 'padding_side',
      lengthDistribution: 'Token length distribution',
      overLimit: 'Over max_seq_length',
      noLossRows:
        '{{rows}} of {{sampled}} inspected rows ({{percent}}%) have their whole answer cut at {{max}} tokens: the prompt fills the limit and no token is left to learn. These rows are dropped from training.',
      noLossBlocked:
        'More than half of the rows cannot be learned; training cannot start with this setting. Raise the max sequence length or drop the field that makes the prompt long (e.g. input) from the dataset mapping.',
      sample: 'Sample {{index}}',
      // The server's preview warnings (app/services/tokenization.py); the numbers
      // are filled from the preview's own fields.
      warnings: {
        preference_pair_preview:
          'Shown sequence: prompt + chosen answer. The rejected answer ({{rejected_tokens}} tokens) is tokenized separately with the same prompt mask. The prompt is always masked.',
        missing_rejected:
          'The “rejected” field of this row is empty; the preference pair is incomplete.',
        pad_token_defaulted:
          'The tokenizer has no pad_token; eos_token ({{eos}}) will be used for padding.',
        empty_content:
          'No text could be extracted from this row; the message content is empty. The dataset’s field names may not match the selected format.',
        no_loss_tokens:
          'No token of this sample enters the loss. max_seq_length may be too short or the template may not match.',
        sample_truncated:
          'The sample is {{tokens}} tokens; everything after max_seq_length ({{max}}) will be cut.',
        all_tokens_in_loss:
          'Continued pre-training has no chat template: ALL tokens enter the loss and no masking is applied.',
        packing_enabled:
          '`packing` is on: during training, documents are joined and split into {{max}}-token blocks. The lengths below are PER DOCUMENT, not per block, so the truncation warnings may not apply.',
        empty_content_samples:
          '{{empty}} of the {{shown}} shown samples have no text. The dataset format may not match the fields the template expects.',
        uniform_token_length:
          'Every sample has the same length ({{tokens}} tokens). Natural text does not look like this; the content may not be coming through.',
        many_truncated_samples:
          '{{percent}} of the samples exceed max_seq_length ({{max}}) and will be truncated.',
      },
    },
    paramHelp: {
      toggle: 'what this does',
      effect: 'Effect',
    },
    runPreview: {
      title: 'What actually runs',
      description:
        'The JSON below is what the training container receives. It is produced by the same server code as a real run — not an example.',
      empty: 'Pick a template to see the configuration.',
      container: 'Container',
      environment: 'Environment',
      image: 'Image',
      entrypoint: 'Entrypoint',
      queue: 'Queue',
      user: 'Runs as',
      mounts: 'Mounts',
      exitCodes: 'Exit codes',
      secretsHidden:
        'Secret values are never shown. Only the variable name and where it comes from appear here.',
      hidden: 'hidden',
    },
    vramParts: {
      model_weights_mb: 'Weights',
      activations_mb: 'Activations',
      optimizer_state_mb: 'Optimizer',
      gradients_mb: 'Gradients',
      lora_params_mb: 'LoRA',
      overhead_mb: 'Overhead',
    },
    submit: 'Queue run',
    queued: 'Training queued.',
    queuePosition: 'Queue position',
    statuses: {
      queued: 'Queued',
      preparing: 'Preparing',
      running: 'Running',
      completed: 'Completed',
      failed: 'Failed',
      cancelled: 'Cancelled',
      orphaned: 'Disconnected',
    },
    stages: {
      queued: 'Queued',
      waiting_for_memory: 'Waiting for memory',
      loading_model: 'Loading model',
      tokenizing: 'Tokenizing',
      preprocessing: 'Preprocessing',
      training: 'Training',
      evaluating: 'Evaluating',
      saving: 'Saving',
      done: 'Done',
    },
    errorCodes: {
      oom: 'Out of GPU memory (OOM)',
      host_oom: 'Out of host RAM (OOMKilled)',
      data_error: 'Data error',
      non_finite_loss: 'Loss is NaN (training broke)',
      runtime: 'Runtime error',
      validation: 'Validation error',
      cancelled: 'Cancelled',
      orphaned: 'Lost the worker connection',
      infrastructure: 'Infrastructure error',
      post_processing: 'Post-training step failed',
      disk_full: 'Disk full (stopped during the run)',
    },
    progress: 'Progress',
    step: 'Step',
    epoch: 'Epoch',
    eta: 'Estimated time left',
    throughput: 'Throughput',
    tokensPerSec: 'tok/s',
    samplesPerSec: 'samples/s',
    audioSecondsPerSec: 'audio-s/s',
    metrics: 'Metrics',
    loss: 'Loss',
    learningRate: 'Learning rate',
    logs: 'Logs',
    logLevel: 'Level',
    logSearch: 'Search in logs',
    autoScroll: 'Auto-scroll',
    events: 'Timeline',
    checkpoints: 'Checkpoints',
    checkpointStep: 'Step',
    checkpointBest: 'Best',
    checkpointProtected: 'Protected',
    protect: 'Protect',
    unprotect: 'Remove protection',
    deleteCheckpoint: 'Delete checkpoint',
    deleteCheckpointWarning: 'Type "step-{{step}}" to delete it.',
    checkpointDeleteConsequence:
      'The weights are permanently removed from object storage; the run can no longer resume from this step and no version can be created from it.',
    checkpointDeleteProtectedHint:
      'This checkpoint is protected: the server will refuse to delete it. Remove the protection first.',
    checkpointDeleteBestHint:
      'This is the run’s best checkpoint: version creation and evaluation from this run use it. You can still delete it on purpose (for example after archiving its version); afterwards no new version can be created from this run.',
    checkpointDeleteBestForce: 'Delete anyway',
    checkpointDeleteInUse:
      'This checkpoint holds the weights of these model versions: {{versions}}. Deleting it would leave them impossible to evaluate or export.',
    checkpointDeleted: 'step-{{step}} deleted',
    checkpointDeleteRefused: 'step-{{step}} was not deleted',
    checkpointProtectedToast: 'step-{{step}} is now protected',
    checkpointUnprotectedToast: 'step-{{step}} is no longer protected',
    checkpointProtectFailed: 'Could not change the protection of step-{{step}}',
    cancel: 'Cancel run',
    cancelWarning:
      'A cancel request will be sent. The container finishes the current step, writes a checkpoint and exits cleanly.',
    cancelReason: 'Reason for cancelling',
    cancelled: 'Cancel request sent.',
    deleteRun: 'Delete training',
    deleteRunWarning:
      'The training is deleted permanently: its runs, metrics, logs, checkpoints and stored files. The dataset is kept. A training that produced a model version or whose checkpoints were evaluated cannot be deleted.',
    runDeleted: 'Training deleted.',
    resume: 'Resume from checkpoint',
    resumeFrom: 'Checkpoint to resume from',
    resumed: 'Resumed run queued.',
    resumeSuggestion:
      'This run lost its worker connection. You can resume from the last checkpoint.',
    autoDownscaled: 'Auto-downscale applied',
    autoDownscaledHint: 'After the OOM the configuration was reduced and requeued once.',
    instructionGuard: {
      droppedTitle: 'Instruction following fell below the baseline',
      stoppedTitle: 'The instruction-following guard stopped training',
      body: 'Step {{step}}: {{latest}}/{{total}} probes passed; base model {{baseline}}/{{total}}, threshold {{floor}}.',
      restored:
        'This step’s checkpoint was not saved; the last state that passed the guard (step {{step}}) was restored and that step’s checkpoint is used.',
      noGoodCheckpoint:
        'No checkpoint passed the guard; this step was saved so a model remains. Use it knowing it does not follow instructions.',
      advice:
        'The model is forgetting language and format instructions. Try fewer epochs, a mix containing the instructions to keep, or the guard’s `stop` mode.',
      guide: 'How to prevent it',
    },
    overfit: {
      title: 'Sign of overfitting',
      body: 'Validation loss has not improved for {{count}} evaluations in a row since its best value ({{best}}, step {{bestStep}}); it is now {{latest}} (step {{latestStep}}). Over the same span training loss fell {{trainBefore}} → {{trainNow}}. The model may be memorising its training examples: it improves on questions it has seen, not on new ones.',
      advice:
        'Create the version from the checkpoint around step {{bestStep}}. In the next run use fewer epochs or turn on early stopping.',
      earlyStopOn:
        'Early stopping is on: the run stops by itself once patience runs out and the best model is loaded.',
      guide: 'Guide: overfitting',
    },
    samples: 'Generation samples',
    samplesEmpty: 'This run produced no generation samples.',
    samplePrompt: 'Prompt',
    sampleOutput: 'Output',
    repro: 'Reproduction bundle',
    reproDownload: 'Download bundle',
    reproHint: 'Git commit, library versions, config, seed, data hashes and measurements.',
    compare: 'Compare',
    compareTitle: 'Experiment comparison',
    compareHint: 'You can select up to 5 runs.',
    compareSelect: 'Add to comparison',
    compareParams: 'Parameter differences',
    compareMetrics: 'Metric curves',
    compareSamples: 'Generation samples',
    compareDifferent: 'Different',
    compareSame: 'Same',
    differentSplitWarning:
      'The selected runs use different datasets or splits; their metrics are not directly comparable.',
    emptyTitle: 'No runs yet',
    emptyBody: 'Pick a dataset and a base model to start your first run.',
    peakVram: 'Peak VRAM',
    peakMemory: 'Peak memory',
    currentMemory: 'now {{value}}',
    peakMemoryKinds: {
      process_rss: 'Process RSS (Apple Silicon; not VRAM)',
      process_unified: 'Reported by the training process (allocator + RSS, unified memory)',
      process_allocator: 'Reported by the training process (torch allocator)',
      unified_device_delta: 'Increase in system memory (unified memory; includes other jobs)',
      gpu_memory: 'VRAM increase over pre-run usage (NVML)',
      gpu_memory_total: 'Total VRAM use (NVML; pre-run usage not measured)',
      unknown: 'Measurement source unknown',
    },
    peakHostRam: 'Peak host RAM: {{value}}',
    avgUtilization: 'Average GPU utilization',
    duration: 'Duration',
    seed: 'Seed',
    mlflowRun: 'MLflow run',
    hostRam: 'System RAM',
    vramTimeSeries: 'VRAM usage over time',
  },

  registry: {
    title: 'Registry',
    subtitle: 'Model versions across the project and their promotion status',
    filterStatus: 'Status',
    includeMock: 'Show DEMO versions',
    promotedOnly: 'Promoted only',
    noPromoted: 'No promoted model version in this project.',
    emptyTitle: 'The registry is empty',
    emptyBody: 'Create a model version from a completed run.',
    goldGate: 'Gold-set gate',
  },

  models: {
    archive: {
      action: 'Archive',
      title: 'Archive {{name}}?',
      description:
        'An archived version stays in the lists marked as archived and is not offered for evaluation, promotion or sessions. Weights and measurements are not deleted; you can return the version to draft at any time.',
      confirm: 'Archive',
      promotedWarning:
        'This version is the promoted (live) version. If you archive it, the model has no promoted version.',
      done: 'Version archived',
      restore: 'Unarchive',
      restored: 'Version returned to draft',
    },
    delete: {
      action: 'Delete',
      title: 'Delete {{name}}?',
      description:
        'The version record and its model card are deleted permanently; this cannot be undone. The weights stay: they belong to the training’s checkpoint and go when the training is deleted, which is possible once it has no versions. A promoted, exported or evaluated version, and one that trainings, a RAG index or an approval request still use, is kept. A deleted version’s number is not given out again.',
      done: 'Version deleted',
    },
    title: 'Models',
    subtitle: 'Your fine-tuned models and their versions',
    create: 'Create model',
    name: 'Model name',
    baseModel: 'Base model',
    taskType: 'Task type',
    versions: 'Versions',
    version: 'Version',
    createVersion: 'Create version',
    sourceRun: 'Source run',
    sourceCheckpoint: 'Source checkpoint',
    statuses: {
      draft: 'Draft',
      validated: 'Validated',
      promoted: 'Promoted',
      archived: 'Archived',
    },
    changeStatus: 'Change status',
    promote: 'Promote',
    promoteGate: 'Promotion gate',
    promoteAllowed: 'Can be promoted',
    promoteBlocked: 'Promotion blocked',
    overrideReason: 'Override justification',
    overrideHint: 'The justification is written to the audit log.',
    overrideRequired: 'You must write a justification to continue.',
    metrics: 'Metrics',
    lineage: 'Lineage',
    card: 'Model card',
    files: 'Files',
    filePath: 'Path',
    fileSize: 'Size',
    fileHash: 'SHA256',
    downloadCommand: 'Download command',
    largeFileWarning: 'This file is over 2 GB; the download may take a while.',
    licenseMissing: 'The base model has no license information.',
    license: 'License',
    emptyTitle: 'No models yet',
    emptyBody: 'Create a model version from a completed run.',
    mockCannotPromote: 'DEMO versions cannot be promoted.',
    versionCount_one: '{{count}} version',
    versionCount_other: '{{count}} versions',
    showAllVersions: 'All versions ({{count}})',
    hideAllVersions: 'Latest version only',
    promoteNeedsReason: 'Can be promoted with a written reason',
    gateGaps: {
      datasheet: 'Unanswered questions in the dataset datasheet',
      declarations: 'Unanswered questions in the model declarations',
      datasheetQuestions: {
        purpose: 'Purpose',
        creators: 'Creators',
        instances: 'What an instance represents',
        sampling: 'Sampling',
        sensitive_content: 'Personal or sensitive content',
        known_gaps: 'Known gaps',
        collection_process: 'Collection process',
        consent: 'Consent or legal basis',
        collection_period: 'Collection period',
        cleaning: 'Cleaning and filtering steps',
        labeling: 'How the labels were produced',
        intended_uses: 'Suitable uses',
        unsuitable_uses: 'Unsuitable uses',
        maintainer: 'Maintainer',
      },
      declarationQuestions: {
        intended_use: 'Intended use',
        acceptable_use_policy: 'Acceptable use policy',
        known_limitations: 'Known limitations',
        contact: 'Contact',
      },
      items: {
        base_model_license: 'The base model has no recorded license',
        base_model_param_count: 'The base model has no recorded parameter count',
        dataset_license: 'The dataset has no recorded license',
        dataset_leakage_scan: 'No train/eval leakage scan has been run on the dataset',
        training_data: 'No record of the training data',
        training_job: 'No source training job',
        run_duration_seconds: 'The training duration was not recorded',
        run_energy: 'The training energy use was not measured',
        evaluation_evidence_complete: 'No evaluation with complete evidence lines',
      },
      unknown: 'Missing item ({{code}})',
      open: {
        datasheet: 'Fill in the datasheet',
        declarations: 'Fill in the declarations',
        dataset: 'Open dataset',
        run: 'Open run report',
        evaluate: 'Evaluate',
      },
    },
  },

  exports: {
    title: 'Exports',
    subtitle: 'There is no production serving; models are exported and downloaded',
    create: 'Start export',
    target: 'Target',
    targets: {
      'adapter-only': 'Adapter only',
      'merged-safetensors': 'Merged safetensors',
      gguf: 'GGUF (llama.cpp)',
      'vllm-ready': 'vLLM-ready',
      'ollama-modelfile': 'Ollama Modelfile',
      'huggingface-hub': 'Hugging Face Hub',
      'bundle-zip': 'Packaged archive (zip)',
    },
    targetDescriptions: {
      'adapter-only': 'LoRA weights, adapter_config.json and README.',
      'merged-safetensors':
        'Model merged with merge_and_unload(); tokenizer, config.json and generation_config.json included.',
      gguf: 'convert_hf_to_gguf.py and quantize. Each quantization is a separate output.',
      'vllm-ready': 'Merged Hugging Face format plus a vLLM loadability check.',
      'ollama-modelfile': 'Modelfile produced together with GGUF (depends on the GGUF target).',
      'bundle-zip':
        'Weights, model card, metrics and a sha256 list in a single zip. Needs no adapter, causal LM or GPU: works for every template’s output.',
    },
    publish: {
      confirmPrivate:
        'Will upload PRIVATELY to {{repo}}. Weights and the model card leave your machine.',
      confirmPublic: 'Will upload PUBLICLY to {{repo}}. This cannot be undone.',
      title: 'Publish to Hugging Face Hub',
      description:
        'Uploads the weights and the model card to a Hub repository. This is the only export that leaves your machine.',
      repoId: 'Repository',
      repoIdHint: 'In the form username/model-name. It is created if it does not exist.',
      repoIdInvalid: 'Use the form username/model-name.',
      source: 'What to upload',
      sourceHint: 'Only formats you have already exported can be published.',
      sources: {
        adapter: 'LoRA adapter (from the checkpoint)',
        merged: 'Merged full model',
        gguf: 'GGUF files',
      },
      visibility: 'Visibility',
      private: 'Private',
      public: 'Public',
      publicWarningTitle: 'This cannot be undone',
      publicWarning:
        'Anyone will be able to download these weights. Deleting the repository later does not recall copies that were already fetched, cached or indexed.',
      commitMessage: 'Commit message',
      createPr: 'Open a pull request instead of committing',
      createPrHint: 'Useful when you do not own the repository or want a review first.',
      included: 'What gets uploaded',
      includedWeights: 'The selected weights',
      includedCard: 'README.md — the generated model card',
      includedLicense: 'The base model license and its terms',
      blocked: 'Cannot publish',
      ready: 'Ready to publish',
      submit: 'Publish privately',
      submitPublic: 'Publish publicly',
      queued: 'Publishing queued.',
      openRepo: 'Open on Hugging Face',
    },
    quantizations: 'Quantization options',
    statuses: {
      queued: 'Queued',
      preparing: 'Preparing',
      running: 'Running',
      completed: 'Completed',
      failed: 'Failed',
      cancelled: 'Cancelled',
    },
    requiresGpu: 'Uses the GPU queue',
    unavailableHere: 'not available here',
    toolVersions: 'Tools used',
    artifacts: 'Artifacts',
    logTail: 'Recent logs',
    started: 'Export queued.',
    cancelled: 'Cancel request sent.',
    emptyTitle: 'No exports yet',
    emptyBody: 'Pick a model version and start an export.',
    duration: 'Duration',
    baseLicense: 'Base model license',
    detailOf: 'Export details',
    copyLink: 'Copy link',
    linkCopied: 'Link copied',
    closeDetail: 'Close details',
    source: 'Source',
    sourceBaseModel: 'Base model (untrained)',
    publishGguf: {
      button: 'Publish to Hugging Face',
      description:
        'Uploads the GGUF series, the license files, the imatrix, the quality report, the model card and SHA256SUMS to a Hub repository.',
      repoHint:
        'In the form username/model-name, for example username/{{example}}. It is created if it does not exist.',
      gated: 'Access gate (gated)',
      gatedHint:
        'People accept the terms in the model card before downloading. Some licenses require passing their restrictions on in a binding way.',
      card: 'Model card (README.md)',
      cardHint:
        'The draft covers the file table, the measurement and usage. Complete the notices and naming rules the license requires and remove the “Before publishing” note.',
      redraft: 'Redraft with this repository name',
      streamed:
        'The server downloads, uploads and deletes the files one at a time, so a series of tens of GB does not need room for a second copy.',
      append: 'Add to the existing repository (a series in parts)',
      appendHint:
        'Adds this part’s files to what the repository already holds. The checksum list and the quality report are merged, and a part measured on other text is refused. Redraft the card so it lists every file in the repository.',
    },
    baseGguf: {
      button: 'GGUF from a base model',
      title: 'Convert a base model to GGUF',
      description:
        'Converts a language model from the catalog to a GGUF series without training. Each type is saved as its own file, optionally with an importance matrix (imatrix) and a quality measurement.',
      noProject: 'Choose a project in the top bar first: the job and the datasets belong to it.',
      model: 'Base model',
      outtype: 'Intermediate type',
      outtypeHint: 'The model’s own precision; most open models are published in BF16.',
      prefix: 'File name prefix',
      prefixHint: 'Empty uses the repository name. Files: <prefix>-Q4_K_M.gguf',
      types: 'Types',
      presets: { recommended: 'Recommended', full: 'Full series' },
      needsImatrix:
        '{{types}} cannot be made without an importance matrix: turn on the calibration dataset below or remove these types.',
      dataset: 'Dataset',
      version: 'Version (ready)',
      field: 'Text field',
      split: 'Split',
      allSplits: 'All',
      chunks: 'Chunks',
      chunksHint: 'Each chunk is “context” tokens long.',
      context: 'Context (tokens)',
      imatrix: {
        enable: 'Compute an importance matrix (imatrix)',
        hint: 'Calibration text improves the low-bit types; IQ1/IQ2 cannot be made without it. Computed on Q8_0.',
      },
      evaluation: {
        enable: 'Measure quality (KLD, perplexity)',
        hint: 'Every type is measured on this text against the reference file. Choose a text different from the calibration text.',
      },
      sameText:
        'Calibration and evaluation use the same text, so the measurement is optimistic. Choose another dataset or split.',
      compare: {
        title: 'Compare with other GGUF files',
        hint: 'Optional, at most {{max}}, one per line: owner/repository/path/in/repository.gguf or the file’s Hugging Face address. Each file is downloaded, measured against this reference on the same evaluation text and deleted; it is not published.',
        invalid: 'Not a GGUF file in a repository: {{lines}}',
        tooMany: 'Compare at most {{max}} files.',
      },
      series: {
        keep: 'Keep the conversion for the next part',
        keepHint:
          'For a model whose whole series does not fit on the disk at once: make one or two types per export. The converted reference, the importance matrix and the reference measurement stay in the model cache, and the next export of this model only makes its own types.',
        release: 'Last part: delete the kept files when it is done',
      },
      start_one: 'Start {{count}} type',
      start_other: 'Start {{count}} types',
      started: 'GGUF conversion queued.',
    },
    quality: {
      title: 'Quality measurement',
      evaluation:
        'Reference {{reference}} (PPL {{ppl}}); {{chunks}} chunks × {{tokens}} tokens, {{rows}} rows, text digest {{hash}}.',
      imatrix:
        'imatrix: {{chunks}} chunks × {{tokens}} tokens, {{rows}} rows, on {{on}}; text digest {{hash}}.',
      notMeasured: 'No quality measurement was requested; the table shows sizes only.',
      type: 'Type',
      kldMean: 'KLD (mean)',
      kldP99: 'KLD 99%',
      sameTop: 'Same token',
      ppl: 'PPL',
      compared: 'Other GGUF files on the same text',
      comparedHint:
        'Measured against this reference on the same evaluation text and deleted; they are not published.',
      file: 'File',
      pplRatio: 'PPL / reference',
      referenceGap:
        'On this text the saved reference gives a perplexity of {{stored}} instead of {{ppl}} ({{gap}} %). The model often gave the actual next token a very low probability, which llama.cpp stores at a floor. KLD and the same-token rate describe text the model finds unlikely: compare them only with files measured on the same text. The PPL ratio uses the reference pass.',
    },
  },

  demo: {
    badge: {
      title: 'Demo:',
      body: 'a recording of Akort with sample data. Nothing runs here.',
    },
    tour: {
      label: 'Guided tour',
      start: 'Take the tour',
      progress: 'Step {{step}} of {{total}}',
      readGuide: 'Read more in the guide',
      install: 'Install Akort',
      close: 'Close',
      back: 'Back',
      next: 'Next',
      done: 'Finish',
      dashboard: {
        title: 'Your platform at a glance',
        body: 'The dashboard shows the projects, the jobs that run or wait, and what the machine has free right now. These screens were recorded from Akort with sample data; a button that would start work only tells you what it does.',
      },
      datasets: {
        title: 'Datasets',
        body: 'Upload a file or import one from Hugging Face or Kaggle. Akort validates every version, splits it into training, validation and test sets, and warns when a test row also appears in training.',
      },
      hardware: {
        title: 'Will it fit?',
        body: 'Akort measures the machine it runs on and estimates the memory of a job before it starts. When it cannot measure, as in this recording, it says so and shows what it assumes. Pick one of the hardware profiles to ask the same question for another machine.',
      },
      training: {
        title: 'Start a training run',
        body: 'Pick a template, a dataset version and a base model, and fill in the form. The memory preflight checks the form against the machine and says what to change when the job would not fit.',
      },
      run: {
        title: 'A finished run',
        body: 'The loss curves, the checkpoints and the report of a run come from the job itself. Every run keeps its dataset version, configuration and environment, so it can be reproduced.',
      },
      evaluation: {
        title: 'Measure the model',
        body: 'An evaluation scores a model on a gold set with confidence intervals and compares it with a baseline. Here two real runs of the same log classifier are measured on the same gold set: after 3 epochs it gets 71% of the 51 test logs right, after 10 epochs all of them.',
      },
      registry: {
        title: 'Versions and approvals',
        body: "Trained models become versions with stages, model cards and lineage. Moving a version to production can require a measured gate and a second person's approval.",
      },
      gguf: {
        title: 'GGUF with measured quality',
        body: 'An export converts a model to GGUF and measures every file against the original weights: how far its next-token probabilities drift (KLD) and how often it picks the same token. The Muse Glimmer 1.5 30B export here is a real one, measured next to two other releases of the same model.',
      },
      inference: {
        title: 'Try a model',
        body: 'A test session serves a model with vLLM or llama.cpp behind an OpenAI-compatible endpoint, for chat, capacity measurements and evaluations against the session.',
      },
      guide: {
        title: 'The guide',
        body: 'Every screen has a chapter in the built-in guide, in English and Turkish. To run all of this on your own hardware, install Akort: one command pulls the prebuilt images.',
      },
    },
  },

  questionnaire: {
    required: 'required',
    unanswered: 'unanswered',
    annexHint: 'This answer feeds an Annex XI item in the dossier.',
    notApplicable: 'Not applicable (state why)',
    notApplicableReason: 'Why does it not apply? "Not applicable" without a reason is refused.',
    answerPlaceholder: 'Your answer...',
    saved: 'Saved',
    saveFailed: 'Could not save',
  },
  datasheet: {
    tab: 'Datasheet',
    measured: 'Measured',
    measuredHint: 'Recorded by the platform; not editable.',
    declared: 'Declared',
    incomplete: 'Datasheet incomplete',
    incompleteHint:
      '{{count}} required questions unanswered. Dossiers of models trained on this data cannot be completed.',
    notDeclared: 'not declared',
    notScanned: 'not scanned',
    notMeasured: 'not measured',
    notLabeledHere: 'not labeled on the platform',
    golden: 'golden accuracy',
    fact: {
      source: 'Provenance',
      rows: 'Rows',
      license: 'License',
      leakage: 'Leakage pairs',
      balance: 'Minority class ratio',
      labeling: 'Labeling',
    },
  },
  dossier: {
    tab: 'Dossier',
    title: 'Technical file (Annex XI)',
    complete: 'Dossier complete',
    completeHint: 'Every in-scope item has evidence.',
    incomplete: 'Dossier incomplete',
    incompleteHint:
      'Missing items: {{items}}. Promotion and publishing are blocked until they are completed.',
    download: 'Download Markdown',
    downloadFailed: 'Could not download the dossier',
    gaps: 'Missing',
    nist: 'NIST AI RMF mapping',
    nistHint: 'Only subcategories that can be verified against the source.',
    subcategory: 'Subcategory',
    topic: 'Topic',
    items: 'Items',
    state: 'Status',
    declarations: 'Model declarations',
    promotion: 'Promotion record',
    notPromoted: 'Not promoted yet.',
    gateTitle: 'Dossier incomplete',
    gateHint: 'Until these items are completed, promotion is only possible with a written reason:',
    markdown: {
      heading: 'Technical file - {{model}} v{{version}}',
      generated: 'Generated: {{at}} · Schema: `{{schema}}` · Status: {{status}}',
      summary: 'Summary',
      annexItems: 'Annex XI items',
      reason: 'reason',
    },
    status: {
      measured: 'measured',
      declared: 'declared',
      derived: 'derived',
      missing: 'missing',
      out_of_scope: 'out of scope',
    },
  },
  compare: {
    title: 'Is the difference real?',
    hint: 'Each metric is judged against the baseline run on the same samples. A winner is named only when the 95% interval of the per-sample (paired) difference excludes zero; for metrics without per-sample scores (ROUGE-L, WER, AUC…), only when the confidence intervals do not overlap.',
    pairedDifference: 'Δ {{difference}} [{{low}} – {{high}}]',
    pairedHint:
      'Interval of the per-sample difference over the same {{count}} samples (95%, paired bootstrap).',
    pairedUnavailable: {
      unsupported_metric:
        'This metric has no per-sample score here; the verdict comes from whether the confidence intervals overlap.',
      no_sample_ids:
        'The prediction rows carry no sample id, so the two runs could not be matched; the verdict comes from whether the intervals overlap.',
      different_samples:
        'The two runs were not measured on the same samples; the verdict comes from whether the intervals overlap.',
      missing_values:
        'Some samples have no value for this metric (for example an unreadable judge answer); the verdict comes from whether the intervals overlap.',
      predictions_unavailable:
        'A prediction file could not be read; the verdict comes from whether the intervals overlap.',
    },
    sameSplit: 'same split',
    differentSplit: 'different split',
    noCommonSuite: 'no common suite version',
    notEvaluated: 'Not evaluated yet: {{names}}',
    noMetrics: 'No evidence lines to compare. Evaluate the runs on the same suite.',
    baseline: 'baseline',
    makeBaseline: 'Make baseline',
    intervals: '95% intervals',
    noInterval: 'no interval',
    trainingMetricsHint:
      'Measured during training; these carry NO confidence interval and no verdict is given on their difference.',
    verdict: {
      baseline: 'baseline',
      better: 'better',
      worse: 'worse',
      indistinguishable: 'indistinguishable',
      not_comparable: 'not comparable',
      no_interval: 'no interval',
    },
  },
  views: {
    title: 'Views',
    save: 'Save view',
    saved: 'View saved',
    saveFailed: 'Could not save the view',
    delete: 'Delete view',
    deleteFailed: 'Could not delete the view',
    name: 'View name',
    namePlaceholder: 'e.g. failed SFT',
  },
  runDetail: {
    stoppedEarly:
      'Stopped early by early stopping (patience {{patience}}); the planned steps were not needed.',
    savedModelStep:
      'Saved model: best checkpoint (step {{step}}); the chart shows every step’s own measurement.',
    summary: 'Summary',
    more: 'Details',
    vram: 'VRAM estimate',
    onTarget: 'on target',
    offTarget: 'off target',
    energy: 'Energy',
    notMeasured: 'not measured',
  },
  evidence: {
    tab: 'Evidence',
    reproducibility: 'Reproducibility',
    verdict: {
      reproducible: 'Reproducible',
      best_effort: 'Best effort',
      not_reproducible: 'Not reproducible',
    },
    noEnvironment: 'This run finished before the environment fingerprint was added.',
    image: 'Image',
    tagOnly: 'tag only, no immutable identity',
    accelerator: 'Accelerator',
    mismatch: 'mismatch',
    commit: 'Commit',
    dirty: 'dirty tree',
    imageCommit: 'Training image commit',
    modelRef: 'Base model',
    unknown: 'unknown',
    preflightCalibration: 'Preflight calibration',
    estimated: 'Estimated',
    measuredPeak: 'Measured peak',
    deviation: 'Deviation',
    zoneShifted: 'Zone shifted: {{predicted}} predicted, {{measured}} measured.',
    hostRam: 'Host RAM (job container)',
    hostRamValues: 'estimate {{estimated}} · measured peak {{measured}}',
    hostRamDeviation: 'deviation {{deviation}}',
    libraryVersions: 'Library versions',
    condition: {
      quantization: 'Quantization',
      optim: 'Optimizer',
      gradient_checkpointing: 'Gradient checkpointing',
      seq_len: 'Sequence length',
      batch_size: 'Batch',
    },
    level: '{{level}}%',
    unit: {
      ornek: 'samples',
      sozce: 'utterances',
      sorgu: 'queries',
      puanlanan_ornek: 'scored samples',
    },
    ci: 'CI',
    denominator: 'Denominator',
    method: 'Method',
    suiteVersion: 'Suite version',
    suiteVersionHint:
      'Computed from the suite configuration. Two results are directly comparable only at the same version.',
    splitHash: 'Split hash',
    rowCount: 'Dataset rows',
    measuredSplit: 'Measured: {{split}} split, {{count}} samples',
    measuredSubset:
      'Measured: {{count}} of {{total}} samples in the {{split}} split (sample limit)',
    incomplete: 'Incomplete evidence',
    incompleteCount: 'Incomplete evidence on {{count}} metrics',
    missingFields: 'Missing fields',
    field: {
      value: 'value',
      sample_count: 'sample count',
      unit: 'unit',
      denominator: 'denominator',
      ci_method: 'confidence interval method',
      ci: 'confidence interval',
      split_hash: 'split hash',
      suite_version: 'suite version',
      source: 'source',
    },
    source: {
      measured: 'measured',
      derived: 'derived',
      estimated: 'estimated',
    },
  },
  evaluations: {
    judgeVerdict: {
      trusted: 'Judge is valid',
      unverified: 'Judge not fully verified',
      untrusted: 'Judge is not trustworthy',
    },
    judgeVerdictHint: {
      trusted: 'All validity checks were measured and passed.',
      unverified:
        'No check failed, but some were never measured. "Not measured" is not the same as "passed"; the list below names the missing ones.',
      untrusted:
        'At least one validity check failed. Read the reasons below before using these scores for comparison.',
    },
    judgeChecks: 'Validity checks',
    judgeCheckStatus: {
      passed: 'Passed',
      failed: 'Failed',
      not_measured: 'Not measured',
    },
    judgeCheckName: {
      discrimination: 'Discrimination',
      readability: 'Readability',
      reference_discrimination: 'Reference discrimination',
      position_bias: 'Position bias',
      human_agreement: 'Human agreement',
    },
    judgePosition: 'Position swap',
    judgePositionNotRun:
      "The position swap was not run; the judge's positional bias is unknown. Determinism cannot see this bias.",
    judgeFirstPositionRate: 'First-slot rate',
    judgeFirstPositionHint: 'Unbiased value is 0.50. Any deviation is positional bias.',
    judgeConflictRate: 'Conflict rate',
    judgePairs: 'Pairs compared',
    judgeReferenceWinRate: 'Reference win rate',
    judgeReferenceWinHint: 'Across pairs where both orders agreed.',
    judgeHumanAgreement: 'Agreement with human reference',
    judgeReferenceCreate: 'Create a human reference set (50 samples)',
    judgeReferenceCreated: 'The reference set was opened as a labeling project.',
    judgeHumanNotMeasured:
      "Not compared against a human reference set; the judge's validity rests only on its own internal consistency. A consistent judge can still be wrong.",
    judgeKappa: 'Cohen kappa',
    judgeFloor: 'floor',
    judgeRawAgreement: 'Raw agreement',
    judgeRawAgreementHint: 'Includes agreement by chance; misleading on its own.',
    judgeInflation: 'Inflation',
    judgeInflationHint: 'How much raw agreement exceeds kappa: the part due to chance.',
    judgeKappaUnderpowered:
      'Only {{count}} items compared; at that size kappa is itself noise. At least {{minimum}} items recommended.',
    title: 'Evaluations',
    subtitle: 'Every result is reported against a baseline',
    suites: 'Evaluation suites',
    createSuite: 'Create suite',
    suiteName: 'Suite name',
    goldSet: 'Gold set',
    goldHint: 'This suite is used at the promotion gate. One per project.',
    suiteSettings: {
      split: 'Measured split',
      splitHint:
        'If the split is missing or empty the suite is not created; no other split is used.',
      maxSamples: 'Sample count',
      maxSamplesHint: 'The first N rows of the split are measured.',
      allRows: 'All',
      positiveLabel: 'Positive class',
      positiveLabelHint: 'For ROC-AUC, PR-AUC and FPR at fixed TPR.',
      automatic: 'Automatic',
      subgroupField: 'Subgroup field',
      subgroupFieldHint: 'Performance is computed separately for each value of this field.',
      systemPrompt: 'System prompt',
      judge: 'LLM-as-a-judge',
      judgeHint:
        'A second model scores each answer against the rubric; the score sits next to the word metrics. The evaluation needs a GPU.',
      judgeModel: 'Judge model',
      rubric: 'Rubric (1–6 criteria)',
      rubricKey: 'Key of criterion {{n}}',
      rubricDescription: 'Description of criterion {{n}}',
      rubricPlaceholder: 'Is the answer technically correct?',
      rubricRemove: 'Remove criterion {{n}}',
      rubricAdd: 'Add criterion',
      scaleMin: 'Scale minimum',
      scaleMax: 'Scale maximum',
      judgeModelMissing: 'Choose a judge model.',
      rubricMissing: 'Enter at least one criterion.',
      rubricIncomplete: 'Every criterion needs both a key and a description.',
      rubricDuplicate: 'Criterion keys must be unique.',
      scaleInvalid: 'The scale must be within 1–10 and the minimum below the maximum.',
    },
    suiteRuns_one: '{{count}} evaluation',
    suiteRuns_other: '{{count}} evaluations',
    setGold: 'Make gold',
    unsetGold: 'Remove gold mark',
    deleteSuite: 'Delete suite',
    deleteGoldBlocked: 'The gold suite cannot be deleted; remove the gold mark first.',
    deleteSuiteDescription_one:
      'The suite and the {{count}} evaluation run with it (results, prediction files and metrics) are deleted permanently and no longer appear in model dossiers. The suite’s dataset is kept.',
    deleteSuiteDescription_other:
      'The suite and the {{count}} evaluations run with it (results, prediction files and metrics) are deleted permanently and no longer appear in model dossiers. The suite’s dataset is kept.',
    suiteDeleted_one: 'Suite deleted (with {{count}} evaluation).',
    suiteDeleted_other: 'Suite deleted (with {{count}} evaluations).',
    run: 'Start evaluation',
    baseline: 'Baseline',
    baselines: {
      majority: 'Majority class',
      random: 'Random',
      previous_version: 'Previous version',
      none: 'None',
    },
    noBaseline: 'No baseline',
    noBaselineWarning: 'This result was not reported against a baseline.',
    measuredPrecision: {
      title: 'Measurement precision',
      served: 'The base was loaded at the precision the model is served with (bf16).',
      too_large:
        'A bf16 base did not fit on this card (needs ~{{required_mb}} / {{capacity_mb}}), so the measurement used a 4-bit NF4 base. If the model is served in bf16, its result may differ.',
      explicit: 'The base was loaded at the precision the suite chose: {{quantization}}.',
      no_bitsandbytes: 'The base was loaded at full precision (this machine has no bitsandbytes).',
      trainedQlora:
        'The model was trained with QLoRA (4-bit base); a 4-bit measurement can score higher but does not reflect the served model.',
      unknown: 'not recorded',
      baselineMismatch:
        'The previous version was measured at a different precision ({{other}}; this run: {{candidate}}), so it was not compared. Re-evaluate the previous version on the same suite.',
    },
    cancel: 'Cancel evaluation',
    cancelTitle: 'Cancel this evaluation?',
    cancelDescription:
      'A queued evaluation closes at once. A running evaluation has its container stopped; the predictions made so far are not scored and are deleted.',
    cancelConsequence:
      'The run stays as “Cancelled” and produces no result. Start the evaluation again when you want the same measurement.',
    cancelRequested: 'Cancel request sent; the container is being stopped.',
    cancelledInQueue: 'The queued evaluation was cancelled.',
    cancelPending: 'Cancelling…',
    results: 'Results',
    confusionMatrix: 'Confusion matrix',
    perClass: 'Per class',
    precision: 'Precision',
    recall: 'Recall',
    f1: 'F1',
    support: 'Support',
    prAuc: 'PR-AUC',
    rocAuc: 'ROC-AUC',
    fprAtTpr: 'FPR at fixed TPR',
    alarmVolume: 'Alarm volume (per 1000 samples)',
    calibration: 'Calibration',
    brier: 'Brier score',
    ece: 'Expected calibration error',
    reliabilityDiagram: 'Reliability diagram',
    predicted: 'Predicted',
    observed: 'Observed',
    allMetrics: 'All measured metrics',
    allMetricsHint:
      'Every number the server measured for this result, with its confidence interval and how it was computed.',
    allMetricsJudgeHint: 'The judge score is on the Judge tab, next to its validity verdict.',
    metricColumn: 'Metric',
    valueColumn: 'Value',
    methodColumn: 'Interval method',
    scoreHistogram:
      'Number of samples per positive-class score bin; the table lists the threshold that reaches each recall target.',
    intervalMethods: {
      bootstrap: 'bootstrap',
      wilson: 'Wilson',
      wilson_boundary: 'Wilson (value at the edge of the scale)',
      wilson_bootstrap: 'Wilson + bootstrap',
      exp: 'exp of the {{key}} interval',
    },
    thresholdTool: 'Recall-first threshold selection',
    subgroups: 'Subgroup performance',
    imbalanceWarning:
      'Class imbalance is high; accuracy can mislead. Look at PR-AUC and the FPR figures.',
    hideAccuracyNote:
      'Accuracy is not emphasized in this domain; the primary indicators are PR-AUC and FPR at fixed TPR.',
    errorAnalysis: 'Error analysis',
    topErrors: 'Most wrong examples',
    trueLabel: 'Actual',
    predictedLabel: 'Predicted',
    score: 'Score',
    cellDrilldown: 'Examples in this cell',
    wer: 'WER',
    cer: 'CER',
    werRaw: 'WER (raw)',
    werNormalized: 'WER (normalized)',
    rtf: 'Real-time factor (RTF)',
    perplexity: 'Perplexity',
    evalLoss: 'Evaluation loss',
    exactMatch: 'Exact match',
    exactMatchNormalized: 'Exact match (normalized)',
    rouge: 'ROUGE-L',
    rougeNormalized: 'ROUGE-L (normalized)',
    recallAt: 'recall@{{k}}',
    mrr: 'MRR',
    ndcg: 'nDCG@{{k}}',
    emptyTitle: 'No evaluations yet',
    emptyBody: 'Create an evaluation suite and score your model version.',
    started: 'Evaluation queued.',
    requiresRealRunner:
      'Evaluation requires a real compute provider. It cannot run in mock (DEMO) mode.',
    trend: 'Trend',
    trendTitle: 'This suite across versions',
    trendHint:
      'A single result is not a curve. The shaded band is the confidence interval: if the movement between two points is smaller than the bands, the rise and fall on the chart is not a real change.',
    trendEmpty: 'Not enough completed evaluations on this suite to compare (at least two needed).',
    trendNoise: 'This movement is below measurement uncertainty: noise.',
    trendExcludedMock:
      '{{count}} evaluation(s) were left out of the curve because they derive from a mock version; those numbers do not measure a really trained model.',
    trendBest: 'Best',
    trendLatest: 'Latest',
    diff: 'Example diff',
    diffTitle: 'Which examples changed',
    diffHint:
      'A drop in the total score does not say WHAT broke. Half improving while half regresses leaves the average unchanged.',
    diffAgainst: 'Evaluation to compare against',
    diffPick: 'Pick an evaluation',
    diffNone: 'No other completed evaluation on this suite.',
    diffRegressed: 'Regressed',
    diffImproved: 'Improved',
    diffUnchanged: 'Unchanged',
    diffBothWrong: 'Wrong in both',
    diffBothCorrect: 'Correct in both',
    diffChurn: 'Moved',
    diffChurnHint:
      'Even when the average is unchanged, a number above zero here means the model DID change.',
    diffCompared: 'Matched examples',
    diffUnmatched: 'Unmatched',
    diffMatchedByIndex:
      'Examples were matched by POSITION, not id; both runs are assumed to follow the same order.',
    diffBase: 'Base prediction',
    diffCandidate: 'New prediction',
    judge: 'Judge',
    judgeTitle: 'LLM-as-judge: the score and the judge\u2019s own validity',
    judgeHint:
      'Producing a number does not mean the number measures anything. Alongside the mean we report whether the judge DISCRIMINATES at all and how many of its answers were READABLE.',
    judgeOff: 'LLM-as-judge was not used in this evaluation.',
    judgeMean: 'Mean score',
    judgeScored: 'Scored examples',
    judgeUnscored: 'Unscored',
    judgeStdDev: 'Standard deviation',
    judgeDistinct: 'Distinct scores',
    judgeParseFailure: 'Unreadable rate',
    judgeParseFailureHint:
      'Share of answers where the judge produced no readable number. Unreadable answers do NOT enter the mean as zero: zero means "very bad", whereas what is known is "the judge said nothing".',
    judgeTrustworthy: 'Trustworthy',
    judgeNotTrustworthy: 'Not trustworthy',
    judgeTrustworthyHint:
      'Trustworthy when none of the discrimination, readability or per-criterion variance signals fired.',
    judgePerCriterion: 'Mean per criterion',
    judgeDegenerateCriterion: 'no discrimination',
    judgeDegenerateCriterionHint:
      'This criterion gave every example the same score; it says nothing in a comparison.',
    judgeIdentity: 'Judge identity',
    judgeIdentityHint:
      'If the model, rubric, scale or prompt changes, the scores CANNOT be compared with earlier ones. The fingerprint summarises all four.',
    judgeModel: 'Judge model',
    judgeFingerprint: 'Fingerprint',
    judgeRuntime: 'Runs in',
    judgeRuntimeSession: 'Inference session: {{model}} ({{engine}})',
    judgeRuntimeLocal: 'Evaluation container (transformers, bf16)',
    judgeScale: 'Scale',
    judgeCriteria: 'Criteria',
    judgeIdentityMissing:
      'The judge identity was not recorded; this evaluation may predate identity read-back. Make sure the same judge was used before comparing these scores with another run.',
    judgeDeterministic: 'Sampling off (deterministic)',
    judgeDeterministicHint:
      'Temperature is not configurable. Randomness would mean the same answer scoring differently twice; the report would not be reproducible.',
    judgeReference: 'Reference probe',
    judgeReferenceHint:
      'Mean score given to human reference answers. A judge that scores references low has a shifted scale.',
    judgeInterval: '95% confidence interval',
    evalLossFull: 'Evaluation loss (full sequence)',
    perplexityFull: 'Perplexity (full sequence)',
    cerRaw: 'CER (raw)',
    cerNormalized: 'CER (normalized)',
    threshold: 'Threshold',
    classColumn: 'Class',
    accuracy: 'Accuracy',
    trendVersion: 'Version',
    trendModel: 'Model',
    ci95: '95% CI',
    lossDefinitions: {
      eval_loss:
        'Mean negative log-likelihood over the reference answer tokens only (prompt masked), averaged per example. Same scope as eval/loss during training.',
      eval_loss_full_sequence:
        'Mean loss over the whole conversation INCLUDING the prompt (older runner). Not comparable with eval/loss during training.',
    },
    binaryTask: {
      title: 'Positive class',
      description:
        'ROC-AUC, PR-AUC, FPR at fixed TPR and the alarm volume are computed for this class.',
      forClass: 'for class: {{labels}}',
      positive: 'Positive',
      negative: 'Negative',
      notApplicable: 'ROC-AUC, PR-AUC and FPR at fixed TPR were not computed for this evaluation.',
      reductions: {
        binary: 'Two-class set: the other class is negative.',
        one_vs_rest: 'Multi-class set reduced to one class against all the others.',
        grouped:
          'Multi-class set grouped: the positive classes together against the negative ones.',
      },
      sources: {
        config: 'Chosen in the suite configuration (positive_label).',
        config_negative_labels:
          'The negative classes were chosen in the suite configuration (negative_labels).',
        label_semantics:
          'Chosen from the label names (benign/normal counts as negative, attack/anomaly as positive). If that is wrong, set positive_label on the suite.',
        model_positive_class:
          'The label names did not say which class is positive, so the model\u2019s positive class (the last class of a two-class model) was used. If that is wrong, set positive_label on the suite.',
        minority_class:
          'The label names did not say which class is positive, so the minority class of the set was used. If that is wrong, set positive_label on the suite.',
      },
    },
    degenerate: {
      title: 'Some confidence intervals could not be computed properly',
      collapsed:
        'The interval collapsed to a single point for {{metrics}} (every resample gave the same value). That does NOT mean zero uncertainty; there are too few or identical examples. Do not read it as precision.',
      repaired:
        'For {{metrics}} the value sits at the edge of the scale, so a Wilson boundary interval based on the sample count is shown instead. The real uncertainty is not zero.',
    },
    undefinedMetrics: {
      title: 'Undefined metrics',
      body: 'These metrics cannot be computed from this data (for example an empty reference, or a prediction file without the total relevant count). They are shown as undefined, not as 0: 0 would read as a perfect or a worst result.',
      value: 'Undefined',
      cardHint: 'Not computable for this data; not 0.',
    },
  },

  dataOps: {
    manage: 'Manage',
    manageHint: 'Classification changes are audited; archive and delete ask for the exact name.',
    newVersionTitle: 'New dataset version',
    newVersionBody:
      'An empty version is opened. Upload files in the Files tab and validate; earlier versions stay unchanged. Split settings (ratios, seed, stratification, grouping) are taken from the latest ready version.',
    notes: 'Note',
    notesPlaceholder: 'What changes in this version?',
    versionCreated: 'v{{no}} created. Upload its files in the Files tab.',
    cardSave: 'Save card',
    cardSaved: 'Card saved.',
    cardReset: 'Back to the generated card',
    classificationSave: 'Save classification',
    classificationSaved: 'Classification updated.',
    archive: 'Archive',
    archiveTitle: 'Archive dataset',
    archiveBody:
      'The dataset leaves the lists and becomes read-only. Files are NOT deleted and the name stays taken.',
    archived: 'Dataset archived.',
    archivedBanner: 'This dataset was archived on {{date}} and is read-only.',
    deleteDataset: 'Delete permanently',
    deleteDatasetTitle: 'Delete dataset permanently',
    deleteDatasetBody:
      'All versions and files are removed from object storage; this cannot be undone. Datasets used by a training run, evaluation, labeling project or RAG corpus cannot be deleted — archive them instead.',
    datasetDeleted: 'Dataset deleted. {{size}} freed (disk space may return with a delay).',
    deleteVersion: 'Delete version',
    deleteVersionTitle: 'Delete v{{no}}',
    deleteVersionBody:
      'The files of this version are removed from object storage; this cannot be undone. Versions used by a training run, evaluation, labeling project or RAG corpus cannot be deleted.',
    versionDeleted: 'Version deleted. {{size}} freed.',
    readyNeedsAdmin:
      'Only a role with data delete permission (Maintainer, Owner, Administrator) can delete a validated version.',
    uploadTitle: 'Upload files to v{{no}}',
    uploadHint:
      'JSONL or JSON (array) files. Choose the "asset" role for images and audio referenced by the manifest.',
    role: 'Role',
    roles: {
      raw: 'Data (automatic split)',
      train: 'Train',
      validation: 'Validation',
      test: 'Test',
      asset: 'Media (asset)',
    },
    chooseFile: 'Choose a file',
    uploadedFile: '{{name}} uploaded.',
    readOnlyVersion:
      'This version is validated and immutable. Open a new version to change its files.',
    deleteFile: 'Delete file',
    deleteFileTitle: 'Delete {{name}}',
    deleteFileBody: 'The file is removed from this version and from object storage.',
    fileDeleted: 'File deleted.',
    exportDelete: 'Delete export',
    exportDeleteBody:
      'The outputs are removed from object storage and the record is deleted; this cannot be undone. Running exports must be cancelled first.',
    exportDeleted: 'Export deleted. {{size}} freed.',
    hubRecordProtected:
      'The record of a Hugging Face publication is kept: the weights already left the platform.',
    openExternal: 'Open',
  },

  labeling: {
    guideline: 'Annotation guideline',
    goldenAccuracy: 'Golden example accuracy',
    goldenHint:
      'Accuracy on tasks whose correct answer is known. What this measures is not attention but whether the guideline is clear.',
    goldenMisses: 'Missed: {{indices}}',
    goldenMissesHint:
      'If they are all the same example, the guideline is the problem; if scattered, attention is.',
    title: 'Labeling',
    subtitle: 'Labeled output produces a new, immutable dataset version',
    create: 'Create labeling project',
    created: 'Labeling project created.',
    projectName: 'Project name',
    kind: 'Task type',
    kinds: {
      'text-classification': 'Text classification',
      'transcript-correction': 'Transcript correction',
      'judge-score': 'Judge scoring (human reference)',
    },
    statuses: { active: 'Active', completed: 'Completed', archived: 'Archived' },
    sourceVersion: 'Source dataset version',
    labelSchema: 'Label schema',
    labels: 'Labels',
    labelsHint: 'Separate with commas. The schema cannot be changed once created.',
    multiLabel: 'Multi-label',
    language: 'Language',
    progress: 'Progress',
    annotated: 'Annotated',
    remaining: 'Remaining',
    skipped: 'Skipped',
    uncertain: 'Uncertain',
    annotate: 'Annotate',
    skip: 'Skip',
    markUncertain: 'Mark uncertain',
    shortcuts: 'Keyboard shortcuts',
    shortcutHint:
      '1-9: pick label · Enter: save · S: skip · U: uncertain · Ctrl+Enter: save from a text box',
    play: 'Play',
    audioUnavailable: 'The audio file could not be opened.',
    pause: 'Pause',
    speed: 'Speed',
    badRecording: 'Bad recording',
    transcript: 'Transcript',
    originalTranscript: 'Original transcript',
    exportLabelStudio: 'Download Label Studio JSON',
    importLabelStudio: 'Upload Label Studio JSON',
    exportDataset: 'Produce a new dataset version',
    judgeAgreementCompute: 'Compute judge agreement',
    judgeCriterion: 'Criterion',
    judgeQuestion: 'Question',
    judgeReference: 'Expected answer (reference)',
    judgeAnswer: 'Answer to score',
    judgeScore: 'Score',
    judgeAgreementDone:
      'Judge–human agreement computed (kappa {{kappa}}) and written to the evaluation.',
    exported: 'New version produced.',
    imported: '{{count}} annotations imported.',
    importInvalid: 'The file is not Label Studio JSON (a list of tasks).',
    emptyTitle: 'No labeling projects yet',
    emptyBody: 'Create a labeling project from a ready dataset version.',
    allDone: 'All tasks are done.',
  },

  gpuDevices: {
    label: 'GPU card',
    hint: 'Automatic: the job goes to the card with the most free memory. If you pick a card, the job runs only on that card and waits while it is full.',
    sessionHint:
      'Automatic: the session goes to the card with the most free memory. The memory share is computed from the chosen card.',
    auto: 'Automatic (best card)',
    autoShort: 'Automatic',
    pinned: 'chosen card',
    card: 'GPU {{index}}',
    inUse: '{{used}} in use',
    notPlaced: 'Not placed yet (Automatic)',
    waiting: 'waiting for the card',
  },

  infrastructure: {
    devices: {
      title: 'GPU cards',
      description:
        'Each card has its own budget; a job runs on a single card. Last reading {{ago}} (heartbeat, 15 s).',
      card: 'Card',
      computeCapability: 'Compute capability',
    },
    title: 'Infrastructure',
    subtitle: 'GPU, queue, disk and worker status',
    nodes: 'Compute nodes',
    gpuModel: 'GPU model',
    unifiedMemoryUsed: 'Memory (unified)',
    powerNotReported: 'power not reported',
    memory: 'Memory',
    memoryTimeSeries: 'Memory use (time series)',
    vram: 'VRAM',
    utilization: 'Utilization',
    temperature: 'Temperature',
    power: 'Power',
    throttling: 'Throttling',
    throttlingActive: 'Clock throttling active',
    telemetryStale: 'Last measured {{ago}} (no live reading)',
    cpu: 'CPU',
    ram: 'RAM',
    driver: 'Driver',
    cuda: 'CUDA',
    heartbeat: 'Last heartbeat',
    heartbeatStale: 'Heartbeat stale',
    status: 'Status',
    nodeStatuses: { online: 'Online', busy: 'Busy', offline: 'Offline' },
    activeJob: 'Active job',
    queue: 'Queue',
    queueLength: 'Queue length',
    noQueue: 'The queue is empty.',
    disk: 'Disk',
    diskTotal: 'Total',
    diskUsed: 'Used',
    diskFree: 'Free',
    diskThreshold: 'Threshold',
    releasePendingTitle: 'Deleted space is being returned',
    releasePending:
      '{{size}} was deleted in the last {{minutes}} minutes. The object store returns this space within a few minutes, so disk usage may still look high until then.',
    reclaimDelayHint:
      'Checkpoint space comes from the platform ledger, disk usage from the filesystem. After a delete the two disagree for a while: the object store releases space with a delay.',
    diskOverThreshold: 'Disk threshold exceeded; new jobs are not being queued.',
    checkpointSpace: 'Checkpoint space',
    artifactSpace: 'Artifact space',
    orphans: 'Disconnected jobs',
    orphanResume: 'Resume',
    orphanCancel: 'Close job',
    orphanCancelled: 'Job closed (cancelled).',
    noOrphans: 'No disconnected jobs.',
    provider: 'Compute provider',
    concurrency: 'GPU concurrency',
    restrictedJob: 'Another project’s job',
    restrictedJobHint:
      'The queue is shared, so every job’s place is visible; the name of a job from a project you are not a member of is hidden.',
    activeJobs: 'Running jobs ({{count}})',
    ledger: {
      descriptionMulti:
        'Jobs running at the same time: every card has its own budget; a job is placed on one card with its estimated memory and waits while the card is full.',
      budgetHintMulti:
        'Cards total {{total}}, minus the operating system and platform share. A job has to fit within the budget of a single card.',
      cardFree: '{{free}} free / {{budget}}',
      deviceMissing: 'The requested card (GPU {{index}}) is no longer visible; the job is waiting.',
      title: 'Memory ledger',
      description:
        'Jobs running at the same time: each job reserves its estimated memory; when the budget is full, the next one waits.',
      budget: 'Job budget',
      budgetHint: 'Total {{total}}, after the operating system and platform share.',
      jobs: 'Running jobs',
      sessions: 'Open sessions',
      free: 'Free',
      held: 'Holding memory',
      waiting: 'Waiting for memory',
      none: 'No job is holding memory right now.',
      waitingReason: 'needs {{needed}}, {{free}} of the budget is free',
      blockedBy: 'It fits, but a long-waiting job is ahead of it: {{label}}',
      kinds: {
        training: 'Training',
        evaluation: 'Evaluation',
        export: 'Export',
        rag: 'RAG',
      },
    },
  },

  hardware: {
    import: {
      title: 'Add a model from Hugging Face',
      subtitle:
        'The repository is inspected and the catalog row is previewed. No weights are downloaded; only config.json is read.',
      repoId: 'Repository id',
      repoIdHint: 'For example: Qwen/Qwen2.5-1.5B-Instruct',
      inspect: 'Inspect',
      addToCatalog: 'Add to catalog',
      refresh: 'Refresh fields',
      alreadyExists: 'Already in catalog',
      gated: 'Gated',
      gatedHint:
        'This repository is gated. Training can only download it if Settings > Credentials holds a token with access.',
      missingFields:
        'config.json does not provide: {{fields}}. The VRAM calculator will not work for this model.',
      notVerified:
        'This model has NOT been verified on this machine. Verification only follows a real run.',
      done: '{{name}} added to the catalog',
    },
    title: 'Hardware & Capacity',
    subtitle: 'Which model can this machine train, and which can it run?',
    intro:
      'Estimates come from a fixed formula, not a benchmark table. Measured values are used when they exist; otherwise the analytic estimate is shown and labelled as such.',

    makeOrBuy: {
      title: 'Make or buy',
      subtitle: 'Does this hardware pay for itself?',
      intro:
        'A single run costs cents of electricity and decides nothing. What decides is the UP-FRONT hardware price divided by monthly volume: on your own machine most of the cost is sunk, in the cloud it is marginal.',
      tokensPerMonth: 'Monthly training volume (tokens)',
      hardwarePrice: 'Up-front hardware price',
      amortization: 'Amortization (months)',
      electricity: 'Electricity ({{currency}}/kWh)',
      powerWatts: 'Power (W)',
      powerFromProfile: 'Left empty, the vendor TDP is used',
      powerRequiredCustom: 'A manually entered machine has no vendor TDP; enter its power (W).',
      biasSameSpeed:
        'The rented GPU’s speed was not measured; it is assumed to run as fast as yours. A faster card finishes sooner, so the result is biased in favour of your own hardware. Enter a ratio in “How many times faster is the rented GPU?”.',
      biasUserRatio:
        'The rented GPU’s speed was not measured; the ratio you entered ({{ratio}}×) was used. The result is only as good as that ratio.',
      cloudOptions: {
        'rtx-4090-community': {
          name: 'RTX 4090 rental (community cloud)',
          note: 'Vast.ai / RunPod community tier; spot-like, may be interrupted.',
        },
        'a100-40gb': { name: 'A100 40 GB rental', note: 'RunPod secure cloud, typical price.' },
        'h100-80gb': { name: 'H100 80 GB rental', note: 'RunPod secure cloud, typical price.' },
        'together-lora-16b': {
          name: 'Together AI LoRA fine-tuning (≤16B)',
          note: 'Managed service: you cannot run your own training script.',
        },
        'openai-4o-mini': {
          name: 'OpenAI gpt-4o-mini fine-tuning',
          note: 'Managed service; you cannot download the model weights.',
        },
      },
      cloudSpeed: 'How many times faster is the rented GPU?',
      cloudSpeedHint:
        'Not measured. Left at 1, the cloud is assumed to take the same time, which biases the result in favour of owning.',
      calculate: 'Calculate',
      throughputScope: 'Speed comes from completed runs of {{model}} on this card.',
      throughputScopeAll:
        'No model selected: speed is the median of all runs on this card; models can differ by up to 20×.',
      pricesRequired:
        'Enter the hardware price and the electricity price; no default price is made up.',
      powerMissing:
        'There is no manufacturer power figure for this hardware; enter the machine’s power draw in the Power (W) field.',
      powerUser: '{{watts}} W (the value you entered)',
      powerProfile: '{{watts}} W (manufacturer TDP, {{profile}}; not a measurement)',
      throughputSource:
        'Speed measured from {{count}} of the platform’s own runs: {{tokens}} tokens/s. Power: {{power}}',
      throughputMissing:
        'No measured training speed on this platform yet. Run a training first; the calculation is not made without a real measurement.',
      ownTotal: 'Your machine (monthly)',
      amortizationRow: 'Amortization',
      electricityRow: 'Electricity',
      perMillion: 'Per million tokens',
      hoursNeeded: 'Hours needed per month',
      exceedsCapacity:
        'This volume exceeds the practical capacity of the machine. The problem is not price, it is HARDWARE.',
      breakeven: 'Break-even',
      breakevenTokens: '{{tokens}} tokens per month',
      breakevenNever: 'Against this option the hardware never pays for itself.',
      breakevenUnreachable: 'Break-even lies above the capacity of the machine.',
      ownCheaper: 'Owning is cheaper',
      cloudCheaper: 'Cloud is cheaper',
      priceAsOf: 'Price as of {{date}}',
      priceDisclaimer: 'Reference prices, not quotes; they change by machine, country and date.',
      option: 'Option',
      perMonth: '{{currency}} / month',
    },
    configuredProfile:
      'Not measured: this installation is set to this profile (DEFAULT_HARDWARE_PROFILE), and the preflight plans jobs with it.',
    profile: 'Hardware profile',
    profileHint: 'Pick a preset machine or describe your own.',
    fallback: 'Not measured — assumed',
    customProfile: 'Custom machine',
    editDetected: 'Edit the measured values',
    customName: 'Machine name',
    backend: 'Compute backend',
    backends: {
      cuda: 'NVIDIA CUDA',
      mps: 'Apple Silicon (Metal)',
      rocm: 'AMD ROCm',
      cpu: 'CPU only',
    },
    acceleratorMemory: 'Accelerator memory',
    systemRam: 'System RAM',
    cpuCores: 'CPU cores',
    unifiedMemory: 'Unified memory',
    unifiedMemoryHint:
      'On Apple Silicon the GPU shares system memory; roughly 75% can be allocated to a model.',
    usableMemory: 'Usable memory',
    bandwidth: 'Memory bandwidth',
    bandwidthUnknown: 'Not measured',
    bandwidthUnknownHint:
      'No throughput estimate is shown without a measured bandwidth. Run `make agent-once` to measure your machine.',
    computeCapability: 'Compute capability',
    vendor: 'Vendor',
    notes: 'Notes',

    profileNames: {
      'fallback-8gb': 'Unmeasured hardware (assumed: 8 GB)',
      'dgx-spark-gb10-128gb': 'NVIDIA DGX Spark — GB10 (128 GB unified)',
      'cpu-16gb': 'CPU only (16 GB RAM)',
      'cpu-32gb': 'CPU only (32 GB RAM)',
    },
    measured: {
      title: 'Measured hardware',
      source: 'Source',
      sources: {
        'host-agent': 'Host agent',
        'host-mount': 'Host mount',
        container: 'Inside the container',
        unknown: 'Unavailable',
      },
      sourceDescriptions: {
        'host-agent': 'The host agent measured the machine itself (psutil + NVML).',
        'host-mount': 'Values were read from the host’s /proc and /sys mounts.',
        container:
          'Values were read inside the API container. On Linux these are mostly the machine itself; GPU details come from the GPU worker’s NVML reading.',
        unknown: 'No measurement.',
      },
      trustworthy: 'Trusted measurement',
      untrustworthy: 'Not a trusted measurement',
      containerWarning:
        'These values were read inside the container. On macOS and Windows that is the Docker VM, not your machine; start the host agent for real numbers: make agent. On a Linux server (including DGX Spark) the values are usually the machine itself; for a verified measurement add AKORT_HOST_METRICS=1 to .env and restart the platform, or run the host agent.',
      useDetected: 'Use the measured machine',
      detectedNone: 'No trusted measurement available yet.',
      cpuModel: 'CPU',
      loadAverage: 'Load average',
      swap: 'Swap in use',
      gpus: 'Accelerators',
      disks: 'Disks',
      agentVersion: 'Agent version',
      coresValue: '{{logical}} logical / {{physical}} physical',
      bandwidthValue: '{{value}} GB/s (CPU copy measurement)',
      gpuUnifiedMemory: 'Unified memory',
      gpuCount: 'Cards',
      computeCapability: 'Compute capability',
      gpuSourceWorker: 'GPU worker (NVML)',
      gpuSourceAgent: 'Host agent (NVML)',
    },

    model: {
      title: 'Model',
      fromCatalog: 'From the catalog',
      manual: 'Enter manually',
      paramCount: 'Parameters',
      hiddenSize: 'Hidden size',
      numLayers: 'Layers',
      vocabSize: 'Vocabulary size',
      attentionHeads: 'Attention heads',
      kvHeads: 'Key/value heads (GQA)',
      kvHeadsHint:
        'Grouped-query attention shrinks the KV cache proportionally. Unknown means multi-head is assumed.',
      contextLength: 'Context length',
      shapeInvalid: 'The model shape is incomplete',
      shapeInvalidHint:
        'Parameters must be above 0, hidden size at least 64, layers at least 1 and vocabulary size at least 100.',
    },

    training: {
      title: 'Training',
      feasible: 'Can be trained',
      notFeasible: 'Cannot be trained',
      unsupportedOnDevice: 'Not supported on this device',
      estimate: 'Estimated memory',
      utilization: 'Utilization',
      method: 'Method',
      methods: { analytic: 'analytic estimate', calibrated: 'calibrated by measurement' },
      breakdown: 'Breakdown',
      parts: {
        model_weights_mb: 'Weights',
        lora_params_mb: 'LoRA parameters',
        gradients_mb: 'Gradients',
        optimizer_state_mb: 'Optimizer state',
        activations_mb: 'Activations',
        overhead_mb: 'Overhead',
      },
      recommended: 'Recommended configuration',
      recommendedHint: 'The best configuration that actually fits on this hardware.',
      recommendedNone: 'No configuration fits this model on this hardware.',
      useInNewRun: 'Use in a new run',
      tight: 'Fits, but with little headroom',
      apply: 'Use in a new run',
    },

    inference: {
      title: 'Inference',
      feasible: 'Can be run',
      notFeasible: 'Cannot be run',
      weights: 'Weights',
      kvCache: 'KV cache',
      overhead: 'Overhead',
      total: 'Total',
      maxContext: 'Largest context that fits',
      tokensPerSec: 'Estimated speed',
      tokensPerSecUnit: 'tok/s',
      contextTokens: 'Context (tokens)',
      concurrent: 'Concurrent sequences',
      speedHint:
        'Decoding is memory-bandwidth bound: roughly bandwidth divided by the size of the weights.',
    },

    quantization: {
      title: 'Quantization',
      trainingCatalog: 'For training',
      exportCatalog: 'For export and inference',
      catalogHint:
        'These are two different things. A model is loaded in a training format; an export format is produced after training. You cannot train in GGUF.',
      family: 'Family',
      bits: 'Bits',
      bytesPerParam: 'Bytes / parameter',
      qualityLoss: 'Quality loss',
      quality: 'Quality',
      lossLevels: {
        yok: 'None',
        'cok dusuk': 'Very low',
        dusuk: 'Low',
        'dusuk-orta': 'Low–medium',
      },
      qualityLevels: {
        kayipsiz: 'Lossless',
        'cok-yuksek': 'Very high',
        yuksek: 'High',
        orta: 'Medium',
        dusuk: 'Low',
        'cok-dusuk': 'Very low',
      },
      catalog: {
        training: {
          '4bit-nf4': {
            description:
              'Normal Float 4: the information-theoretically optimal 4-bit type for normally distributed weights. The first choice on 8 GB of VRAM.',
          },
          '4bit-fp4': {
            description:
              'Classic 4-bit floating point. Rarely preferred when NF4 is available; offered for comparison and compatibility.',
          },
          '8bit': {
            description:
              '8-bit matrix multiplication with outlier separation. For when quality matters and memory allows.',
          },
          'gptq-4bit': {
            name: 'GPTQ 4-bit (pre-quantized)',
            description:
              'The base model must ALREADY be in GPTQ format (e.g. `TheBloke/...-GPTQ`). Nothing is quantized during training; only LoRA is attached.',
          },
          'awq-4bit': {
            name: 'AWQ 4-bit (pre-quantized)',
            description:
              'Activation-aware weight quantization. The base model must be in AWQ format.',
          },
          'hqq-4bit': {
            description:
              'Half-Quadratic Quantization: quantizes on the fly without a calibration set. Supports LoRA through PEFT.',
          },
          'torchao-int8': {
            description: "PyTorch's own quantization stack. Experimental.",
          },
          'none-bf16': {
            name: 'No quantization — bfloat16',
            description:
              'Full bf16 weights. The ONLY path for LoRA on Apple Silicon (bitsandbytes needs CUDA).',
          },
          'none-fp16': {
            name: 'No quantization — float16',
            description: 'Used instead of bf16 on pre-Ampere cards.',
          },
          'none-fp32': {
            name: 'No quantization — float32',
            description: 'Full precision. Not used for GPU training in practice.',
          },
        },
        export: {
          F32: {
            description: 'Full precision. Only as an intermediate format.',
          },
          F16: {
            description: "Half precision. The conversion's intermediate step and reference.",
          },
          BF16: {
            description: 'bfloat16; keeps the training dtype exactly.',
          },
          Q8_0: {
            description: 'Nearly lossless. When quality comes first.',
          },
          Q6_K: {
            description: 'Quality very close to Q8, 25% smaller.',
          },
          Q5_K_M: {
            description: 'The upper option with a good quality/size balance.',
          },
          Q5_K_S: {
            description: 'Slightly smaller than Q5_K_M.',
          },
          Q5_1: {
            description: 'Older 5-bit; prefer a K-quant.',
          },
          Q5_0: {
            description: 'Older 5-bit.',
          },
          Q4_K_M: {
            description: 'The most common choice: quality/size balance.',
          },
          Q4_K_S: {
            description: 'Smaller than Q4_K_M, slightly lower quality.',
          },
          Q4_1: {
            description: 'Older 4-bit.',
          },
          Q4_0: {
            description: 'Older 4-bit; prefer a K-quant.',
          },
          Q3_K_L: {
            description: '3-bit large; for tight memory.',
          },
          Q3_K_M: {
            description: '3-bit medium.',
          },
          Q3_K_S: {
            description: '3-bit small; noticeable quality loss.',
          },
          Q2_K: {
            description: '2-bit; only sensible for very large models.',
          },
          IQ4_NL: {
            description: 'Importance-aware 4-bit, non-linear.',
          },
          IQ4_XS: {
            description: 'Smaller than IQ4_NL; good quality/size.',
          },
          IQ3_M: {
            description: 'Importance-aware 3-bit medium.',
          },
          IQ3_S: {
            description: 'Importance-aware 3-bit small.',
          },
          IQ3_XS: {
            description: 'Importance-aware 3-bit extra small.',
          },
          IQ3_XXS: {
            description: 'Very aggressive 3-bit.',
          },
          IQ2_M: {
            description: 'Importance-aware 2-bit medium.',
          },
          IQ2_S: {
            description: 'Importance-aware 2-bit small.',
          },
          IQ2_XS: {
            description: 'Very aggressive 2-bit.',
          },
          IQ2_XXS: {
            description: 'Extremely aggressive 2-bit.',
          },
          IQ1_M: {
            description: '1-bit; experimental only.',
          },
          IQ1_S: {
            description: '1-bit; experimental only.',
          },
          TQ1_0: {
            description: 'Ternary quantization (experimental).',
          },
          TQ2_0: {
            description: 'Ternary quantization (experimental).',
          },
          'gptq-4bit-128g': {
            description:
              '4-bit quantization with calibration data. Fast inference with vLLM and TGI. Needs a calibration set.',
          },
          'gptq-8bit-128g': {
            description: '8-bit GPTQ; negligible quality loss.',
          },
          'awq-4bit': {
            description:
              'Activation-aware quantization. Similar speed to GPTQ in vLLM, better quality on some models.',
          },
          'fp8-e4m3': {
            description:
              'Native FP8 on Ada/Hopper hardware. Fast with vLLM; consumer Ada cards support it but the tooling is immature.',
          },
          'torchao-int8': {
            description: 'Built-in PyTorch quantization; carried in safetensors.',
          },
          'torchao-int4': {
            description: 'Built-in PyTorch 4-bit; experimental.',
          },
          'mlx-4bit': {
            description:
              'MLX format for Apple Silicon. Fast local inference on unified memory; macOS only.',
          },
          'mlx-8bit': {
            description: '8-bit MLX format for Apple Silicon.',
          },
          'none-bf16': {
            name: 'No quantization — bfloat16',
            description: 'Merged safetensors; full precision.',
          },
          'none-fp16': {
            name: 'No quantization — float16',
            description: 'Merged safetensors, fp16.',
          },
        },
      },
      speedNote: 'Speed',
      requiresPrequantized: 'Needs a pre-quantized base model',
      recommendedFor8gb: 'Recommended for 8 GB',
      supported: 'Supported',
      unsupported: 'Not supported on this hardware',
      targets: 'Targets',
      switchedForDevice:
        '{{choice}} is not supported on this device; the calculation uses {{fallback}}.',
      catalogUnavailable:
        'The training quantization list for this device could not be loaded, so the capacity cannot be calculated.',
    },

    matrix: {
      title: 'Quantization on this hardware',
      quantization: 'Quantization',
      estimate: 'Estimate',
      status: 'Status',
    },

    compatibility: {
      title: 'Model compatibility',
      subtitle: 'Every catalog model against the selected hardware',
      model: 'Model',
      params: 'Parameters',
      trainable: 'Trainable',
      inferable: 'Can run',
      bestQuantization: 'Best training quantization',
      maxContext: 'Max context',
      speed: 'Speed',
      summary: '{{trainable}} of {{total}} models can be trained, {{inferable}} can be run.',
      empty: 'The model catalog is empty.',
    },

    zones: { green: 'Safe', yellow: 'Tight', red: 'Over capacity' },
    blockers: 'Blockers',
    severities: { error: 'Blocking', warning: 'Warning', info: 'Note' },
    calculate: 'Calculate',
    recalculate: 'Recalculate',
  },

  rag: {
    contextFromHeading: 'Add the document heading to every chunk',
    contextFromHeadingHint:
      'A chunk taken alone loses which document it came from. Not free: repeating the same prefix across many chunks pulls their embeddings together and can weaken semantic search. Measure it.',
    contextFields: 'Context fields',
    contextFieldsHint: 'Row field names, comma separated: title, section',
    contextShare: 'Context share',
    retrievalMode: 'Retrieval strategy',
    retrievalModeHint:
      'Semantic search loses on code and identifier queries; keyword search misses synonyms. Which one wins depends on the corpus - measure it.',
    modes: {
      vector: 'Semantic',
      keyword: 'Keyword',
      hybrid: 'Hybrid (RRF)',
    },
    evaluationFailed: 'Evaluation failed',
    perQueryHint: 'Retrieved chunks in rank order with similarity. Green: relevant, red: missed.',
    chunk: 'chunk',
    title: 'Retrieval',
    subtitle: 'Does your fine-tuned retriever actually retrieve better?',
    intro:
      'The platform trains both retrieval components — a bi-encoder and a cross-encoder. This is where you find out whether the one you trained is an improvement. Optionally an inference session answers from the retrieved chunks and the answer is scored against a reference (end to end).',
    corpus: 'Corpus',
    corpora: 'Corpora',
    createCorpus: 'Create corpus',
    deleteCorpus: 'Delete corpus',
    indexModelHub: 'Enter a Hugging Face ID…',
    indexModelRef: 'Hugging Face model ID',
    indexModelRefHint: 'In org/model form; file paths and URLs are not accepted.',
    deleteCorpusTitle: 'Delete the corpus {{name}}?',
    deleteCorpusBody:
      'The corpus is deleted permanently together with its chunks, indexes, embeddings, query sets and evaluations. This cannot be undone. The source dataset version is not deleted.',
    corpusDeleted: 'The corpus {{name}} was deleted.',
    corpusName: 'Corpus name',
    sourceVersion: 'Source dataset version',
    textField: 'Text field',
    textFieldHint: 'Which JSONL field holds the document text.',
    chunkSize: 'Chunk size',
    chunkSizeHint:
      'Characters per chunk. Larger chunks carry more context but dilute the embedding; smaller ones are sharper but may lose the answer across a boundary.',
    chunkOverlap: 'Chunk overlap',
    chunkOverlapHint:
      'Characters repeated between neighbouring chunks so an answer sitting on a boundary is not split away.',
    chunks: 'chunks',
    previewChunks: 'Chunk preview',
    previewChunksHint: 'Live result of the settings on the left. Nothing is saved.',
    avgChars: 'Avg. characters',
    tokensPerChunk: 'Tokens / chunk',
    sampledRows: 'Rows sampled',
    chars: 'chars',
    previewWarnings: {
      text_field_not_found:
        'No row carries this field, so the corpus would come out empty. Pick the right one:',
      text_field_missing_in_some_rows: 'Some rows have no text in this field; they are skipped.',
      no_chunks: 'These settings produce no chunks.',
      context_not_applied:
        'Context was requested but could not be added to any chunk: the fields are empty or the heading does not fit the chunk budget.',
      context_dominates:
        'Context takes up more than a third of the chunk. Repeating the same prefix pulls embeddings together and weakens semantic search.',
      overlap_over_half:
        'Overlap is more than half the chunk size: the index and the embedding cost roughly double.',
      overlap_ineffective:
        'The overlap of {{overlap}} characters is hardly applied: only {{percent}}% of the boundaries inside a document actually carry overlap. Overlap moves whole sentences, and your sentences are longer than the configured value; raise it or accept that chunks will not overlap.',
      overlap_clamped_by_context:
        'The context prefix shrinks the chunk budget, so the overlap was cut from {{overlap}} to {{applied}} characters.',
    },
    indexes: 'Indexes',
    createIndex: 'Index with a model',
    indexLabel: 'Label',
    indexLabelHint: 'What you call this index, e.g. "base model" or "v3 fine-tuned".',
    model: 'Embedding model',
    dimensions: 'Dimensions',
    embedded: 'Embedded',
    querySets: 'Query sets',
    createQuerySet: 'Create query set',
    fromDataset: 'Build from a dataset',
    fromDatasetHint:
      "Relevance is not written by hand: each question's relevant chunks are the corpus chunks of the text in its source-text column. That text must equal the text the corpus was built from (whitespace differences are ignored).",
    fromDatasetSplit: 'Split',
    fromDatasetSplitHint:
      'When measuring a fine-tuned model choose the test split: questions seen in training are answered from memory and inflate the score.',
    fromDatasetAllSplits: 'All splits',
    queryField: 'Question column',
    sourceField: 'Source-text column',
    referenceField: 'Reference-answer column (optional)',
    fromDatasetLimit: 'Maximum queries',
    fromDatasetCreated: 'Query set with {{used}} queries created',
    fromDatasetStats:
      '{{rows}} rows read · {{matched}} matched · {{unmatched}} unmatched · {{empty}} empty · {{used}} queries ({{documents}} documents)',
    querySetName: 'Query set name',
    queries: 'queries',
    queriesJson: 'Queries (JSON)',
    queriesJsonHint:
      'A list of {"query": "...", "relevant_chunk_ordinals": [12, 40], "reference_answer": "..."}. Ordinals must exist in this corpus; reference_answer is optional (end-to-end evaluations score the answer against it).',
    queriesJsonInvalid:
      'The queries are not valid JSON; nothing was sent. Check the brackets, commas and quotes.',
    answerSession: 'Answering session',
    answerSessionHint:
      'When set, the session answers each query from the top N retrieved chunks; queries with a reference answer are scored (ROUGE-L, exact match).',
    noAnswerSession: 'No answers (retrieval only)',
    contextTopN: 'Chunks in context',
    contextTopNHint:
      '0: closed-book baseline without context. The question is asked with no retrieved chunks; with the same queries and scoring it shows what RAG adds.',
    answerMaxTokens: 'Answer (tokens)',
    systemPrompt: 'System prompt',
    systemPromptHint:
      'If empty: answer only from the context; say so when the answer is not there.',
    endToEnd: 'end to end',
    answerColumn: 'Answer ROUGE-L (norm.)',
    answers: {
      support: 'Source support (mean)',
      supportShort: 'Source support {{value}}',
      unsupportedNumbers: 'Answers with numbers not in the sources',
      unsupportedNumbersList: 'Numbers not in the sources: {{numbers}}',
      groundingHint:
        'Source support: the share of the answer’s content words that appear in the chunks given to the model. Number not in the sources: a number in the answer that appears in none of the chunks. Both are word-level checks, not meaning checks; read the flagged answers.',
      groundingHintClosedBook:
        'In closed book the model saw no chunks; the answer was still checked against the first {{count}} retrieved chunks. Low support and numbers not in the sources show the answer disagrees with the corpus.',
      title: 'Answer quality',
      description:
        '{{scored}}/{{queries}} queries scored against a reference · {{model}} · {{topN}} chunks in context',
      descriptionClosedBook:
        '{{scored}}/{{queries}} queries scored against a reference · {{model}} · closed book (no context)',
      rougeL: 'ROUGE-L',
      rougeLNormalized: 'ROUGE-L (normalized)',
      exactMatchNormalized: 'Exact match (normalized)',
      normalizedShort: 'norm.',
      exactMatch: 'Exact match',
      latencyP50: 'Latency p50 (ms)',
      latencyP95: 'Latency p95 (ms)',
      failed: 'Unanswered queries',
      tokens: 'Mean answer (tokens)',
    },
    modelAnswer: 'Model answer',
    referenceAnswer: 'Reference answer',
    answerError: 'No answer was generated',
    noReference: 'No reference; not scored.',
    evaluate: 'Evaluate',
    evaluations: 'Evaluations',
    topK: 'Top K',
    reranker: 'Reranker (optional)',
    rerankerHint:
      'A cross-encoder reorders the candidates. Measuring it separately answers whether the extra cost is worth it.',
    rerankTopN: 'Candidates to rerank',
    noReranker: 'None (retrieval order only)',
    rerankTopNHint:
      'Cannot be smaller than top K. On the legal corpus 30 candidates were measured: hit@5 0.898 → 0.968.',
    reranked_one: 'reranked · {{count}} candidate',
    reranked_other: 'reranked · {{count}} candidates',
    compare: 'Compare two evaluations',
    metric: 'Metric',
    baseline: 'Baseline',
    candidate: 'Candidate',
    delta: 'Delta',
    relative: 'Relative',
    runComparison: 'Compare',
    sameQuerySetRequired:
      'Both evaluations must use the same query set, or the numbers are not comparable.',
    statuses: {
      pending: 'Pending',
      running: 'Running',
      ready: 'Ready',
      failed: 'Failed',
      queued: 'Queued',
      completed: 'Completed',
      cancelled: 'Cancelled',
    },
    devices: {
      cuda: 'GPU',
      cpu: 'CPU',
      mps: 'Apple GPU',
    },
    deviceHint: 'Device the embedding and reranking ran on',
    cancel: 'Cancel job',
    cancelPending: 'Cancelling…',
    cancelIndexTitle: 'Cancel indexing?',
    cancelIndexDescription:
      'The running embedding container is stopped. No new vectors are written; the index keeps its previous vectors.',
    cancelEvaluationTitle: 'Cancel the evaluation?',
    cancelEvaluationDescription:
      'The running container is stopped and no result is written. You can start the same measurement again later.',
    cancelConsequence: 'A queued job is cancelled at once; a running one stops within seconds.',
    emptyTitle: 'No corpus yet',
    emptyBody: 'Create a corpus from a validated dataset version to start measuring retrieval.',
    notServing:
      'This is for measurement and development, not serving: the search endpoint is only reachable through the Akort API, with permission. Answers are generated in end-to-end evaluations and in chat with documents, by the inference session you pick.',
    perQuery: 'Per query',
    retrieved: 'Retrieved',
    expected: 'Expected',
    hit: 'Hit',
    miss: 'Miss',
    notMeasured: 'Not measured',
    measuredAtK: 'measured at top_k={{k}}',
    comparedAtK: 'top_k is below 10, so nDCG and MRR are compared at @{{k}}.',
    noPrefix: 'none',
    embedding: {
      title: 'Index details: {{label}}',
      description:
        'How the vectors were produced. Scores of two indexes are comparable only if these match.',
      pickHint: 'Click an index to see how its vectors were produced.',
      notRecorded:
        'This index does not record how its vectors were produced (built before this was measured, or not built yet).',
      normalized: 'Normalized vectors',
      prefixPolicy: 'Prefix policy',
      prefixPolicies: {
        e5: 'e5 prefixes ("passage: " / "query: ")',
        none: 'No prefix',
      },
      passagePrefix: 'Chunk prefix',
      queryPrefix: 'Query prefix',
      maxSeqLength: 'Model max sequence length (tokens)',
      truncated: 'Truncated chunks',
      truncatedValue: '{{truncated}} of {{total}} ({{percent}})',
      seenFraction: 'Average share of a chunk the model saw',
      truncatedWarning:
        'Some chunks are longer than the model can read: their ends never enter the embedding. Use smaller chunks or a model with a longer context.',
    },
  },
  inference: {
    rag: {
      support: 'Source support {{value}}',
      unsupportedNumbers:
        'Numbers not in the sources: {{numbers}} — compare the answer with the sources',
      title: 'Chat with documents',
      description:
        'When a RAG index is selected, each message retrieves relevant chunks from it and adds them to the prompt; the sources appear under the answer. The prompt is the same as in RAG evaluation.',
      corpus: 'Corpus',
      off: 'Off (model only)',
      index: 'Index',
      indexHint:
        'The query is embedded by an embedding session serving the model that built the index; if there is none, the chat offers to prepare one.',
      mode: 'Retrieval',
      modes: {
        hybrid: 'Hybrid (vector + keyword)',
        vector: 'Vector only',
        keyword: 'Keyword only',
      },
      topK: 'Retrieved chunks',
      topKHint: 'Number of chunks put into the prompt. The best measured value is 5.',
      rerank: 'Rerank',
      rerankHint:
        'Candidates are scored by a reranking model (e.g. bge-reranker-v2-m3); a ready reranking session is required. Best measured setup: hybrid retrieval + reranking 30 candidates.',
      rerankTopN: 'Candidates to rerank',
      sources_one: '{{count}} source',
      sources_other: '{{count}} sources',
      needEmbed:
        'No ready embedding session serves this index’s model ({{model}}). Send the message again once it is ready.',
      needRerank: 'No ready reranking session. Prepare one or turn reranking off.',
      prepareEmbed: 'Prepare the embedding session',
      prepareRerank: 'Prepare the reranking session',
      embedName: 'Chat with documents · embedding',
      rerankName: 'Chat with documents · reranking',
      preparing:
        'The session is queued. Send the message again once the Sessions page shows it ready.',
      cannotPrepare:
        'This index’s model was not found in the catalog; open the embedding session from the Sessions page.',
    },
    pooling: {
      embedTitle: 'Embedding check',
      embedDescription:
        'This session does not generate text; it turns text into vectors. See the cosine similarity between two texts.',
      embedFirst: 'First text',
      embedSecond: 'Second text',
      embedRun: 'Compute similarity',
      rerankTitle: 'Reranking check',
      rerankDescription:
        'This session does not generate text; it scores how relevant each document is to a question.',
      rerankFirst: 'Question',
      rerankSecond: 'Documents',
      rerankRun: 'Score documents',
      similarity: 'Cosine similarity: {{value}}',
      dimensions: 'Vector size: {{count}}',
      usedBy:
        'Chat with documents uses this session: the query embedding or the candidate scores come from here.',
      oneLineEach: 'One document per line.',
    },
    probe: {
      title: 'Instruction-following probe',
      description:
        'A fixed probe set is sent to the session: language ("Answer only in English."), format (bullets, numbered list, JSON, uppercase, prefix) and length instructions; some in the system prompt, some in the user message. Every answer is checked with an explicit rule.',
      howItWorks:
        '12 requests go one by one at temperature 0; the same model gives the same result. Language is told apart by counting common words. Probe the base model and the fine-tuned model with the same set and compare.',
      start: 'Start probe',
      started: 'Probe queued',
      empty: 'No probe on this session yet.',
      running: 'Probe running: {{done}}/{{total}}',
      summary:
        'Followed {{passed}}/{{total}} instructions · in the system prompt {{system}} · in the user message {{user}}',
      passed: 'Followed',
      failed: 'Not followed',
      noAnswer: 'No answer',
      compareTitle: 'Probes in this project',
      compareHint:
        'The same probe set on different sessions: see the base and the fine-tuned model side by side.',
      columns: {
        probe: 'Probe',
        answer: 'Answer',
        verdict: 'Result',
        model: 'Model',
        score: 'Total',
        when: 'Date',
      },
      categories: {
        language: 'Language',
        format: 'Format',
        length: 'Length',
      },
      placements: {
        system: 'system prompt',
        user: 'user message',
      },
    },
    relaunch: 'Prepare again with the same settings',
    relaunched: 'A new session with the same settings was queued',
    queue: {
      position: 'Position {{position}} in the queue',
      starting: 'Start job is running',
      behind: 'running ahead: {{running}}',
      kinds: {
        training: 'training',
        session_start: 'session start',
        evaluation: 'evaluation',
        export: 'export',
        rag_index: 'RAG indexing',
        rag_evaluation: 'RAG evaluation',
        other: 'another job',
      },
    },
    capacity: {
      title: 'Memory capacity',
      description:
        'With this engine (transformers) every session is a separate process and a full copy of the model; it reserves no share. A new session is refused if it does not fit in the measured free memory.',
      sessions: 'Open sessions: {{count}} · estimated memory {{estimate}}',
      host: 'Measured free memory {{available}} / {{total}} · system reserve {{reserve}} · swap {{swap}} · measured {{time}}',
      tight:
        'Free memory is close to the system reserve: a new session may be refused. Stop a session you are not using.',
      swapping:
        'Swap use is high ({{swap}}): part of the memory has been moved to disk. If pages of open sessions are swapped out too, generation slows down. Close sessions and apps you are not using.',
      notMeasured:
        'Free memory was not measured (no or stale host worker heartbeat). Without a measurement no memory check is made.',
    },
    title: 'Inference',
    subtitle: 'Open a model in a session: try it, measure it, report on it.',
    notServing:
      'For development: a session stays open for a limited time, its endpoint sits behind the Akort API, and it is not served to organisations.',
    unsupported: 'Inference sessions cannot be opened on this installation',
    unsupportedReason:
      'The demo (mock) provider does not load a real model. NVIDIA needs local-docker (vLLM); a Mac needs local-process (transformers).',
    noProject: 'Select a project to see its sessions.',
    newSession: 'New session',
    sessions: 'Sessions',
    empty: 'No sessions yet',
    emptyHint:
      'Open a base model or a model version you trained; try it in the chat, measure its capacity, run evaluation suites against it.',
    remaining: '{{minutes}} min left',
    expired: 'expired',
    engines: {
      vllm: 'vLLM',
      'tensorrt-llm': 'TensorRT-LLM',
      llama_cpp: 'llama.cpp',
      transformers: 'transformers',
      pooling: 'sentence-transformers',
      none: 'no engine',
    },
    engineReasons: {
      requested: 'chosen by hand',
      only_engine: 'the only engine on this installation',
      adapter_weights: 'automatic: base + LoRA is served by vLLM only',
      vllm_settings: 'automatic: a vLLM-specific setting was chosen',
      measured:
        'automatic, by measurement: at {{concurrency}} requests vLLM {{vllm}}, TensorRT-LLM {{trt}} tokens/s',
      not_measured: 'automatic: this model was not measured on both engines, vLLM',
      gguf_weights: 'GGUF weights are served only by llama.cpp',
    },
    statuses: {
      queued: 'Queued',
      starting: 'Loading',
      ready: 'Ready',
      stopping: 'Stopping',
      stopped: 'Stopped',
      failed: 'Failed',
    },
    columns: {
      name: 'Session',
      model: 'Model',
      engine: 'Engine',
      status: 'Status',
      memory: 'Memory share',
      remaining: 'Time left',
      created: 'Created',
    },
    memory: {
      title: 'Memory share',
      unified:
        'Unified memory: the combined share of sessions cannot exceed the ceiling; the operating system and the platform use the same pool.',
      discrete: 'Discrete GPU: the share is a fraction of GPU memory.',
      used: 'Share reserved for open sessions: {{used}} (ceiling {{cap}}).',
      hint: 'While a session is open, later jobs start with that much less memory; at least {{min}} must remain for a job.',
    },
    form: {
      title: 'Open an inference session',
      description:
        'The model is loaded inside an engine and stays open until it expires. Engine settings are allow-listed; free-form flags cannot be entered.',
      name: 'Session name',
      namePlaceholder: 'e.g. qwen turkish trial',
      source: 'Source',
      sources: {
        base_model: 'Base model',
        model_version: 'Model version',
      },
      baseModel: 'Base model',
      modelVersion: 'Model version',
      versionHint:
        "The version's checkpoint is loaded on top of its base model (LoRA or full weights).",
      weights: 'Weights',
      weightChoices: {
        auto: 'Automatic',
        adapter: 'Base + LoRA',
        merged: 'Merged',
      },
      weightsMergedReady:
        'A {{target}} export is ready ({{date}}). Automatic serves it: LoRA is not applied at runtime, concurrent requests are faster and the base model does not have to be downloaded.',
      weightsNoMerged:
        'This version has no merged export; the session opens the base model + LoRA. For faster serving under concurrent requests, export the version as Merged safetensors or vLLM-ready.',
      weightsOpenVersion: 'Open version',
      engine: 'Engine',
      engineChoices: {
        auto: 'Automatic',
        vllm: 'vLLM',
        'tensorrt-llm': 'TensorRT-LLM',
      },
      engineHint:
        'Automatic: if this model was capacity-measured on both engines with the same weights, TensorRT-LLM is chosen only when it is at least 5% faster; otherwise, and without measurements, vLLM.',
      engineTrtNote:
        'TensorRT-LLM serves a full model: a LoRA version needs a merged export. The advanced vLLM settings have no counterpart on this engine and are hidden.',
      noBaseModels:
        'The catalog has no base model that can be served in a session (text generation).',
      noVersions: 'This project has no text-generating model version.',
      inferenceOnly: 'vLLM only',
      ggufNote:
        'This is a GGUF model ({{quantization}}, {{size}}): the session opens with llama.cpp. The memory share is computed from the file size and the KV cache; vLLM settings do not apply. Concurrent requests are llama.cpp slots; each request can use the full context length.',
      ggufNoImage:
        'There is no llama.cpp engine on this machine to open this GGUF model. Build the image on the GPU node: make build-inference-llamacpp.',
      ggufNoBinary:
        'llama-server was not found on this machine to open this GGUF model. On a Mac install it with brew install llama.cpp or set LLAMA_SERVER_BIN in .env, then restart the host worker.',
      addLocalModel: 'Add a local model (GGUF or Hugging Face folder) to the catalog',
      inferenceOnlyHint:
        'This model is served with vLLM only (NVIDIA, local-docker). This installation uses transformers.',
      preset: 'Preset',
      presets: {
        default: 'Default',
        'spark-qwen36-nvfp4': 'DGX Spark · Qwen3.6-35B-A3B NVFP4',
      },
      presetSource: 'Source: {{source}}',
      presetModel:
        'This preset was written for {{model}}; its flags may not suit the selected model.',
      poolingNote:
        'This is an embedding / reranking model: the session does not generate text; it returns vectors or scores with sentence-transformers (the same library as the RAG index). Context, memory share and parallelism settings do not apply. Chat with documents uses this session.',
      transformersNote:
        'This installation uses the transformers engine (Mac): memory share, prefix caching and parallelism settings do not apply; requests are processed one at a time.',
      maxModelLen: 'Context length (tokens)',
      maxModelLenHint:
        'The most tokens the model sees at once: system prompt + the whole conversation + the answer. Larger values need more KV cache memory.',
      ttl: 'Lifetime (minutes)',
      ttlHint:
        'The session stops on its own and frees its memory when it expires (at most {{max}} min).',
      memoryShare: 'Memory share',
      memoryShareHint:
        'The share of GPU memory the engine reserves (weights + KV cache). Share left for jobs with this session open: {{left}} (a job needs at least {{min}}). If you leave the slider alone, the share is raised automatically when the model needs more.',
      memoryOverbooked:
        'Not enough share left: at most {{room}} after open sessions (ceiling {{cap}}).',
      memoryOverbookedJobs:
        'Not enough share left: at most {{room}} after open sessions and the memory running jobs reserve ({{jobs}}).',
      maxNumSeqs: 'Concurrent sequences',
      maxNumSeqsHint:
        'How many requests the engine processes at once. Higher raises total throughput; each sequence takes a share of the KV cache.',
      kvCacheDtype: 'KV cache type',
      kvCacheDtypeHint:
        'fp8 halves the cache memory per token: a longer context or more requests fit in the same memory, accuracy may drop slightly.',
      dtype: 'Data type',
      dtypeHint:
        'The number type weights are computed in. Automatic: the model’s stored type. float16 is only for older GPUs without bfloat16.',
      auto: 'Automatic',
      advanced: 'Advanced engine settings',
      advancedHint: 'Each field maps to a known vLLM flag; the container checks the list as well.',
      trustRemoteCode: 'Run code from the model repository (trust_remote_code)',
      trustRemoteCodeHint:
        'Only for models you trust: Python code from the repository is executed.',
      prefixCaching: 'Prefix caching',
      prefixCachingHint:
        'Requests sharing the same beginning (e.g. a long system prompt) reuse its computation; time to first token drops.',
      chunkedPrefill: 'Chunked prefill',
      chunkedPrefillHint:
        'Long prompts are processed in pieces, so one long prompt does not stall answer generation for other requests.',
      languageModelOnly: 'Language model only',
      languageModelOnlyHint:
        'Skips the vision encoder of a multimodal model; frees room for the KV cache.',
      enforceEager: 'Do not use CUDA graphs (eager)',
      enforceEagerHint:
        'Faster start-up and less memory, slightly slower generation. Use it when memory is tight or while debugging.',
      attentionBackend: 'Attention kernel',
      attentionBackendHint:
        'The GPU kernel that computes attention. Automatic: the engine picks one for the hardware; change it only if a kernel fails.',
      moeBackend: 'MoE kernel',
      moeBackendHint:
        'The kernel that runs the expert layers of mixture-of-experts models. It has no effect on dense models.',
      reasoningParser: 'Reasoning parser',
      reasoningParserHint:
        'Separates the reasoning text of thinking models (Qwen3, DeepSeek-R1) from the answer; the chat shows it apart.',
      toolCallParser: 'Tool-call parser',
      toolCallParserHint:
        'Turns the model’s tool (function) calls into the OpenAI format; pick the one for the model family.',
      autoToolChoice: 'Automatic tool choice',
      autoToolChoiceHint:
        'When a request defines tools, the model may call them on its own. Needs a tool-call parser.',
      prepare: 'Prepare',
      preparedHint: 'The session is being prepared in the background; follow it in the list.',
      sameModel: 'This model is already in an open session',
      sameModelHint:
        'A second copy of the same model doubles the memory and does not speed anything up: in vLLM one session already serves concurrent requests, on a Mac both copies share the same GPU. Click to use the existing session; you can still open a new one if you need different settings (e.g. context length).',
      submit: 'Prepare and open',
      started: 'Session queued',
      shareRaised: 'The memory share was raised to {{share}} for this model.',
    },
    detail: {
      relaunched: 'A new session with the same settings was queued',
      back: 'Sessions',
      evaluate: 'Evaluate',
      report: 'Report (zip)',
      stop: 'Stop',
      stopRequested: 'Stop requested',
      delete: 'Delete',
      deleteTitle: 'Delete session',
      deleteDescription:
        'The session record is deleted. Evaluations run against it and its capacity measurement records are kept; the measurements no longer show on this page and can be read from the API (/v1/inference/benchmarks).',
      deleted: 'Session deleted',
      queued: 'The session is in the GPU queue; it starts when the job ahead of it finishes.',
      starting: 'Loading the model. Large models can take a few minutes.',
      notReady: 'The session is not ready; the chat opens once it is.',
      failed: 'Session failed',
      model: 'Model',
      engine: 'Engine',
      servedName: 'Model name (API)',
      weights: 'Weights',
      weightKinds: {
        merged: 'Merged export',
        lora: 'Base + LoRA',
        full: 'Full-model checkpoint',
      },
      memory: 'Memory share',
      memoryNone: 'not reserved',
      loadSeconds: 'Load time',
      seconds: '{{seconds}} s',
      remaining: 'Time left',
      readyAt: 'Ready at',
      expiresAt: 'Expires',
      ttl: 'Lifetime',
      minutes: '{{minutes}} min',
      config: 'Engine settings',
      logs: 'Engine output',
      logsLive: 'Last lines; refreshed every few seconds.',
      noLogs: 'No output yet.',
      tabs: {
        check: 'Check',
        playground: 'Chat',
        probe: 'Instruction probe',
        benchmark: 'Capacity',
        access: 'API access',
        engine: 'Engine',
      },
    },
    playground: {
      title: 'Chat',
      hint: 'The conversation is kept in this browser tab; it is not saved on the server or summarized. All of it is sent with every message; the engine errors when the context is full.',
      settings: 'Generation settings',
      settingsHint:
        'There is no Save button: every change applies from the next message on and is kept in this tab. Earlier answers do not change.',
      system: 'System prompt',
      systemChanged:
        'The system prompt changed in the middle of this conversation. The new prompt goes with the next message, but earlier answers stay in the history and are sent again with every request; the model may keep the old pattern. For a clean comparison start a new conversation with Clear.',
      systemPlaceholder: 'e.g. Answer only in Turkish.',
      systemHint:
        'The instruction the model follows in every answer (role, language, format). It is put at the start of the conversation on every message and uses context. Small models (≈3B and below) follow language and format instructions unreliably; repeat the instruction in the message. Fine-tuned models trained without system prompts may ignore it too.',
      message: 'Message',
      placeholder: 'Ask something…',
      sendHint: '⌘/Ctrl + Enter to send',
      send: 'Send',
      stop: 'Stop',
      clear: 'Clear',
      maxTokens: 'Max tokens',
      maxTokensHint:
        'The longest a single answer may be. The whole conversation + the answer must fit in the session context ({{max}} tokens).',
      temperature: 'Temperature',
      temperatureHint:
        '0: the most likely token at every step; consistent, repeatable answers. ~0.7: balanced. 1 and above: more varied, more risk of made-up content.',
      topP: 'Top-p',
      topPHint:
        'The model picks only among the most likely tokens whose probabilities add up to p. 1: no top-p limit. No effect at temperature 0; usually only one of the two is tuned.',
      help: {
        title: 'What do these settings do?',
        token:
          'Token: a piece the model splits text into. A word is usually 1-3 tokens; Turkish text takes more tokens than English.',
        context:
          'Context: the total tokens the model sees at once. The system prompt, the whole conversation and the answer to generate must fit. This session has {{max}} tokens, set when it was opened.',
        memory:
          'The model does not remember earlier messages by itself: the whole conversation is sent again with every request. As it grows the context fills up and answers slow down. It is not summarized; when full, start a new conversation with Clear.',
        sampling:
          'At each step the model produces probabilities for the next token. Temperature sharpens (low) or flattens (high) this distribution; top-p cuts off the unlikely tail. Use low values for facts and code, high values for brainstorming. Settings not shown here come from the model’s own generation config (generation_config.json): Qwen2.5 applies top_k 20 and a repetition penalty of 1.1 to every request.',
        stats:
          'The numbers under an answer: time to first token (TTFT: from sending to the first piece), generated tokens and streaming rate (tokens/s). Timings are measured in the browser through the platform’s proxy and include network latency.',
      },
      you: 'You',
      assistant: 'Model',
      reasoning: 'Reasoning',
      empty: 'The model is ready. Write a message.',
      cancelled: 'Answer stopped.',
      stats: 'first token {{ttft}} ms · {{tokens}} tokens · {{rate}} tokens/s',
      context: 'context {{used}} / {{max}} tokens',
      contextNearFull: 'The context is almost full: start a new conversation with Clear.',
      overflowHint:
        'If the conversation exceeded the context, start a new one with Clear or lower max tokens. Your message was put back in the input box.',
    },
    benchmark: {
      title: 'Capacity measurement',
      description:
        'How does total throughput change as concurrency grows? Batching gains less on MoE models than on dense ones; capacity is planned from this measurement, not from estimates (DGX Spark runbook, phase 5).',
      transformersNote:
        'The transformers engine processes requests one at a time; concurrency does not raise throughput. Real capacity is measured with vLLM.',
      levels: 'Concurrency levels',
      requests: 'Requests per level',
      inputTokens: 'Prompt (tokens, approx.)',
      outputTokens: 'Answer (tokens)',
      sharedPrefix: 'Shared prefix',
      sharedPrefixHint:
        'When on, every prompt starts the same and prefix caching improves the result. Off: every request differs from the start (worst case).',
      tooLong: "Prompt + answer exceed the session's context length ({{max}} tokens).",
      start: 'Start measurement',
      running: 'Measuring…',
      started: 'Measurement queued',
      history: 'Measurements',
      empty: 'No measurements for this session yet.',
      result: 'Result',
      config: 'concurrency {{levels}} · {{requests}} requests · ~{{input}}→{{output}} tokens',
      measuredTokens: 'Measured prompt average: {{tokens}} tokens',
      chartTitle: 'Total output throughput (tokens/s) by concurrency',
      chartUnit: 'tokens/s',
      errors: 'First errors',
      statuses: {
        queued: 'Queued',
        running: 'Measuring',
        completed: 'Completed',
        failed: 'Failed',
      },
      columns: {
        concurrency: 'Concurrency',
        succeeded: 'Succeeded',
        ttft: 'First token p50 / p95 (ms)',
        latency: 'Latency p50 / p95 (ms)',
        decode: 'Per stream (tokens/s)',
        total: 'Total (tokens/s)',
        speedup: 'vs 1',
      },
    },
    access: {
      title: 'OpenAI-compatible endpoint',
      description:
        "The endpoint sits behind the Akort API; the engine's port is never exposed. Authentication: an API token ({{scope}} scope).",
      tokenHint:
        'Create an API token in Settings and put it in the AKORT_API_TOKEN environment variable. The token is not shown on this page.',
      tokensLink: 'API tokens',
      python: 'Python (openai)',
      pythonHttpx: 'Python (httpx)',
      poolingLimits:
        'Supported endpoints: /embeddings (embedding session), /rerank (reranking session), /models. The model field is pinned to the session’s model; at most 256 texts per request, 16,000 characters each.',
      copy: 'Copy',
      copied: 'Copied',
      copyFailed: 'Could not copy; select the text manually.',
      limits:
        "Supported endpoints: /chat/completions, /completions, /models. The model field is pinned to the session's model; max_tokens cannot exceed the context length.",
    },
  },

  insights: {
    nav: {
      main: 'Main navigation',
      sections: {
        data: 'Data',
        experiment: 'Experiments',
        model: 'Models',
        admin: 'Administration',
      },
      compare: 'Compare',
      toggleAdmin: 'Show or hide administration',
      runningBadge_one: '{{count}} run in progress',
      runningBadge_other: '{{count}} runs in progress',
      pendingBadge_one: '{{count}} approval pending',
      pendingBadge_other: '{{count}} approvals pending',
      allProjects: 'All projects',
      project: 'Project',
      expand: 'Expand menu',
      collapse: 'Collapse menu',
      openMenu: 'Open menu',
    },
    modelsView: {
      label: 'Model view',
      byModel: 'By model',
      allVersions: 'All versions',
    },
    metric: {
      primary: 'Primary metric',
      notMeasured: 'not measured',
      lowerIsBetter: 'lower is better',
      higherIsBetter: 'higher is better',
    },
    roadmap: {
      title: 'Five steps to your first model',
      progress: '{{done}} of 5 done',
      hide: 'Hide',
      show: 'Show the first-model roadmap',
      completeTitle: 'All five steps are done in this project',
      completeBody: 'Keep iterating: start a new run or compare the ones you have.',
      states: { done: 'Done', current: 'Next step', locked: 'Waiting' },
      steps: {
        project: {
          title: 'Project',
          done: 'Active project: {{name}}',
          todo: 'Projects keep data, runs and models apart.',
          cta: 'Create a project',
          locked: 'Needs a project first',
        },
        data: {
          title: 'Dataset',
          done_one: '{{count}} ready dataset',
          done_other: '{{count}} ready datasets',
          todo: 'Upload a file. Training starts only from a validated (ready) version.',
          pendingValidation: 'Datasets exist, but none has a ready version yet. Check validation.',
          cta: 'Create a dataset',
          ctaValidation: 'Check datasets',
          locked: 'Needs a project first',
        },
        train: {
          title: 'Training',
          done_one: '{{count}} completed run',
          done_other: '{{count}} completed runs',
          todo: 'Start a run on a ready dataset.',
          cta: 'Start training',
          locked: 'Needs a ready dataset first',
        },
        evaluate: {
          title: 'Evaluation',
          done_one: '{{count}} completed evaluation',
          done_other: '{{count}} completed evaluations',
          todo: 'Measure the model on a held-out set before you trust it.',
          cta: 'Go to evaluations',
          locked: 'Needs a completed run first',
        },
        export: {
          title: 'Export',
          done_one: '{{count}} completed export',
          done_other: '{{count}} completed exports',
          todo: 'Export a model version (GGUF, Ollama, zip…) to use it outside the lab.',
          noVersion: 'Exports need a model version. Name the output model when you start a run.',
          cta: 'Choose a version',
          ctaNoVersion: 'Go to runs',
          locked: 'Needs an evaluation first',
        },
      },
    },
    dashboard: {
      subtitle: 'What needs you now in this project',
      running: 'Running now',
      runningEmpty: 'Nothing is running.',
      queue: 'Queue: {{count}}',
      attention: 'Needs attention',
      allClear: 'All clear. Nothing needs your attention.',
      failedRuns_one: '{{count}} run failed in the last {{days}} days',
      failedRuns_other: '{{count}} runs failed in the last {{days}} days',
      showFailed: 'Show failed runs',
      pendingApprovals_one: '{{count}} approval is waiting for a second person',
      pendingApprovals_other: '{{count}} approvals are waiting for a second person',
      openApprovals: 'Open approvals',
      orphaned_one: '{{count}} job lost its worker',
      orphaned_other: '{{count}} jobs lost their worker',
      openInfrastructure: 'Open infrastructure',
      diskOver: 'Disk is over the threshold. New jobs are rejected.',
      diskNear: 'Disk is {{points}} points below the threshold',
      diskDetail: '{{used}} used · threshold {{threshold}} · checkpoints {{checkpoints}}',
      checkpointHint: 'Largest deletable checkpoints (open the run, then the Checkpoints tab):',
      checkpointRow: '{{size}} in {{count}} checkpoints',
      recentRuns: 'Recent runs',
      bestResults: 'Best result per template',
      bestResultsHint: 'Last 30 days, ranked by each template’s primary metric',
      bestEmpty: 'No measured result in the last 30 days.',
      inventory: 'In this project',
      machine: 'Machine',
      promoted: 'Promoted',
      gpuHours: 'GPU hours',
      unknownError: 'No error message was recorded.',
    },
    runs: {
      status: 'Status',
      template: 'Template',
      allStatuses: 'All statuses',
      allTemplates: 'All templates',
      selectRun: 'Select {{name}}',
      selectionFull: 'Up to 5 runs can be compared at once.',
      selected_one: '{{count}} run selected',
      selected_other: '{{count}} runs selected',
      compareSelected_zero: 'Select at least 2 runs to compare',
      compareSelected_one: 'Select one more run to compare',
      compareSelected_other: 'Compare {{count}} runs',
      clearSelection: 'Clear',
    },
    compare: {
      runCount_one: '{{count}} run',
      runCount_other: '{{count}} runs',
      pickTitle: 'Pick runs to compare',
      pickBody:
        'Choose 2 to 5 completed runs. Parameters, curves and “is the difference real?” appear side by side.',
      pickEmpty: 'No completed runs in this project yet.',
      pickRecent: 'The 20 most recent completed runs',
      onlyDifferences: 'Only differences',
      identicalHidden_one: '{{count}} identical parameter hidden',
      identicalHidden_other: '{{count}} identical parameters hidden',
      noDifferences: 'All parameters are identical.',
      systemMetrics: 'System metrics',
      systemMetricsHint: 'Runtime, throughput, FLOPs, epoch: counters, not quality.',
      curves: 'Charts',
    },
    exports: {
      version: 'Model version',
      unknownVersion: 'Unknown version',
      size: 'Size',
      download: 'Download',
      downloadFile: 'Download {{name}}',
      folderOutput: 'Folder output, see details',
      failureDetails: 'Details',
      usage: 'How to use',
      usageHint: 'Download the files into one folder, then run:',
      copy: 'Copy command',
      copied: 'Command copied',
    },
    shortcuts: {
      title: 'Keyboard shortcuts',
      subtitle: 'Shortcuts work anywhere outside text fields.',
      search: 'Search shortcuts',
      empty: 'No shortcut matches.',
      open: 'Keyboard shortcuts',
      palette: 'Open the command palette',
      help: 'Show this list',
      close: 'Close a dialog',
      goTo: 'Go to {{page}}',
      labelChoose: 'Choose a label',
      labelSave: 'Save and go to the next task',
      labelMove: 'Previous or next task',
      groups: {
        general: 'General',
        navigation: 'Navigation',
        labeling: 'Labeling workspace',
      },
    },
    rag: {
      previewEmptyTitle: 'Pick a dataset version to preview',
      previewEmptyBody: 'Chunks are computed live from the settings on the left; nothing is saved.',
    },
    hardware: {
      unsupported: 'Not supported',
      unsupportedHint: 'Blocked by a missing capability on this hardware, not by memory.',
    },
    login: {
      language: 'Interface language',
    },
    datasets: {
      rows_one: '{{count}} row',
      rows_other: '{{count}} rows',
    },
  },
  audit: {
    objectType: 'Object type',
    allActions: 'All actions',
    allObjects: 'All object types',
    noRecords: 'no records',
    actions: {
      auth: {
        login: 'Sign in',
        login_failed: 'Failed sign-in',
        logout: 'Sign out',
        token_refresh: 'Session refresh',
        login_rate_limited: 'Sign-in rate limit exceeded',
        refresh_reused: 'Used session token replayed (all sessions signed out)',
        mfa_failed: 'Wrong two-step verification code',
        mfa_locked: 'Two-step verification locked (too many wrong codes)',
        password_verify_failed:
          'Wrong current password in a session (password change or two-step verification)',
      },
      inference_session: {
        start: 'Inference session started',
        stop: 'Inference session stopped',
        delete: 'Inference session deleted',
      },
      instruction_probe: {
        create: 'Instruction-following probe',
      },
      inference_benchmark: {
        create: 'Capacity benchmark started',
      },
      user: {
        create: 'User created',
        update: 'User updated',
        role_change: 'Role changed',
        delete: 'User deleted',
        password_change: 'Password changed (sessions signed out)',
        mfa_enable: 'Two-step verification turned on',
        mfa_disable: 'Two-step verification turned off',
        mfa_reset: 'Two-step verification reset by an admin',
        mfa_recovery_codes: 'New recovery codes generated',
      },
      project: {
        create: 'Project created',
        update: 'Project updated',
        delete: 'Project deleted',
        archive: 'Project archived',
        unarchive: 'Project restored from archive',
        governance_update: 'Governance settings changed',
        member_add: 'Project member added',
        member_remove: 'Project member removed',
        member_role_change: 'Project role changed',
        access_denied: 'Project access denied',
      },
      dataset: {
        datasheet_update: 'Datasheet updated',
        create: 'Dataset created',
        upload: 'Dataset uploaded',
        delete: 'Dataset deleted',
        classification_change: 'Classification changed',
        download_url: 'Dataset download link',
        import: 'Dataset imported',
        preview: 'Restricted data preview',
        restricted_access: 'Restricted data access',
      },
      hyperparameter_sweep: {
        create: 'Hyperparameter sweep started',
        update: 'Sweep ranking metric changed',
        cancel: 'Sweep cancelled',
        delete: 'Sweep deleted',
      },
      training_job: {
        create: 'Training started',
        cancel: 'Training cancelled',
        resume: 'Training resumed',
        retry: 'Training retried',
        delete: 'Training deleted',
      },
      checkpoint: {
        delete: 'Checkpoint deleted',
      },
      storage: {
        purge_unregistered: 'Unregistered checkpoint objects purged',
      },
      model_version: {
        declarations_update: 'Model declarations updated',
        dossier_export: 'Dossier downloaded',
        create: 'Model version created',
        promote: 'Model promoted',
        promote_override: 'Forced promotion',
        archive: 'Model archived',
        delete: 'Model deleted',
        status_change: 'Status changed',
      },
      export: {
        create: 'Export started',
        cancel: 'Export cancelled',
        delete: 'Export deleted',
      },
      artifact: {
        download_url: 'Artifact download link',
      },
      evaluation: {
        create: 'Evaluation started',
        cancel: 'Evaluation cancelled',
      },
      evaluation_suite: {
        delete: 'Evaluation suite deleted (with its runs and results)',
      },
      label_project: {
        create: 'Labeling project created',
        export: 'Labels exported',
        import: 'Labels imported',
      },
      credential: {
        set: 'Credential saved',
        clear: 'Credential cleared',
        test: 'Credential test',
      },
      rag_corpus: {
        create: 'Corpus created',
        delete: 'Corpus deleted',
      },
      rag_index: {
        create: 'Retrieval index created',
        cancel: 'Retrieval indexing cancelled',
      },
      rag_query_set: {
        create: 'Query set created',
      },
      base_model: {
        import: 'Add model to catalog',
        delete: 'Remove local model from catalog',
      },
      local_model_upload: {
        start: 'Local model upload',
      },
      rag_evaluation: {
        create: 'Retrieval evaluation',
        cancel: 'Retrieval evaluation cancelled',
      },
      api_token: {
        create: 'API token created',
        revoke: 'API token revoked',
      },
      approval: {
        request: 'Approval requested',
        approve: 'Approval granted',
        reject: 'Approval rejected',
        cancel: 'Approval request cancelled',
      },
      audit: {
        export: 'Audit log exported',
        retention_purge: 'Retention purge',
      },
      webhook: {
        create: 'Webhook created',
        update: 'Webhook updated',
        delete: 'Webhook deleted',
      },
      role: {
        create: 'Custom role created',
        update: 'Custom role updated',
        delete: 'Custom role deleted',
      },
      permission: {
        denied: 'Permission denied',
      },
    },
    actionGroups: {
      base_model: 'Base models',
      local_model_upload: 'Local model uploads',
      auth: 'Authentication',
      user: 'Users',
      project: 'Projects',
      dataset: 'Datasets',
      training_job: 'Training',
      hyperparameter_sweep: 'Sweep',
      checkpoint: 'Checkpoints',
      model_version: 'Models',
      export: 'Exports',
      artifact: 'Artifacts',
      evaluation: 'Evaluations',
      label_project: 'Labeling',
      credential: 'Credentials',
      rag_corpus: 'Retrieval corpora',
      rag_index: 'Retrieval indexes',
      rag_evaluation: 'Retrieval evaluations',
      api_token: 'API tokens',
      approval: 'Approvals',
      audit: 'Audit',
      webhook: 'Webhooks',
      evaluation_suite: 'Test sets',
      inference_session: 'Inference sessions',
      inference_benchmark: 'Inference benchmarks',
      instruction_probe: 'Instruction probes',
      rag_query_set: 'Retrieval query sets',
      storage: 'Storage',
      permission: 'Permission denials',
      role: 'Roles',
    },
    objectTypes: {
      dataset: 'Dataset',
      dataset_version: 'Dataset version',
      training_job: 'Training job',
      hyperparameter_sweep: 'Hyperparameter sweep',
      checkpoint: 'Checkpoint',
      model_version: 'Model version',
      export: 'Export',
      export_job: 'Export job',
      model_version_file: 'Model file',
      project: 'Project',
      user: 'User',
      artifact: 'Artifact',
      evaluation: 'Evaluation',
      credential: 'Credential',
      rag_corpus: 'Retrieval corpus',
      rag_index: 'Retrieval index',
      rag_evaluation: 'Retrieval evaluation',
      label_project: 'Labeling project',
      api_token: 'API token',
      approval_request: 'Approval request',
      audit_log: 'Audit log',
      webhook: 'Webhook',
    },
    title: 'Audit Log',
    subtitle: 'Records cannot be changed',
    action: 'Action',
    actor: 'User',
    object: 'Object',
    result: 'Result',
    results: { success: 'Success', denied: 'Denied', error: 'Error' },
    ip: 'IP',
    userAgent: 'User agent',
    timestamp: 'Time',
    detail: 'Detail',
    since: 'From',
    until: 'To',
    emptyTitle: 'No records found',
    emptyBody: 'Try widening the filters.',
  },

  permissions: {
    users: {
      read: 'View users',
      manage: 'Manage users (create, roles, delete, MFA reset)',
    },
    roles: {
      read: 'View roles and the permission catalog',
      manage: 'Create and edit custom roles',
    },
    audit: {
      read: 'Read audit logs',
      export: 'Export audit logs',
    },
    credentials: {
      manage: 'Manage tokens and secrets',
    },
    webhooks: {
      manage: 'Manage webhooks',
    },
    catalog: {
      manage: 'Manage the base model catalog',
    },
    infrastructure: {
      read: 'View infrastructure, queue and hardware',
      operate: 'Operate infrastructure (orphaned storage cleanup)',
    },
    projects: {
      create: 'Create projects',
      read_all: 'Read every project',
    },
    governance: {
      manage: 'Organization-wide governance',
    },
    api_tokens: {
      use: 'Create own API tokens',
    },
    project: {
      read: 'Read the project',
      update: 'Update project details',
      archive: 'Archive and unarchive',
      delete: 'Delete the project',
      members: 'Manage members and project roles',
      governance: 'Two-person rule and quota',
    },
    dataset: {
      write: 'Upload and edit datasets',
      delete: 'Delete datasets and ready versions',
      restricted: 'View restricted data content',
    },
    labeling: {
      annotate: 'Annotate tasks',
      manage: 'Manage labeling projects',
    },
    training: {
      run: 'Start and cancel trainings and sweeps',
      delete: 'Delete trainings, sweeps and checkpoints',
    },
    evaluation: {
      run: 'Evaluations and test sets',
      delete: 'Delete test sets',
    },
    model: {
      write: 'Model versions and declarations',
      promote: 'Promote stages (production)',
      approve: 'Decide approval requests',
      delete: 'Archive model versions',
    },
    export: {
      run: 'Start exports',
      delete: 'Delete exports',
      publish: 'Publish to the Hugging Face Hub',
    },
    rag: {
      run: 'RAG indexes and evaluations',
    },
    inference: {
      run: 'Open and close inference sessions',
      use: 'Chat with and benchmark sessions',
    },
  },

  permissionResources: {
    users: 'Users',
    roles: 'Roles',
    audit: 'Audit',
    credentials: 'Credentials',
    webhooks: 'Webhooks',
    catalog: 'Model catalog',
    infrastructure: 'Infrastructure',
    projects: 'Projects',
    governance: 'Governance',
    api_tokens: 'API tokens',
    project: 'Project',
    dataset: 'Datasets',
    labeling: 'Labeling',
    training: 'Training',
    evaluation: 'Evaluation',
    model: 'Models',
    export: 'Exports',
    rag: 'RAG',
    inference: 'Inference',
  },

  rolesPanel: {
    title: 'Roles and permissions',
    description:
      'Built-in roles cannot be changed; you can define global or project roles for your organization.',
    create: 'New role',
    role: 'Role',
    descriptionColumn: 'Description',
    permissions: 'Permissions',
    assigned: 'Assigned',
    builtin: 'Built-in role (read-only)',
    readOnly: 'Read-only',
    readOnlyHint: 'An account with this role only reads, whatever its project role.',
    noPermissions: 'This role has no permissions.',
    edit: 'Edit: {{title}}',
    delete: 'Delete: {{title}}',
    deleteWarning: 'A role can only be deleted when no user or membership holds it.',
    deleted: 'Role deleted: {{title}}.',
    created: 'Role created: {{title}}.',
    updated: 'Role updated: {{title}}.',
    name: 'Name (identifier)',
    nameHint: 'Lowercase letters, digits, - and _; cannot be changed later.',
    scope: 'Scope',
    titleField: 'Title',
    projectPermissionsHint:
      'A project role carries project permissions only; reading the project is always included.',
    globalPermissionsHint: "A global role's project permissions apply in every project.",
    scopes: {
      global: 'Global roles',
      project: 'Project roles',
    },
    scopeHints: {
      global:
        'Given to a user: decides organization-wide actions (users, audit, infrastructure) and creating projects.',
      project:
        'Given to a project membership: decides data, training, model and approval actions in that project.',
    },
    builtinDescriptions: {
      global: {
        admin: 'Every permission, in every project.',
        security_auditor: 'Audit logs, users and roles; reads every project.',
        operator:
          'Infrastructure, model catalog, secrets and webhooks; project data through membership.',
        researcher: 'Creates projects; in member projects has what the project role grants.',
        viewer:
          'Read-only account: reads member projects and never writes, whatever the project role.',
      },
      project: {
        owner:
          'Everything in the project: members, archive, delete. The two-person rule and quota stay with administrators.',
        maintainer: 'Content management: delete, promote, approve, publish; cannot manage members.',
        contributor:
          'Data, labeling, training, evaluation, export and sessions; no delete or approval.',
        approver: 'Reads the project and decides approval requests (four eyes).',
        viewer: 'Reads the project.',
      },
    },
  },

  settings: {
    mfa: {
      title: 'Two-step verification',
      description:
        'Sign-in asks for a code from your authenticator app in addition to your password.',
      on: 'On',
      off: 'Off',
      required: 'Required for your role',
      since: 'On since {{date}}',
      remaining: 'Recovery codes left: {{count}}.',
      remainingLow: 'You are running out of recovery codes; generate new ones.',
      sso: 'You sign in with SSO, so two-step verification is managed by your organization’s identity provider (e.g. Google).',
      enable: 'Turn on',
      disable: 'Turn off',
      regenerate: 'New recovery codes',
      enableTitle: 'Turn on two-step verification',
      passwordStep: 'Enter your password to continue.',
      enabledToast: 'Two-step verification is on; sessions on other devices were signed out.',
      disableTitle: 'Turn off two-step verification',
      disableHint: 'Your password and the app code (or a recovery code) are required.',
      disabledToast: 'Two-step verification is off.',
      regenerateTitle: 'New recovery codes',
      regenerateHint: 'Enter the app code. Your old recovery codes stop working.',
      column: 'MFA',
      ssoBadge: 'SSO',
      adminReset: 'Reset two-step verification',
      adminResetTitle: 'Reset two-step verification',
      adminResetDescription:
        'For a user who lost their device: two-step verification is removed and all of their sessions are signed out. If it is required for their role, they set it up again at next sign-in.',
      resetDone: 'Two-step verification was reset; the user’s sessions were signed out.',
    },
    title: 'Settings',
    subtitle: 'Account, appearance and system information',
    account: 'Account',
    appearance: 'Appearance',
    users: 'Users',
    createUser: 'Create user',
    displayName: 'Display name',
    roles: 'Roles',
    roleNames: {
      admin: 'Administrator',
      researcher: 'Researcher',
      viewer: 'Viewer',
      security_auditor: 'Security auditor',
      operator: 'Platform operator',
    },
    projectRoleNames: {
      owner: 'Owner',
      maintainer: 'Maintainer',
      contributor: 'Contributor',
      approver: 'Approver',
      viewer: 'Viewer',
    },
    active: 'Active',
    lastLogin: 'Last sign-in',
    system: 'System',
    credentials: {
      title: 'Credentials',
      subtitle: 'Access tokens you enter here are stored encrypted and never sent back.',
      hfToken: 'Hugging Face download token',
      hfTokenHint:
        'Given only to jobs that download a model from a gated or private repository. Create a read-only token at huggingface.co/settings/tokens (Read, or fine-grained with read permissions only).',
      publishToken: 'Hugging Face publish token',
      publishTokenHint:
        'Given only to the job that publishes to the Hub; training and evaluation containers never see it. Needs write permission.',
      scope: {
        read: 'Read access',
        write: 'Write access',
      },
      downloadIsWrite:
        'This download token can write. It is given to jobs that use gated models, so a read-only token is recommended; use the publish token below for publishing.',
      publishIsRead:
        'This token is read-only and cannot publish to the Hub. Enter a token with write permission.',
      publishClearConfirm:
        'The stored publish token will be deleted. Publishing to the Hub stops working.',
      publishClearConsequence:
        'Hub publishing jobs cannot be queued until a new token is entered. Model downloads and training are not affected; the deleted value cannot be recovered.',
      test: 'Test',
      testHint:
        'The token is checked against the real service (Hugging Face or Kaggle) on the server. Nothing is written, published or downloaded; the token never reaches the screen.',
      testResult: {
        ok: 'Working',
        okWithWarnings: 'Working, with warnings',
        failed: 'Problem found',
        unknown: 'Could not be tested',
        checkedAt: 'Last test: {{time}}',
      },
      clearTitle: 'Delete the {{label}}?',
      placeholder: 'hf_...',
      kaggleToken: 'Kaggle token',
      kaggleTokenHint:
        'Public Kaggle datasets download without a token; private datasets need one. Create it at kaggle.com/settings > API (new tokens start with KGAT_).',
      kagglePlaceholder: 'KGAT_...',
      kaggleClearConfirm:
        'The saved Kaggle token will be deleted. Private Kaggle datasets cannot be imported.',
      kaggleClearConsequence:
        'Public Kaggle datasets can still be imported without a token. The deleted value cannot be recovered; enter the token again to use it.',
      notConfigured: 'Not configured',
      configured: 'Configured',
      sources: {
        managed: 'Entered in the app',
        env: 'From the environment',
        none: 'Not set',
      },
      envNotice:
        'This value currently comes from the HF_TOKEN environment variable. Saving one here takes precedence.',
      storedHint: 'Stored token',
      rotatedAt: 'Last changed',
      rotatedBy: 'Changed by',
      save: 'Save token',
      replace: 'Replace token',
      clear: 'Remove token',
      clearConfirm: 'The stored token will be deleted. Gated models will stop downloading.',
      clearConsequence:
        'New jobs with gated models are refused at preflight and queued jobs cannot fetch their weights. Running jobs and public models are not affected (the token is given when a job starts). The deleted value cannot be recovered.',
      saved: 'Token saved.',
      cleared: 'Token removed.',
      writeRequiresAdmin:
        'Only a role with the “Manage credentials” permission (Administrator, Platform operator) can change credentials.',
      neverReturned:
        'Once saved, the token can never be read back through the API — not even by an administrator. It is passed only to the job that needs it: the download token to jobs that pull gated/private models, the publish token only to the Hub publish job.',
    },
    language: 'Language',
    density: 'Density',
    densityHint: 'Table row height. Some tables keep their own density.',
    densityOptions: { comfortable: 'Comfortable', compact: 'Compact' },
    languageHint: 'Your choice is stored in this browser only.',
    apiDocs: 'API documentation',
    apiDocsDisabled: 'Disabled on this installation (API_DOCS_ENABLED)',
    version: 'Version',
    computeProvider: 'Compute provider',
    userCreated: 'User created.',
    editUser: 'Edit user',
    roleHint:
      'The global role sets platform permissions: a Viewer only reads, a Researcher creates projects, a Platform operator manages infrastructure, the catalog, credentials and webhooks, a Security auditor manages the audit log, an Administrator does everything. What someone can do inside a project is set by their project role (Owner, Maintainer, Contributor, Approver, Viewer).',
    activeHint:
      'An inactive user cannot sign in; their open session and API tokens are rejected at once. Their data and history are kept.',
    resetPassword: 'New password',
    resetPasswordHint:
      'Leave empty to keep the password. If you set one, all of the user’s sessions are closed; send the new password to them securely.',
    ssoPasswordNote: 'Corporate (SSO) account: the password is managed by the identity provider.',
    deleteUser: 'Delete user',
    deleteUserWarning:
      'This account is PERMANENTLY deleted and cannot be restored. Audit records stay readable via the stored email, but ownership on the datasets and runs they created is cleared. To keep the account with its history, deactivate it instead of deleting.',
    userDeleted: 'User deleted.',
    userUpdated: 'User updated.',
  },

  validation: {
    configInvalidTitle: 'The configuration cannot be queued: fix these fields',
    configRule: {
      less_than_equal: 'must be at most {{le}}',
      less_than: 'must be less than {{lt}}',
      greater_than_equal: 'must be at least {{ge}}',
      greater_than: 'must be greater than {{gt}}',
      int_parsing: 'must be a whole number',
      int_from_float: 'must be a whole number',
      float_parsing: 'must be a number',
      bool_parsing: 'must be on or off',
      literal_error: 'must be one of: {{expected}}',
      string_too_short: 'must be at least {{min_length}} characters',
      string_too_long: 'must be at most {{max_length}} characters',
      too_short: 'must have at least {{min_length}} items',
      too_long: 'must have at most {{max_length}} items',
      missing: 'is required',
      extra_forbidden: 'is not defined for this template',
      value_error: 'has an invalid value',
      other: 'has an invalid value ({{type}})',
    },
    required: 'This field is required.',
    minLength: 'Must be at least {{count}} characters.',
    maxLength: 'Must be at most {{count}} characters.',
    min: 'Must be at least {{value}}.',
    max: 'Must be at most {{value}}.',
    invalidEmail: 'Enter a valid email address.',
    invalidSlug: 'Use lowercase letters, digits and hyphens only.',
    nameMismatch: 'The name you typed does not match.',
    splitSum: 'Split ratios must add up to 1.0.',
  },

  errors: {
    permission_denied: 'You do not have permission for this: {{permission}}.',
    network: 'Could not reach the server.',
    inference_stream_incomplete:
      'The engine stopped mid-answer (it may have exited or the connection dropped). Check the session status.',
    unknown: 'An unexpected error occurred.',
    not_found: 'Record not found.',
    forbidden: 'You are not allowed to do this.',
    conflict: 'This conflicts with the current state.',
    validation_error: 'The submitted data is not valid.',
    preflight_failed: 'Preflight check failed; the run was not queued.',
    tokenization_preview_required: 'Approve the tokenization preview first.',
    disk_threshold_exceeded: 'Disk threshold exceeded; new jobs cannot be queued.',
    egress_model_not_cached:
      "Network egress is off and '{{model}}' is not in the shared Hugging Face cache ({{hf_home}}). Download it into the cache first or allow egress; the job was not queued.",
    egress_model_cache_missing:
      "Network egress is off but no shared model cache is configured, so '{{model}}' cannot be loaded; the job was not queued.",
    diskReleasePending:
      '{{size}} was deleted recently; the object store returns that space within a few minutes. Try again shortly.',
    vram_exceeded: 'The estimated VRAM is over capacity.',
    invalid_state_transition: 'That state transition is not valid.',
    mock_version_not_allowed: 'This is not possible for DEMO versions.',
    promote_gate_override_required: 'You must write a justification to promote.',
    confirmation_mismatch: 'The confirmation text does not match.',
    evaluation_requires_real_runner:
      'Evaluation requires a real compute provider (COMPUTE_PROVIDER=local-docker).',
    export_already_running: 'An export to the same target is already running for this source.',
    invalid_gguf_quantization: 'An unsupported GGUF quantization was selected.',
    demo_not_recorded: 'This was not part of the recorded demo.',
    demo_read_only:
      'This is the demo: it shows recorded results and nothing runs here. Install Akort to run it on your own hardware.',
    gguf_compare_file_not_found:
      "'{{file}}' was not found in {{repo_id}} on Hugging Face. Check the repository and the file's path.",
    gguf_compare_invalid:
      "Give each file to compare as a repository and the file's path in it, ending in .gguf; compare at most 4 files.",
    gguf_compare_needs_base_model:
      'Other GGUF files can only be compared with a GGUF series built from a base model.',
    gguf_compare_needs_egress:
      'Comparing other GGUF files downloads them from Hugging Face, and network access for jobs is turned off on this installation.',
    gguf_compare_needs_evaluation:
      'Comparing other GGUF files needs the evaluation text: they are measured against the same reference on the same text.',
    gguf_imatrix_required:
      '{{quantizations}} cannot be made without an importance matrix (imatrix); choose a calibration dataset or remove these types.',
    gguf_text_source_invalid: 'The calibration or evaluation setting is not valid.',
    gguf_text_source_not_found: 'The selected dataset version was not found in this project.',
    gguf_text_source_not_ready: 'The selected dataset version is not ready yet ({{status}}).',
    gguf_text_source_empty: 'The “{{field}}” field of the selected dataset has no text.',
    invalid_gguf_outtype: 'The intermediate GGUF type must be BF16 or F16.',
    invalid_gguf_file_prefix:
      'The file name prefix must start with a letter or digit and may contain only letters, digits, dots, hyphens and underscores.',
    base_export_target_unsupported: 'Only GGUF can be made from an untrained base model.',
    base_export_not_causal_lm:
      'Converting without training to GGUF is only for text-generating language models.',
    base_export_not_convertible:
      'Only models with Hugging Face (safetensors) weights can be converted to GGUF; this model is already GGUF.',
    file_not_in_export: 'This file does not belong to this export.',
    hub_source_export_not_found: 'This model has no such GGUF export in this project.',
    hub_card_not_available:
      'A model card draft is only for a finished GGUF export from a base model.',
    hub_model_card_required:
      'A model card (README.md) is required: the license and restrictions travel with the weights.',
    invalid_gguf_series_option: 'Keeping files between parts must be on or off.',
    gguf_series_needs_base_model:
      'Keeping files between exports is only for a GGUF series made from a base model.',
    gguf_series_release_needs_keep:
      'The last part deletes the files kept from the earlier parts, so it has to keep files too.',
    gguf_series_needs_shared_cache:
      'Keeping files between parts needs the shared model cache (TRAINING_HF_CACHE_VOLUME); in this installation each job has its own cache.',
    hub_series_unreadable:
      'The repository on the Hub could not be read, so the card cannot list the files already published. Check the repository name and the connection, then draft the card again.',
    notFoundHint:
      'The address may be wrong, or the record was deleted or belongs to another project.',
    backTo: 'Back to {{page}}',
    admin_required: 'Only an administrator can delete a ready (validated) version.',
    api_token_expired: 'This API token has expired.',
    api_token_not_allowed: 'This action cannot be done with an API token. Sign in to do it.',
    api_token_revoked: 'This API token has been revoked.',
    api_token_scope_missing:
      'The token does not have the {{required}} scope. Use a token that includes it.',
    approval_already_pending: 'An approval request for this action is already pending.',
    approval_not_pending: 'This request is no longer pending, so it cannot be decided.',
    base_model_exists: 'This model is already in the catalog.',
    bitsandbytes_unavailable:
      'bitsandbytes needs CUDA kernels, but this machine’s compute backend is not CUDA. Set the evaluation set’s quantization to none.',
    cannot_delete_self: 'You cannot delete your own account.',
    checkpoint_base_model_mismatch:
      'The checkpoint was produced from a different base model; its adapter cannot be loaded onto this architecture. Select the base model the checkpoint was trained on.',
    checkpoint_deleted: 'The checkpoint has been deleted, so this action is no longer possible.',
    checkpoint_not_found: 'Checkpoint not found.',
    checkpoint_best:
      "This is the run's best checkpoint and cannot be deleted; resume and evaluation depend on it.",
    checkpoint_in_use:
      'Model versions use this checkpoint as their weights ({{model_versions}}); archive those versions first.',
    project_already_archived: 'The project is already archived.',
    project_not_archived: 'The project is not archived.',
    project_unarchive_forbidden:
      'Only an administrator or the project owner can restore an archived project.',
    checkpoint_orphaned: 'The run that produced this checkpoint could not be found.',
    checkpoint_other_project: 'The checkpoint belongs to another project.',
    checkpoint_protected: 'A protected checkpoint cannot be deleted.',
    checkpoint_run_mismatch: 'The checkpoint does not belong to this run.',
    checkpoint_template_mismatch:
      'The checkpoint was produced with the {{checkpoint_template}} template, but this job uses {{job_template}}. Resuming works only within the same template; to start from another model’s weights, start from a previous version instead.',
    chunk_already_received: 'This chunk has already been uploaded.',
    chunk_too_large: 'A chunk can be at most 64 MiB.',
    chunk_too_small: 'Every chunk except the last must be at least 5 MiB.',
    chunks_missing: 'The upload cannot be completed until all chunks are uploaded.',
    compare_count_invalid: 'Select between 2 and 5 runs to compare.',
    config_missing:
      'The repository has no config.json, so the architecture cannot be read and the VRAM estimate cannot be computed.',
    config_not_found:
      'This config does not exist in the dataset. Available configs: {{available_configs}}.',
    corpus_exists: 'A corpus with this name already exists.',
    corpus_mismatch:
      'The query set and the index must belong to the same corpus; otherwise the chunk numbers point to different content.',
    dataset_archived:
      'The dataset is archived and read-only. Files cannot be uploaded or validated, and no new version can be created.',
    dataset_name_taken:
      'A dataset with this name already exists in this project (it may be archived). Choose a different name.',
    dataset_version_project_mismatch: 'The dataset version does not belong to this project.',
    different_datasets: 'Both versions must belong to the same dataset.',
    early_stopping_without_validation:
      'Early stopping needs a validation split, but it is empty in this dataset version. Fix the split ratios or set early stopping patience to 0.',
    email_taken: 'This email is already registered.',
    embedding_too_large: 'The embedding dimension is larger than the largest supported size.',
    empty_corpus:
      'No text could be extracted from the {{text_field}} field. Choose the field that holds the text.',
    empty_dataset: 'The dataset has no readable rows.',
    empty_predictions: 'The predictions file is empty.',
    empty_query: 'A query in the set is empty.',
    empty_query_set: 'The query set cannot be empty.',
    empty_token: 'The token cannot be empty.',
    evaluation_not_completed: 'Only completed evaluations can be compared.',
    export_in_use:
      'This export’s output is the source of a running Hugging Face publish; it cannot be deleted until the publish finishes.',
    export_not_supported:
      'Judge reference projects do not produce a dataset version; their result is written to the evaluation as human agreement.',
    export_running: 'A running export cannot be deleted. Cancel it first.',
    export_terminal: 'The export has already finished, so it cannot be cancelled.',
    evaluation_terminal: 'The evaluation has already finished, so it cannot be cancelled.',
    file_not_csv:
      'The selected file is not a CSV/TSV file. Only CSV/TSV files can be imported from the archive.',
    file_not_in_version: 'The file does not belong to this version.',
    file_too_large: 'The file exceeds the upload size limit.',
    format_mismatch:
      'This template does not accept the {{dataset_format}} format. Accepted formats: {{accepted}}.',
    format_not_importable: 'The {{dataset_format}} format cannot be imported from a remote source.',
    hf_not_found_or_gated:
      'The Hugging Face dataset was not found or is gated. Check the name first (format: owner/dataset); for a gated repository, enter a Hugging Face token with access under Settings > Credentials.',
    gated_dataset:
      'This dataset is gated. Enter a Hugging Face token with access under Settings > Credentials.',
    gated_repo:
      '{{repo_id}} is a gated repository and no Hugging Face token is set. Enter a token with read access under Settings > Credentials.',
    gated_repo_access_denied:
      '{{repo_id}} is a gated repository and the configured token cannot access it. Request access from the repository owner at {{url}} and try again once it is approved.',
    golden_example_out_of_range:
      'A golden example points to a row that does not exist in the source version.',
    index_exists: 'An index with this label already exists.',
    index_not_ready: 'The index is not ready. Complete indexing first.',
    init_from_base_model_mismatch:
      'Chaining must use the same base model: an adapter cannot be loaded onto a different architecture. Select the same base model as the source version.',
    init_from_incompatible_source:
      'The source version was produced with the {{source_template}} template and does not carry a chainable adapter.',
    init_from_mock_version:
      'Training cannot start from a mock (DEMO) version: its weights do not come from real training.',
    init_from_other_project: 'The model version belongs to another project.',
    init_from_run_missing: 'The run that produced this version could not be found.',
    init_from_unsupported_template:
      'The {{template_key}} template cannot start from another model’s weights. Only text generation templates that produce an adapter can be chained today (SFT, preference optimization, continued pretraining).',
    invalid_api_token: 'Invalid API token.',
    invalid_bucket: 'Invalid bucket.',
    invalid_chunk_index: 'The chunk number is out of range.',
    invalid_chunk_overlap: 'The chunk overlap must be smaller than the chunk size.',
    invalid_credentials: 'Wrong email or password.',
    invalid_dimensions: 'The embedding dimension must be between 1 and 1536.',
    invalid_filename: 'Invalid file name.',
    invalid_golden_example:
      'Each golden example must have a source row index and an expected value.',
    invalid_job_id: 'Invalid job ID.',
    invalid_label_schema:
      'The label schema is incomplete or not valid. Check the labels (at least two), the scale and the required fields.',
    invalid_model_ref:
      'The model reference must be a Hugging Face repo ID (for example intfloat/multilingual-e5-small). File paths and URLs are not accepted; use local models through the catalog.',
    invalid_model_status_transition:
      'This status change is not allowed from the version’s current status. A version must be validated before it can be promoted.',
    hub_repo_id_empty: 'The repository ID cannot be empty.',
    hub_repo_id_format:
      'The repository ID has the form user-name/repo-name (for example my-account/soc-assistant).',
    hub_repo_id_slashes: 'The repository ID can contain only one "/".',
    hub_repo_id_chars:
      'The repository ID may contain only letters, digits, "-", "_" and "." and must start with a letter or digit.',
    hub_source_invalid: 'Invalid source: {{source}}. Options: {{options}}.',
    hub_source_not_ready:
      '“{{source}}” is not ready for this version. Run the corresponding export first. Ready now: {{available}}.',
    invalid_publish_config:
      'The Hugging Face publish settings are not valid. Check the repository ID and make sure the selected source has a completed export.',
    invalid_questionnaire_answer: 'An answer is not in the expected format.',
    invalid_relevant: 'Each query’s relevant chunks must be given as a list.',
    invalid_repo_id: 'Invalid repository ID. Expected format: user/model-name.',
    invalid_rerank_top_n:
      'The number of candidates to re-rank cannot be smaller than the measured k.',
    invalid_sample_size: 'The sample size must be at least 1.',
    invalid_score: 'The score must be a whole number.',
    inference_memory_insufficient:
      'This session does not fit in memory: about {{needed_mb}} is needed, measured free memory is {{available_mb}} (sessions still loading {{pending_mb}}, system reserve {{reserve_mb}}). Stop an open session or choose a smaller model.',
    inference_fraction_too_small:
      "A {{requested_percent}}% memory share is not enough for '{{model}}': about {{needed_mb}} is needed (weights {{weights_mb}}, KV cache {{kv_cache_mb}}, runtime {{runtime_mb}}). Set the share to at least {{required_percent}}%.",
    inference_model_too_large:
      "'{{model}}' cannot be served in a session on this GPU: about {{needed_mb}} is needed (weights {{weights_mb}}), while sessions can reserve at most {{cap_mb}} ({{cap_percent}}%). Choose a smaller model, or export it as GGUF and run it with another tool.",
    inference_session_active: 'The session is still open; stop it before preparing it again.',
    inference_source_missing:
      "The session's model no longer exists (deleted); open a new session from the form.",
    inference_wrong_engine:
      'This session’s engine ({{engine}}) cannot serve this request: chat needs a text-generation model, embedding or reranking needs the matching model.',
    inference_request_failed: 'The session’s engine rejected the request (HTTP {{status}}).',
    inference_unreachable: 'Could not reach the session’s engine; the session may have stopped.',
    rag_embedding_session_required:
      'No ready embedding session serves this index’s model ({{index_model}}). Prepare a session with this model from the Sessions page.',
    rag_embedding_session_mismatch:
      'The selected embedding session serves a different model; the index was built with {{index_model}}. Another model’s vectors are meaningless in this index.',
    rag_embedding_session_not_ready: 'The selected session is not a ready embedding session.',
    rag_rerank_session_required:
      'No ready reranking session (e.g. bge-reranker-v2-m3). Prepare one or turn reranking off.',
    rag_rerank_session_not_ready: 'The selected session is not a ready reranking session.',
    rag_index_not_ready:
      'The index is not ready yet; indexing must finish before it can be searched.',
    rag_terminal: 'The job has already finished, so it cannot be cancelled.',
    hf_unreachable: 'Could not reach Hugging Face ({{error}}); check the connection and try again.',
    hf_rate_limited:
      'Hugging Face is temporarily rate limiting requests (HTTP {{status}}); try again in a few minutes.',
    invalid_source_ref: 'Invalid source ID. Expected format: owner/dataset-name.',
    keep_column_clashes: 'These columns cannot be kept; they clash with schema fields: {{columns}}',
    keep_column_mapped:
      'These columns are already mapped; keeping them too would write the same text twice: {{columns}}',
    no_matching_queries:
      "No row's source text matched a document in the corpus ({{unmatched}} / {{rows}} rows). Check that the source-text column carries the text the corpus was built from.",
    corpus_rows_mismatch:
      'The corpus chunks no longer match their source rows ({{mismatched}}/{{checked}} documents). The corpus source version may have changed; a query set is not built with wrong relevance labels.',
    corpus_source_missing:
      'The corpus has no source version; relevance cannot be matched to the source text.',
    invalid_token: 'Invalid credentials. Sign in again.',
    invalid_token_format:
      'The token format is not valid. Paste the complete token without spaces; Hugging Face tokens start with hf_.',
    invalid_token_type: 'Invalid token type.',
    job_still_active:
      'The job is still active. Wait for it to finish or cancel it before resuming.',
    job_terminal: 'The job has already finished, so it cannot be cancelled.',
    judge_model_not_found: 'The judge model was not found in the catalog.',
    judge_model_required:
      'LLM-as-judge is on but no judge model is selected. Select a judge model.',
    judge_not_used: 'This evaluation did not use a judge.',
    judge_probe_invalid: 'The judge’s reference and position probe values cannot be negative.',
    judge_rubric_duplicate: 'The rubric contains a duplicate criterion.',
    judge_rubric_empty: 'The judge rubric must contain at least one criterion.',
    judge_rubric_invalid: 'Each criterion must have a key and a description.',
    judge_rubric_too_long: 'The rubric can have at most 6 criteria.',
    judge_scale_invalid: 'The scale must be a low and a high value between 1 and 10.',
    judge_task_unsupported:
      'LLM-as-judge is only available for text generation (llm-sft) tasks; for this task type, correctness is already measured directly.',
    kaggle_competition_unsupported:
      'Kaggle competitions (c/...) cannot be imported; only Kaggle datasets (owner/dataset) are supported. Download the competition data from Kaggle and upload it as a file.',
    kaggle_forbidden:
      'Kaggle denied access to this dataset: the configured token has no access, or you need to accept the dataset’s rules on Kaggle.',
    kaggle_not_found: 'The dataset was not found on Kaggle. Check the ID (format: owner/dataset).',
    kaggle_not_found_or_private:
      'The dataset was not found on Kaggle or is private. Check the ID (format: owner/dataset); for a private dataset, enter a Kaggle token under Settings > Credentials.',
    kaggle_unavailable:
      'Kaggle did not answer the request (HTTP {{status}}); try again in a few minutes.',
    kaggle_unreachable: 'Could not reach Kaggle ({{error}}); check the connection and try again.',
    kind_format_mismatch:
      'This labeling task cannot be created from a dataset in the {{dataset_format}} format. The source format must be {{allowed}}, because labeled output is written back to the same dataset as a new version.',
    label_project_already_exported:
      'This labeling project has already been exported. Use the dataset version it produced.',
    label_project_closed: 'This labeling project is closed.',
    last_admin:
      'There is no other active administrator, so this account cannot lose its administrator role.',
    last_version:
      'The only version of a dataset cannot be deleted. Delete the whole dataset instead.',
    llama_cpp_not_configured:
      'The {{target}} target requires llama.cpp. When running on the host, set: {{missing}}. To install, run brew install llama.cpp and clone the llama.cpp repository.',
    login_rate_limited: 'Too many sign-in attempts. Try again later.',
    reauth_rate_limited: 'Too many wrong password attempts. Try again later.',
    manifest_file: 'The split manifest belongs to the platform and cannot be deleted.',
    mapping_incomplete: 'Map all required fields before starting the import.',
    missing_chat_template:
      'The selected base model has no chat template. Set the chat template source to custom and enter a template.',
    missing_credentials: 'Credentials are missing. Sign in.',
    missing_text: 'The corrected text is required.',
    model_name_taken: 'A model with this name already exists in this project.',
    model_ref_missing: 'The base model has no Hugging Face ID or local path.',
    model_reference_required:
      'Select a model: a catalog base model, a model version or a Hugging Face model reference.',
    model_shape_required: 'Select a base model or enter a parameter count.',
    model_version_template_mismatch:
      'This model version was trained with the {{template_key}} template. For embeddings pick a version trained with embedding-finetune; for reranking, one trained with cross-encoder-rerank.',
    model_version_weights_missing:
      'This model version has no weights: its source checkpoint is not registered or was deleted.',
    model_template_mismatch:
      'This template needs a text generation (causal LM) base model, but the selected model is cataloged for other tasks.',
    model_version_not_found: 'Model version not found.',
    model_version_project_mismatch: 'The model version does not belong to this project.',
    multimodal_unsupported:
      'This is a vision-language model. The platform’s text templates work only with text datasets and cannot train the vision tower, so it was left out of the catalog.',
    no_annotations: 'There are no completed annotations to export.',
    no_checkpoint: 'No checkpoint is available to resume from.',
    no_csv_in_archive:
      'The archive contains no CSV file. Only Kaggle datasets that contain CSV/TSV files can be imported for now.',
    no_files: 'Upload at least one file first.',
    no_judge_scores: 'The judge did not score any example, so there is nothing to compare.',
    no_label: 'Select at least one label.',
    no_run: 'This job has no run to resume.',
    no_source_checkpoint: 'This version has no source checkpoint, so it cannot be exported.',
    no_splits: 'The dataset has no readable split.',
    non_attention_architecture:
      'This model uses state-space or linear attention instead of classic attention. The VRAM calculator relies on the KV cache formula and would give wrong results, so it was left out of the catalog.',
    not_a_judge_reference: 'This project is not a judge reference set.',
    not_applicable_requires_reason: 'If you mark an item as not applicable, write the reason.',
    not_invalid: 'Only invalid versions (or versions stuck in validation) can be revalidated.',
    not_request_owner: 'Only the requester can cancel this request.',
    oidc_disabled: 'Single sign-on is not configured on this installation.',
    oidc_discovery_failed: 'The identity provider’s configuration could not be read.',
    oidc_domain_not_allowed: 'This email domain is not allowed to use single sign-on.',
    oidc_email_missing: 'The identity provider did not return an email.',
    oidc_email_unverified: 'Your email is not verified at the identity provider.',
    oidc_exchange_failed: 'The identity provider did not accept the sign-in code.',
    oidc_handoff_invalid: 'The sign-in code is invalid or has already been used. Sign in again.',
    oidc_issuer_mismatch: 'The identity provider’s issuer does not match the configuration.',
    oidc_local_account_exists:
      'A local account with this email exists; single sign-on is not linked to it automatically. An administrator can move the account to single sign-on.',
    oidc_nonce_mismatch: 'The identity token does not belong to this sign-in request. Start again.',
    oidc_state_invalid: 'The sign-in request is invalid or expired. Try again.',
    oidc_token_invalid: 'The identity token could not be verified.',
    oidc_token_missing: 'The identity provider returned no ID token.',
    ordinal_out_of_range: 'A query refers to chunks that do not exist in the corpus.',
    org_missing: 'The organization was not found. Run the seed script first.',
    power_not_known:
      'The selected hardware profile has no manufacturer power rating. Enter the power draw in watts.',
    preview_format_unsupported:
      'No tokenization preview is defined for the {{dataset_format}} format. Supported formats: {{supported}}.',
    preview_not_applicable: 'This template does not use a tokenization preview.',
    project_slug_taken:
      'The slug {{slug}} is already used in this organization. Choose a different one.',
    promote_blocked: 'The promotion gate blocked this version.',
    publication_record_protected:
      'The record of a Hugging Face Hub publish cannot be deleted: the weights have left the platform and this record is their only trace. You can delete the repository on the Hub.',
    query_set_exists: 'A query set with this name already exists.',
    query_set_mismatch:
      'Both evaluations must use the same query set; otherwise the numbers are not comparable.',
    questionnaire_answer_too_long: 'An answer can be at most 4000 characters.',
    quota_exceeded:
      'The project quota (GPU hours this month or storage) has been exceeded. Ask an administrator to raise it, or free storage by deleting unused dataset versions, exports or checkpoints.',
    refresh_reused: 'Your session is no longer valid. Sign in again.',
    rejection_reason_required: 'Write a reason for the rejection.',
    reserved_filename:
      'This file name is reserved: the platform writes the split manifest under it. Upload the file with a different name.',
    resume_already_active: 'A job resuming from this checkpoint is already queued or running.',
    resume_and_init_from_conflict:
      'A job cannot both resume from a checkpoint and start from another version’s weights. Choose one.',
    resume_unsupported: 'This template does not support resuming from a checkpoint.',
    run_config_not_supported:
      'Per-run configuration is not supported; these fields would be ignored: {{fields}}. Set measurement options in the evaluation set’s metric configuration (create a new set).',
    run_project_mismatch: 'The run and the model must be in the same project.',
    same_evaluation: 'An evaluation cannot be compared with itself.',
    sample_not_found: 'There is no sample file for this format.',
    score_out_of_range: 'The score is outside the allowed scale.',
    self_approval_forbidden:
      'You cannot approve or reject your own request. The two-person rule needs someone else’s approval; cancel the request if you no longer need it.',
    single_label_required: 'Select exactly one label in a single-label project.',
    source_evaluation_missing:
      'The source evaluation could not be found; it may have been deleted.',
    source_export_missing:
      'No completed export was found for the selected source. Run that export first.',
    source_version_not_ready: 'The source version is not ready (validated).',
    metric_config_invalid: 'Invalid suite setting: {{field}}.',
    split_not_found:
      'The selected split does not exist in the dataset or is empty. Choose one of the available splits.',
    suite_mismatch:
      'The two evaluations did not run on the same evaluation set, so their examples cannot be matched.',
    suite_name_taken: 'An evaluation set with this name already exists in this project.',
    job_active: 'A queued or running training cannot be deleted; cancel it first.',
    job_in_sweep: 'This training is a sweep trial; it is managed together with the sweep.',
    job_has_model_versions:
      'This training produced {{versions}} model version(s); delete the versions first or keep the training.',
    job_has_evaluations:
      'This training’s checkpoints were used in {{evaluations}} evaluation(s); delete the evaluations first.',
    version_promoted: 'A promoted version cannot be deleted; archive it first.',
    version_has_exports:
      '{{exports}} export(s) were made from this version; delete them on the Exports page first.',
    version_has_evaluations:
      'This version was evaluated {{evaluations}} time(s); the results go when their evaluation set is deleted.',
    version_has_derived_trainings:
      '{{trainings}} training(s) started from this version’s weights; they would lose where they started from.',
    version_used_by_rag:
      '{{indexes}} RAG index(es) embed with this version; delete the corpus that holds them first.',
    version_approval_pending:
      'This version has a pending approval request; approve, reject or cancel it first.',
    sweep_active:
      'The sweep still has {{active}} queued or running trials; stop the sweep before deleting it.',
    sweep_base_config_invalid:
      'The fixed settings contain fields the template does not have: {{unknown}}.',
    sweep_duplicate_values:
      'The same value ({{value}}) was given more than once for “{{field}}”; the same trial would run twice.',
    sweep_grid_too_large:
      'The full grid produces more trials than the limit. Narrow the search space or choose the random strategy.',
    sweep_metric_unknown:
      '“{{metric}}” is not among the metrics this template reports. Options: {{available}}.',
    sweep_no_viable_trials:
      'None of the sweep’s trials could be queued, so the sweep was not created.',
    sweep_not_active: 'The sweep has no queued or running trial left to cancel.',
    sweep_preview_bound_field:
      'Fields that determine the tokenization preview cannot be swept: {{fields}}. Set them in the fixed settings; one preview approval covers every trial.',
    sweep_range_invalid:
      'The range for “{{field}}” is invalid: min and max must be numbers with min below max, count must be a whole number from 2 to 10, and a log range needs a min above zero.',
    sweep_space_empty: 'The search space is empty, or a field has no values.',
    sweep_space_invalid:
      'The search space for “{{field}}” must be a list of values or a range with min, max and count (optional scale: linear/log).',
    sweep_space_too_wide: 'At most 10 values can be tried per field.',
    sweep_strategy_unknown: 'Unknown search strategy. Choose grid or random.',
    sweep_trials_invalid: 'The maximum number of trials must be between 1 and 50.',
    sweep_unknown_field:
      'These fields do not exist in the template and cannot be swept: {{unknown}}.',
    sweep_value_invalid:
      'The value {{value}} is not accepted for “{{field}}”: wrong type or outside the allowed range.',
    target_not_supported_on_host:
      'The {{target}} target cannot run on the host (local-process) in this installation.',
    target_project_mismatch:
      'The model version or checkpoint must be in the same project as the evaluation set.',
    target_required: 'Select a model version or a checkpoint.',
    session_revoked:
      'Your session was ended (password changed or signed out elsewhere); sign in again.',
    refresh_race: 'The session was refreshed in another tab.',
    target_requires_adapter:
      'The {{target}} target requires a LoRA adapter, but the {{template_key}} template produces a full model. You can download the model files directly from the Files tab.',
    target_requires_causal_lm:
      'The {{target}} target requires a causal LM (text generation) model, but the {{template_key}} template produces a different kind of model.',
    task_already_annotated:
      'An annotated task cannot be skipped; annotate it again to change its label.',
    task_type_not_evaluable:
      'Evaluation cannot run for the {{task_type}} task type. Evaluable task types: {{evaluable}}.',
    template_config_invalid: 'The configuration for the {{template}} template is not valid.',
    template_not_trainable:
      'This template cannot be used for training. Evaluations are started from the Evaluations page.',
    throughput_not_measured:
      'No training speed has been measured on this platform yet. Run a training job first; the estimate is not made without a real measurement.',
    token_expired: 'Your session has expired. Sign in again.',
    token_lifetime_invalid: 'The token lifetime must be between 1 and 365 days.',
    token_scope_exceeds_role:
      'A read-only account (Viewer, Security auditor) can only create tokens with the read scope.',
    token_scope_required: 'Select at least one scope.',
    tokenization_preview_invalid:
      'The tokenization preview approval is not valid for this job: either the preview was never run, or the dataset, base model or chat template/format settings changed after it. Run the preview again and approve it.',
    tokenizer_load_failed:
      'The tokenizer could not be loaded. The model may be in a gated repository, or no Hugging Face token is set (Settings > Credentials).',
    too_many_labels: 'At most 30 labels are supported.',
    too_many_rows: 'The source version has too many rows; the limit is 100,000.',
    too_many_tokens: 'You can have at most 25 active tokens. Revoke one you no longer use.',
    too_many_views: 'At most 30 views can be saved on this page.',
    transformers_too_old:
      'This architecture was written for transformers {{required}}; the platform uses {{installed}} and does not recognize it. Try an older release from the same model family.',
    two_person_rule:
      'This action requires two-person approval in this project. Create an approval request; someone other than you must approve it.',
    unknown_approval_action: 'Unknown approval action.',
    credential_not_configured: 'This credential is not configured; there is no token to test.',
    unknown_credential: 'This is not a managed credential.',
    unknown_hardware_profile: 'Unknown hardware profile.',
    unknown_label: 'A selected label is not in the schema. Allowed labels: {{allowed}}.',
    unknown_questionnaire_field: 'Unknown fields: {{unknown}}.',
    unknown_role: 'Unknown role. Valid roles: {{valid_roles}}.',
    unknown_task_type: '{{task_type}} is not a known task type.',
    unknown_template: 'Unknown training template.',
    unknown_token_scope: 'Unknown scope. Allowed scopes: {{allowed}}.',
    unknown_view_page: 'Unknown page for saved views.',
    unknown_webhook_event: 'Unknown event. Allowed events: {{allowed}}.',
    unsupported_architecture:
      'This architecture cannot be trained with the platform’s templates, so it was left out of the catalog.',
    upload_aborted: 'This upload was cancelled.',
    upload_completed: 'This upload is already complete.',
    user_inactive: 'The user was not found or is inactive.',
    version_immutable: 'This version cannot be changed. Create a new version.',
    version_in_use:
      'This data is in use by training jobs, sweeps, evaluation sets, labeling projects or RAG corpora. It cannot be deleted without breaking model lineage; archive the dataset instead.',
    version_not_ready:
      'The version is not ready. Only validated (ready) versions can be used here.',
    version_not_uploading: 'Files cannot be added to the version in its current status.',
    version_without_checkpoint:
      'This model version has no linked checkpoint, so there are no weights to evaluate. The run may have finished without writing a checkpoint, or the checkpoint was deleted; rerun it or restore the checkpoint.',
    view_params_too_large: 'The view parameters are too large.',
    webhook_event_required: 'Select at least one event.',
    webhook_secret_too_short: 'The signing secret must be at least 16 characters.',
    webhook_target_blocked:
      'Delivery to this target address is blocked for security reasons (for example loopback or private network addresses).',
    webhook_url_invalid:
      'The webhook URL is not valid. Use an http or https URL with a host name, without a username, password or # fragment.',
    wrong_password: 'The current password is incorrect.',
    suite_is_gold:
      'The gold suite cannot be deleted: the promotion gate uses it. Remove the gold mark or make another suite gold first.',
    suite_runs_active:
      '{{active_runs}} evaluation(s) with this suite are queued or running; wait for them to finish or cancel them.',
    mfa_code_invalid: 'The code is wrong or has expired.',
    mfa_locked:
      'Too many wrong codes; two-step verification is locked for a while. Try again later.',
    mfa_setup_expired: 'Setup expired; start again.',
    mfa_already_enabled: 'Two-step verification is already on.',
    mfa_not_enabled: 'Two-step verification is not on.',
    mfa_required_by_policy:
      'Two-step verification is required for your role and cannot be turned off.',
    mfa_managed_by_idp:
      'For accounts that sign in with SSO, two-step verification is managed by the organization’s identity provider.',
    mfa_reset_self:
      'Turn off your own two-step verification in Settings (password and code required).',
    mfa_secret_unreadable:
      'The two-step verification key could not be read; ask an admin to reset it.',
    mfa_challenge_invalid: 'The verification step expired; sign in again.',
    mfa_setup_required:
      'Two-step verification is required for your role; sign in again to set it up.',
    validationFields: 'The submitted data is not valid: {{fields}}.',
    base_model_in_use:
      'This model is still in use: open sessions serve it, or a training run, version or session record used it. Stop its sessions first; a model that was used can be disabled, but its files are kept.',
    base_model_not_found: 'Base model not found.',
    base_model_not_local:
      'Hugging Face catalog entries cannot be deleted here; only local models can.',
    base_license_unknown:
      'The base model’s license is unknown. Verify the license before distributing derived weights.',
    dossier_incomplete:
      'The compliance dossier is incomplete; complete the missing items before publishing.',
    gguf_not_embeddable:
      'A GGUF model cannot build an index; choose an embedding model with a Hugging Face (safetensors) folder.',
    gpu_device_not_applicable: 'Sessions on the {{engine}} engine cannot pick a GPU card.',
    gpu_device_unknown:
      'GPU {{requested}} is not on this machine, or the machine’s cards are not known yet. Leave the card on Automatic.',
    hf_publish_token_missing:
      'No Hugging Face publish token is configured. Enter a token with write permission under Settings > Credentials > Publish token; the download token is not used for publishing.',
    hub_unreachable: 'Could not reach Hugging Face; check the network connection and try again.',
    inference_bad_choices: 'The number of answers (n) is outside the allowed range.',
    inference_bad_max_tokens: 'max_tokens must be between 1 and {{max}}.',
    inference_benchmark_not_found: 'Benchmark not found.',
    inference_benchmark_running:
      'A benchmark is already running in this session; wait for it to finish.',
    inference_benchmark_too_long:
      'The prompt and the answer together are longer than the session’s maximum length ({{max_model_len}} tokens).',
    inference_engine_architecture:
      'The chosen engine cannot load the {{family}} architecture in this release. Choose another engine, or convert the model to GGUF (Exports, GGUF from a base model), add the GGUF to the catalog as a local model and open it with llama.cpp.',
    inference_engine_mismatch:
      'This model can only be served with vLLM (NVIDIA, local-docker), which this installation does not use.',
    inference_engine_needs_full_model:
      'TensorRT-LLM serves full models, but this version opens as a base model with a LoRA adapter. Make a merged export of the version or choose vLLM.',
    inference_engine_needs_gguf:
      'llama.cpp serves only GGUF models from the catalog; this model opens with {{available}}. Leave the engine on Automatic.',
    inference_engine_needs_llamacpp:
      'A GGUF model is served only by llama.cpp; {{engine}} cannot open GGUF. Choose Automatic or llama.cpp.',
    inference_engine_setting_unsupported:
      'These settings have no TensorRT-LLM equivalent: {{fields}}. Reset them to the default or choose vLLM.',
    inference_engine_unavailable:
      'The {{engine}} engine is not available for this session on this installation (engines here: {{available}}). The Inference chapter of the guide explains how to add an engine.',
    inference_memory_cap:
      'Open sessions together would exceed the memory share allowed for sessions on this GPU. Stop a session or lower this session’s memory share.',
    inference_memory_reserved:
      'Open inference sessions hold so much memory that this job does not fit. Stop a session or lower its memory share.',
    inference_model_not_servable:
      'This model cannot be served in a session: sessions serve text-generating (LLM) models that have a Hugging Face repository or a local path.',
    inference_no_merged_export:
      'This version has no finished merged export. Run a Merged safetensors or vLLM-ready export first, or open the session with the adapter.',
    inference_no_weights:
      'The model version has no source checkpoint, so there are no weights to serve.',
    inference_not_ready: 'The session is not ready (status: {{status}}).',
    inference_not_supported:
      'Inference sessions cannot be opened with the demo (mock) provider, because no real model is loaded. Use local-docker (vLLM) on NVIDIA or local-process on a Mac.',
    inference_session_not_found: 'Session not found.',
    inference_ttl_too_long: 'A session can live for at most {{max}} minutes.',
    inference_unknown_preset: 'Unknown preset. Available presets: {{known}}.',
    inference_weights_not_applicable:
      'Choosing weights does not apply here: it is only for LoRA versions in text-generation sessions.',
    instruction_probe_not_found: 'Instruction probe not found.',
    instruction_probe_running:
      'An instruction probe is already running in this session; wait for it to finish.',
    invalid_body: 'The request body must be a valid JSON object.',
    invalid_context_top_n:
      'The number of chunks in the context cannot be greater than the number of retrieved chunks (top_k).',
    invalid_role_name:
      'A role name starts with a lowercase letter and contains only letters, digits, “-” and “_” (2–40 characters).',
    judge_session_is_target:
      'The session being measured cannot be its own judge; choose a separate session for the judge.',
    judge_session_model_mismatch:
      'The judge session does not serve the set’s judge model ({{judge_model}}); choose a session opened with that base model.',
    judge_session_not_found: 'Judge session not found.',
    judge_session_project_mismatch:
      'The judge session and the evaluation set must be in the same project.',
    judge_session_required:
      'The judge {{judge_model}} runs only in an inference session: open a ready session with this model and choose it as the evaluation’s judge session.',
    judge_session_without_judge:
      'This set’s judge is turned off, so a judge session cannot be given.',
    last_project_owner:
      'The project’s last owner cannot be removed or demoted; make another member an owner first.',
    local_model_files_not_owned:
      'Only the files of a model uploaded from the browser are deleted; the server directory and the Ollama store are not touched.',
    local_model_not_found: 'The path does not exist.',
    local_model_path_invalid: 'The path must be absolute.',
    local_model_path_outside:
      'The path is outside the configured local model directories ({{roots}}), or it contains a symbolic link that leads outside them.',
    local_model_unrecognized:
      'This path is not a model Akort can read. Choose a Hugging Face folder (config.json and .safetensors files) or a .gguf file (for a split GGUF, its first part).',
    local_models_disabled:
      'No local model directory is configured: set LOCAL_MODELS_DIR in .env to an absolute path and restart the services (docs/install.md).',
    local_upload_bad_layout:
      'These files cannot be uploaded as one model. Choose a Hugging Face folder (config.json and at least one .safetensors file) or a single .gguf file, each file once.',
    local_upload_bad_name: 'Invalid file name.',
    local_upload_bad_type:
      '“{{file}}” cannot be uploaded: only model files are accepted. Pickle weights and .py files are refused for security.',
    local_upload_chunk_too_large: 'The upload chunk is too large.',
    local_upload_disk_full:
      'Not enough free disk space for this upload; a safety margin must stay free.',
    local_upload_exists: 'The target directory already exists.',
    local_upload_incomplete: 'The upload is not complete. Missing: {{missing}}.',
    local_upload_not_found: 'The upload, or this file in it, was not found.',
    local_upload_offset_mismatch:
      'The chunk does not continue where the file stops ({{received_bytes}} bytes received so far).',
    local_upload_size_mismatch: 'The chunk goes past the file’s declared size.',
    local_upload_too_large: 'The upload is too large.',
    memory_budget_full:
      'This needs about {{requested_mb}} MB, but the memory budget ({{budget_mb}} MB) is taken: running jobs hold {{held_mb}} MB and open sessions {{sessions_mb}} MB. Try again when a job finishes.',
    no_publishable_source:
      'This version comes from a template that produces a full model; Hub publishing currently supports a LoRA adapter or a completed merge/GGUF export. You can download the model files from the Files tab or with the “Packaged archive (zip)” export.',
    permission_scope_mismatch:
      'A project role can carry only project permissions; these are not: {{outside}}.',
    project_archived: 'The project is archived; unarchive it before making changes.',
    rag_index_not_found: 'Index not found.',
    read_only_global_only: 'Read-only applies only to global roles.',
    role_builtin: 'Built-in roles cannot be changed or deleted; create a custom role.',
    role_exists: 'A role with this name already exists.',
    role_in_use:
      'This role is still assigned ({{assigned}}); take it away from those users or project memberships first.',
    route_permission_missing: 'This endpoint has no permission definition, so access is closed.',
    session_target_task:
      'A session can be measured only on generation tasks; this set is “{{task_type}}”.',
    stream_query_token_disabled:
      'Tokens in the query string are not accepted; use a stream ticket.',
    stream_ticket_invalid: 'The stream ticket is invalid, expired or already used.',
    stream_ticket_scope_mismatch: 'This stream ticket was issued for a different stream.',
    target_ambiguous: 'A session target cannot be combined with a model version or checkpoint.',
    unknown_permission: 'Unknown permission: {{unknown}}.',
    unknown_project_role: 'Unknown project role. Valid roles: {{valid_roles}}.',
    unknown_stream_path: 'Unknown stream path.',
    memory_budget_too_small:
      'This needs about {{needed_mb}} MB of memory, but the job budget is {{budget_mb}} MB (after the operating system and platform share). Choose a smaller model or quantization.',
  },
  /**
   * Server explanations rebuilt in the interface language (lib/serverText.ts).
   * Keys are the server's stable `code`s; placeholders come from `detail` /
   * `params`. A key ending in `_<variant>` is picked through i18next context.
   */
  preflight: {
    gguf_not_trainable:
      '“{{model_name}}” is a GGUF model: quantized weights cannot be trained. Add the Hugging Face folder (safetensors) of the same model to the catalog and use the GGUF in an inference session.',
    inference_sessions_reserve_memory:
      'About {{reserved_mb}} is reserved for {{sessions}} open inference sessions; the estimate was compared with the remaining {{capacity_mb}}. Stop sessions to give training more room.',
    instruction_forgetting_risk:
      '{{epochs}} epochs over {{train_rows}} examples without an instruction-retention mix: the model may stop following language and format instructions. Mix in 10–20% of a dataset in the domain’s language that contains the instructions you want to keep, or use fewer epochs; measure the effect with the instruction probe.',
    instruction_mix_not_found: 'The instruction-retention dataset was not found.',
    instruction_mix_other_project: 'The instruction-retention dataset belongs to another project.',
    instruction_mix_same_dataset:
      'The instruction-retention dataset cannot be the training dataset itself.',
    instruction_mix_not_ready:
      'The instruction-retention dataset is {{status}}; it must be validated.',
    instruction_mix_format:
      'The instruction-retention dataset is {{dataset_format}}; it must be instruction, messages or sharegpt.',
    instruction_mix_small:
      'The requested share needs {{requested}} general examples and the dataset has {{available}}; all of them are mixed in and the share stays below the target.',
    training_backend_unsloth:
      'Training will run with Unsloth. VRAM and host RAM are estimated with Unsloth’s own formula, and measurements from Unsloth runs calibrate the estimate.',
    training_backend_auto_hf:
      'Training will run with Hugging Face (Transformers + PEFT); Unsloth cannot be used for this job for the reasons below.',
    unsloth_provider:
      'Unsloth runs only on the container provider (local-docker); this installation uses {{provider}}.',
    unsloth_node_unknown:
      'The worker node has not reported yet, so the NVIDIA GPU and the Unsloth image cannot be verified. Make sure the worker is running.',
    unsloth_requires_cuda:
      'Unsloth needs an NVIDIA GPU (CUDA); this node’s compute backend is {{backend}}.',
    unsloth_gpu_unsupported:
      'Unsloth supports GPUs from compute capability 7.0 (Volta) on; this GPU is {{compute_capability}}.',
    unsloth_image_missing:
      'The Unsloth image is not on this node: {{image}}. Build it with `make {{make_target}}`.',
    unsloth_quantization_unsupported:
      'The Unsloth path does not support {{quantization}} quantization. Choose 4bit-nf4 (QLoRA) or none (16-bit LoRA).',
    unsloth_model_unsupported:
      'The {{family}} architecture is not one Unsloth accelerates; this model trains with the Hugging Face backend.',
    unsloth_dropout_slow:
      'lora_dropout is {{lora_dropout}}: Unsloth’s fast LoRA path is used only when dropout is 0, so the LoRA layers run slower.',
    egress_not_enforced:
      "Network isolation cannot be enforced on this provider ({{provider}}); only Hugging Face offline mode is set. If the model is not in the host's Hugging Face cache, the download step will fail.",
    egress_model_cache_missing:
      "Network egress is off, but no shared model cache is configured, so '{{model}}' cannot be loaded without internet. Set TRAINING_HF_CACHE_VOLUME or allow egress.",
    egress_model_not_cached:
      "Network egress is off and '{{model}}' is not in the shared Hugging Face cache ({{hf_home}}). Download it into the cache first or allow egress for this job.",
    egress_model_cache_unknown:
      "Network egress is off; this server cannot check whether '{{model}}' is in the shared cache ({{hf_home}} is not readable). The job fails at load time if it is missing.",
    template_not_trainable:
      '{{template_key}} is not a training template; evaluations are started from the Evaluations page (POST /evaluations).',
    dataset_not_ready:
      'The dataset version is in the {{status}} state. Validation has to finish first.',
    format_mismatch:
      'The {{template_key}} template does not accept the {{dataset_format}} format. Accepted: {{accepted_formats}}.',
    dataset_format_config_mismatch:
      'The dataset is in the {{dataset_format}} format but the configuration says {{configured_format}}; training rows would be read incorrectly.',
    modality_mismatch:
      'The dataset modality is {{dataset_modality}}, but the template expects {{template_modality}}.',
    init_from_adapter_settings:
      'The previous version’s adapter is loaded with its own settings; these fields were taken from the source: {{summary}}.',
    preference_fields_removed:
      'Fields removed in TRL 1.x were ignored: {{summary}}. DPO now always runs with a reference (the base model with adapters disabled); choose ORPO for reference-free preference training. There is no separate prompt budget: prompt and response are truncated from the end at max_seq_length.',
    split_leakage:
      '{{pair_count}} near-duplicate train/eval pairs found; evaluation results may be optimistic.',
    multi_label_data:
      'The dataset is multi-label: in {{multi_label_rows}} rows the label is a list. Single-label training (problem_type = single_label) cannot read these rows; choose multi-label (multi_label).',
    dataset_required: 'Select a dataset version for this template.',
    base_model_required: 'Select a base model for this template.',
    model_modality_mismatch:
      '{{model_name}} is a {{model_modality}} model; the {{template_key}} template expects a {{template_modality}} model.',
    model_template_mismatch:
      '{{template_key}} needs a text-generating (causal LM) base model; {{model_name}} is catalogued for: {{model_tasks}}.',
    model_task_unverified:
      '{{model_name}} is not marked for the {{template_task}} task in the catalog; it works if the architecture fits, but it has not been verified.',
    quantization_unsupported:
      '{{quantization}} is not supported for {{model_name}}. Supported: {{supported}}.',
    hf_token_missing:
      '{{model_name}} is in a gated Hugging Face repository and no Hugging Face token is set; add one under Settings > Credentials.',
    gated_repo_access_denied:
      '{{model_name}} is in a gated Hugging Face repository and the configured token cannot access it. Request access from the owner at {{url}}, then try again.',
    bitsandbytes_unavailable:
      "bitsandbytes depends on CUDA kernels; this machine has the {{backend}} backend. Choose quantization='none' and optim='adamw_torch' (LoRA without quantization; outside CUDA the model loads in fp32).",
    bitsandbytes_unavailable_quantized_only:
      'bitsandbytes depends on CUDA kernels; this machine has the {{backend}} backend. This model is only catalogued for 4-bit/8-bit; choose a smaller model that runs without quantization.',
    quantization_auto: 'Quantization chosen automatically: {{quantization}}.',
    quantization_auto_fits:
      'Automatic choice: bf16 LoRA. The model fits in bf16 (estimate {{estimate_mb}} / {{capacity_mb}}), so it trains at the precision it is served with.',
    quantization_auto_too_large:
      'Automatic choice: QLoRA (4-bit NF4). bf16 LoRA does not fit on this card (estimate {{estimate_mb}} / {{capacity_mb}}). The adapter is attached to a bf16 base when served; the evaluation measures at served precision and may score lower than on the 4-bit base.',
    quantization_auto_model_requires:
      'Automatic choice: {{quantization}}; “{{model_name}}” can only be loaded quantized.',
    quantization_auto_no_bitsandbytes:
      'Automatic choice: LoRA without quantization; bitsandbytes needs CUDA, which this machine does not have (the model loads in fp32).',
    model_not_verified:
      'This model has not been verified on any GPU; the estimate is less certain.',
    model_verified_on_other_gpu:
      'This model was verified on {{verified_on}}; this machine has {{current}}. The estimate is less certain.',
    vram_exceeded:
      'Estimated VRAM is {{estimate_mb}} against a capacity of {{capacity_mb}}. This configuration cannot be queued.',
    vram_tight:
      'Estimated VRAM is {{utilization_fraction}} of capacity. This is tight: there is a risk of running out of memory, but you can continue.',
    soft_vram_limit_exceeded:
      'The estimate ({{estimate_mb}}) is above the max_vram_mb limit you set ({{soft_limit_mb}}).',
    host_ram_exceeded:
      'With these settings Unsloth uses ~{{estimate_mb}} of host RAM (layer boundaries are offloaded to the host); the job container limit is {{budget_mb}}. The job will be stopped for running out of host RAM.',
    host_ram_tight:
      'With these settings Unsloth uses ~{{estimate_mb}} of host RAM (layer boundaries are offloaded to the host); right now {{budget_mb}} of free memory can be given to the job. If memory is not freed, the job will be stopped for running out of host RAM.',
    host_ram_tight_hf:
      'Training uses ~{{estimate_mb}} of host RAM; right now {{budget_mb}} of free memory can be given to the job. Close other applications to free memory, otherwise the job will be stopped for running out of host RAM.',
    host_ram_exceeded_hf:
      'Training uses ~{{estimate_mb}} of host RAM; the job container limit is {{budget_mb}}. The job will be stopped for running out of host RAM.',
    seq_exceeds_model_context:
      'max_seq_length is {{max_seq_length}}; the model was trained with a context of at most {{context_length}} tokens. Position encoding may break down on longer sequences.',
    seq_exceeds_model_positions:
      'max_seq_length is {{max_seq_length}}; this encoder model has at most {{context_length}} positions. Training on longer sequences stops with an index error.',
    modality_disabled: 'The {{modality}} modality is disabled in this release.',
    init_from_invalid: 'This model version cannot be used as the starting point for this run.',
    disk_threshold_exceeded:
      'Disk usage is {{used_percent}} against a threshold of {{threshold_percent}}. New jobs are not queued; clean up old checkpoints.',
    queue_not_empty:
      'Jobs in the queue: {{active}}. GPU concurrency is 1, so this job will wait its turn.',
    queue_not_empty_parallel:
      'Jobs in the queue: {{active}}. GPU concurrency is {{gpu_concurrency}}: this job runs beside them if it fits the memory budget, otherwise it starts when a job finishes.',
    duration_exceeds_time_limit:
      'The estimated duration ({{estimate_seconds}}) exceeds the job time limit ({{limit_seconds}}).',
    duration_exceeds_time_limit_auto:
      'The estimated duration ({{estimate_seconds}}) exceeds the job time limit ({{limit_seconds}}). Training stops at the limit and resumes from its last checkpoint on its own ({{resumes_needed}} times).',
    duration_exceeds_time_limit_auto_short:
      'The estimated duration ({{estimate_seconds}}) exceeds the job time limit ({{limit_seconds}}). It needs {{resumes_needed}} resumes but the automatic resume limit is {{auto_resume_max}}: resume the rest by hand or lower max_steps.',
    duration_exceeds_time_limit_manual:
      'The estimated duration ({{estimate_seconds}}) exceeds the job time limit ({{limit_seconds}}). Automatic resume is off: training stops at the limit and you need to resume it from the last checkpoint by hand.',
    gpu_device_unknown:
      'The chosen card (GPU {{requested}}) is not on this machine. Leave the card on “Automatic” or pick another card from the list.',
    memory_budget_too_small:
      'Estimated memory {{estimate_mb}}; the machine’s job budget is {{budget_mb}} (after the operating system and platform share). Choose a smaller model, quantization or sequence length.',
    memory_wait:
      'This job will reserve ~{{need_mb}}; {{free_mb}} of the budget is free right now (running jobs {{held_mb}}, sessions {{sessions_mb}}). It waits in the queue and starts on its own when room frees up.',
  },
  vramSuggestion: {
    unsloth_zero_dropout:
      'Set lora_dropout to 0 (enables Unsloth’s fused LoRA kernels; activation memory drops 2.5-3.6×).',
    use_4bit: 'Switch to 4-bit NF4 quantization.',
    enable_grad_checkpointing: 'Turn on gradient_checkpointing.',
    reduce_batch:
      'Set per_device_batch_size to {{value}} and raise gradient_accumulation_steps by the same factor (the effective batch stays the same).',
    reduce_seq_len: 'Lower max_seq_length to {{value}}.',
    use_paged_optimizer: "Use optim='paged_adamw_8bit'.",
    reduce_lora_r: 'Set lora_r to {{value}}.',
    smaller_model:
      'This configuration is too much for this GPU. Choose a smaller base model (for example the 1.5B class).',
  },
  vramCalibration: {
    no_estimate: 'No estimate; the job may have been created before this field existed.',
    peak_unmeasured: 'Peak VRAM could not be measured; this host may not report GPU memory.',
    within_tolerance: 'The estimate matches the measured peak.',
    under:
      'The estimate was LOWER than measured: the zone shown for this configuration was more optimistic than reality. Take this deviation into account before raising the batch under the same conditions.',
    over: 'The estimate was HIGHER than measured: the hardware was shown as fuller than it was; a larger batch can be tried under the same conditions.',
  },
  judgeCheck: {
    no_readable_score:
      'The judge produced no readable score for any sample; discrimination could not be measured.',
    all_same_score:
      'The judge gave every sample the same score; the score does not discriminate and cannot be used for comparison.',
    degenerate_criteria:
      'These criteria gave every sample the same score and measure nothing: {{criteria}}.',
    distinct_scores: 'Scores took {{distinct_scores}} distinct values.',
    parse_rate_unknown: 'The unreadable-answer rate was not computed.',
    parse_failures_high:
      '{{unreadable_fraction}} of samples could not be scored: the judge did not produce a readable number. The mean represents only the parseable minority; choose a more capable judge model.',
    parse_failures_low: 'Unreadable-answer rate: {{unreadable_fraction}}.',
    reference_not_run: 'The reference check was not run (reference_probe may be off).',
    reference_higher: "The gold answer scored {{gap}} points higher than the model's answer.",
    reference_not_higher:
      "The gold answer did not score higher than the model's answer (difference {{gap_delta}}). There are two readings: the judge may not discriminate, or the model may truly be at reference level. Either way these scores CANNOT separate the model from the reference; check a few samples by hand.",
    position_not_run:
      "The position swap was not run, or no pair produced a readable preference; the judge's position bias is unknown.",
    position_failed:
      'The judge shows position bias or inconsistency (first-slot rate {{first_position_rate}}, unbiased value 0.50; conflict rate {{conflict_rate}}).',
    position_biased:
      'The judge systematically prefers answers by their slot (first-slot rate {{first_position_rate}}, unbiased value 0.50). Change the rubric or the judge model before using these scores for comparison.',
    position_biased_first:
      'The judge systematically prefers the answer in the first slot (first-slot rate {{first_position_rate}}, unbiased value 0.50). Change the rubric or the judge model before using these scores for comparison.',
    position_biased_second:
      'The judge systematically prefers the answer in the second slot (first-slot rate {{first_position_rate}}, unbiased value 0.50). Change the rubric or the judge model before using these scores for comparison.',
    position_inconsistent:
      'The same pair got two different decisions in the two orders (conflict rate {{conflict_rate}}). The judge does not produce a consistent preference.',
    position_underpowered:
      'Only {{pair_count}} pairs were compared; at that size the rate itself is noise. At least {{minimum_pairs}} pairs are recommended.',
    position_caveat:
      'Only {{pair_count}} readable pairs ({{unreadable_count}} unreadable; at least {{minimum_pairs}} needed).',
    position_unreliable:
      'Only {{pair_count}} readable pairs ({{unreadable_count}} unreadable; at least {{minimum_pairs}} needed). With this little evidence the absence of bias cannot be claimed; it counts as not measured.',
    position_passed:
      'First-slot rate {{first_position_rate}} (unbiased value 0.50), conflict rate {{conflict_rate}}.',
    position_no_decision: 'The judge did not state a readable preference for any pair.',
    human_not_compared:
      "Not compared with a human reference set; the judge's validity rests only on its own internal consistency.",
    human_below_floor:
      'Human agreement kappa={{kappa}} ({{interpretation}}), required floor {{floor}}. Raw agreement looks like {{raw_agreement_fraction}}, but {{inflation_points}} points of it are due to chance.',
    human_underpowered:
      'Human agreement kappa={{kappa}}, but over only {{item_count}} items (at least {{minimum_items}} needed); at that size kappa is noise and does not count as measured.',
    human_passed: 'Human agreement kappa={{kappa}} ({{interpretation}}).',
    kappa: {
      hesaplanamadi: 'not computable',
      sanstan_kotu: 'worse than chance',
      yok_denecek_kadar_az: 'slight',
      zayif: 'fair',
      orta: 'moderate',
      iyi: 'substantial',
      cok_iyi: 'almost perfect',
    },
  },
  hardwareNote: {
    fallback_assumed:
      'Hardware could not be measured; this profile is an ASSUMPTION ({{assumed_memory_gb}} GB). Run the host agent with `make agent` for real values, or pick a profile on the Hardware page.',
    measured_profile: 'This profile was built from values MEASURED on your machine.',
    custom_profile:
      'This profile was built from values entered by hand; it was not measured on the machine.',
    spec_from_catalog:
      'Some values are the manufacturer’s figures ({{profile_name}}), not measured. Memory, cores and RAM were measured on this machine.',
    spec_from_catalog_bandwidth_tdp:
      'Bandwidth and TDP are the manufacturer’s figures ({{profile_name}}), not measured. Memory, cores and RAM were measured on this machine.',
    spec_from_catalog_bandwidth:
      'Bandwidth is the manufacturer’s figure ({{profile_name}}), not measured. Memory, cores and RAM were measured on this machine.',
    spec_from_catalog_tdp:
      'TDP is the manufacturer’s figure ({{profile_name}}), not measured. Memory, cores and RAM were measured on this machine.',
    bandwidth_unmeasured:
      'Memory bandwidth has not been measured, so no tokens/s estimate is given. Measure it on your own machine with `make agent-once`.',
    mps_no_bitsandbytes:
      'bitsandbytes depends on CUDA, so 4-bit/8-bit QLoRA is not available on Apple Silicon. Small models can be trained with LoRA without quantization; the model loads in fp32 (4 bytes per parameter).',
    mps_no_docker_gpu:
      'Docker cannot reach the GPU on macOS; training runs with the host process runner.',
    mps_shared_memory:
      'Memory is shared with the CPU; with large models the system starts swapping and speed drops sharply.',
    rocm_unverified:
      'ROCm support is not verified in this release; the capacity calculation is informational.',
    cpu_slow:
      'CPU training is only for very small models and validation; it is {{slowdown_min}}–{{slowdown_max}}× slower than a GPU.',
    spark_unified_memory:
      'Unified memory: {{total_gb}} GB is shared between CPU and GPU (the operating system sees ~{{visible_gib}} GiB); the usable share is an unmeasured assumption.',
    spark_arm64_images:
      'The CPU is aarch64. The default training images are linux/amd64; this machine needs NGC-based arm64 images: make build-training-spark.',
    spark_host_lockup:
      'Running out of memory can lock up the host instead of raising a Python OOM; TRAINING_CUDA_MEMORY_FRACTION sets a per-process cap (docs/hardware/dgx-spark.tr.md).',
    spark_bandwidth_reported:
      "Bandwidth is the manufacturer's reported value, not a measurement. To measure it on your own machine: make agent-once",
  },
  capacityBlocker: {
    unknown_quantization: 'Unknown quantization: {{quantization}}.',
    unknown_quantization_assumed_bf16: 'Unknown quantization ({{quantization}}); bf16 was assumed.',
    bitsandbytes_unavailable:
      'bitsandbytes depends on CUDA, so training with 4-bit/8-bit quantization is not possible on Apple Silicon. Use LoRA without quantization (the model loads in fp32).',
    quantization_backend_mismatch:
      '{{quantization}} is not supported on the {{backend}} backend. Supported backends: {{supported_backends}}.',
    requires_prequantized_base:
      '{{quantization}} needs a base model that is ALREADY in this format; nothing is quantized during training.',
    paged_optimizer_unavailable: 'Paged optimizers only run on CUDA; use `adamw_torch`.',
    cpu_full_finetune: 'Full fine-tuning on a CPU does not finish in practice.',
    mlx_requires_apple: 'The MLX format only runs on Apple Silicon.',
    fp8_unsupported:
      'FP8 needs an Ada ({{required_capability}}) or newer GPU; this GPU is {{compute_capability}}.',
    bandwidth_unknown:
      'Memory bandwidth is unknown for this hardware, so no tokens/s estimate was produced. Run the host agent (it measures by default): make agent',
  },
  evidenceSpec: {
    accuracy: 'correct predictions / total samples',
    f1_micro:
      '2TP / (2TP + FP + FN) across classes (equals accuracy when there are no out-of-label predictions)',
    f1_macro: 'unweighted mean of per-class F1',
    f1_weighted: 'support-weighted mean of per-class F1',
    pr_auc: 'area under the precision-recall curve',
    roc_auc: 'area under the ROC curve',
    brier_score: 'sum of (probability - outcome)^2 / total samples',
    expected_calibration_error: 'weighted mean of the per-bin |confidence - accuracy| gap',
    eval_loss: 'mean per-sample response-token loss (prompt tokens masked)',
    perplexity: 'exp(eval_loss)',
    eval_loss_full_sequence: 'mean per-sample loss over the full sequence (prompt included)',
    perplexity_full_sequence: 'exp(eval_loss_full_sequence)',
    exact_match: 'exactly matching answers / total samples',
    rouge_l: 'mean per-sample ROUGE-L F1',
    exact_match_normalized: 'exact matches on normalized text / all samples',
    rouge_l_normalized: 'mean per-sample ROUGE-L F1 on normalized text',
    judge_score: 'mean of rubric scores',
    wer_raw: 'edit distance / reference word count',
    wer_normalized: 'edit distance / reference word count (normalized text)',
    cer_raw: 'edit distance / reference character count',
    cer_normalized: 'edit distance / reference character count (normalized text)',
    rtf: 'total processing time / total audio duration',
    mrr: 'reciprocal rank of the first relevant result, averaged over queries',
    recall_at_k: 'relevant results in the top k / all relevant, averaged over queries',
    hit_rate_at_k: 'queries with at least one relevant result in the top k / all queries',
    ndcg_at_k: 'DCG@k / ideal DCG@k (ideal from the total relevant count), over queries',
  },
  jobFailure: {
    outputLabel: 'Raw output',
    outputHint: 'Container and script output, shown as recorded (not translated).',
    runtime: 'The container exited with a runtime error.',
    oom: 'GPU memory ran out (OOM).',
    host_oom:
      'The container exceeded its host RAM limit ({{limit_mb}}) and was stopped (OOMKilled).',
    host_oom_unlimited: 'The host ran out of RAM; the kernel stopped the container (OOMKilled).',
    cancelled: 'Cancelled by the user.',
    cancel_forced:
      'Cancelled, but the process did not exit within {{grace_seconds}} and was killed; the checkpoint at cancellation may not have been written. The last uploaded checkpoint is valid.',
    cancel_signal:
      'Cancelled, but the process did not exit cleanly (terminated by signal {{signal}}); the checkpoint at cancellation may not have been written. The last uploaded checkpoint is valid.',
    cancel_crashed:
      'The process crashed during cancellation (exit code {{exit_code}}); the cancellation checkpoint may not have been written.',
    killed_by_signal: 'The process was terminated by signal {{signal}}.',
    process_not_found: 'The process could not be found.',
    training_failed: 'Training failed.',
    cancelled_in_queue: 'Cancelled while queued.',
    cancelled_after_orphan: 'Cancelled after the worker connection was lost.',
    orphaned: 'The worker heartbeat stopped. You can resume from the last checkpoint.',
    inference_launch_failed: 'The inference engine could not be started.',
    inference_startup_timeout:
      'The inference engine was not ready within {{seconds}} s and was stopped.',
    inference_exited:
      'The inference engine exited before it was ready. See the engine output for details.',
    inference_crashed:
      'The inference engine exited while running. See the engine output for details.',
    inference_failed: 'The inference session failed.',
    inference_benchmark_not_ready: 'The session was not ready when the benchmark started.',
    inference_benchmark_no_success: 'No request succeeded.',
    inference_probe_not_ready: 'The session was not ready; the probe could not start.',
    inference_probe_no_answer: 'No probe got an answer; check the engine output.',
    worker_stopped:
      'The worker was stopped (restart or update); training was interrupted. You can resume from the last checkpoint.',
    unsupervised_stopped:
      'No worker was running this training; the orphaned training was stopped. You can resume from the last checkpoint.',
    training_timeout:
      'Training exceeded its {{hours}}-hour limit and was stopped (TRAINING_JOB_TIMEOUT_HOURS). You can resume from the last checkpoint.',
    job_worker_stopped:
      'The worker was stopped (restart or update); the job was interrupted. Start it again.',
    job_unsupervised:
      'No worker was running this job; the orphaned job was stopped. Start it again.',
    job_timeout: 'The job exceeded its {{hours}}-hour limit and was stopped. Start it again.',
    disk_full:
      'Disk usage reached {{percent}}%, above the runtime stop threshold ({{threshold}}%, DISK_RUNTIME_STOP_PERCENT); training was stopped after writing a checkpoint. Free some space and resume from the last checkpoint.',
    runner_error:
      'The worker running this training hit an unexpected error; training was stopped. You can resume from the last checkpoint.',
    job_runner_error:
      'The worker running this job hit an unexpected error; the job was stopped. Start it again.',
    queue_lost:
      'The job lost its queue entry a second time and no worker picked it up. Check Redis and the GPU worker, then restart the job.',
    training_launch_failed: 'The training container could not be started.',
    post_processing: 'Training finished, but the post-processing steps failed.',
    data_error: 'The training script reported a data error.',
    non_finite_loss:
      'The loss or gradient is not finite (NaN/inf); training was stopped because the weights broke.',
    validation: 'The training configuration could not be validated.',
    infrastructure: 'The job could not complete because of an infrastructure error.',
    evaluation_failed: 'The evaluation failed.',
    evaluation_cancelled: 'The evaluation was cancelled by the user.',
    rag_index_cancelled: 'Indexing was cancelled by the user.',
    rag_evaluation_cancelled: 'The retrieval evaluation was cancelled by the user.',
    export_runtime: 'The export exited with a runtime error. See the log for details.',
    export_oom: 'Memory ran out during the export (OOM).',
    export_host_oom:
      'Memory ran out during the export: it went over its {{limit_mb}} limit. Free memory on the machine or raise the limit (TRAINING_JOB_MEMORY_HEADROOM_MB, TRAINING_JOB_MEMORY_LIMIT_MB).',
    export_cancelled: 'The export was cancelled by the user.',
    export_failed: 'The export failed.',
    export_orphaned:
      'The worker running the export stopped responding and the job never finished. You can restart it.',
    export_launch_failed: 'The export container could not be started.',
    rag_indexing_exit: 'The indexing container exited with code {{exit_code}}.',
    rag_indexing_exit_runtime:
      'The indexing container exited with a runtime error (exit code {{exit_code}}).',
    rag_indexing_exit_oom:
      'The indexing container ran out of memory (OOM, exit code {{exit_code}}).',
    rag_indexing_exit_cancelled: 'The indexing container was cancelled (exit code {{exit_code}}).',
    rag_query_embedding_exit: 'The query embedding container exited with code {{exit_code}}.',
    rag_query_embedding_exit_runtime:
      'The query embedding container exited with a runtime error (exit code {{exit_code}}).',
    rag_query_embedding_exit_oom:
      'The query embedding container ran out of memory (OOM, exit code {{exit_code}}).',
    rag_query_embedding_exit_cancelled:
      'The query embedding container was cancelled (exit code {{exit_code}}).',
    rag_reranking_exit: 'The reranking container exited with code {{exit_code}}.',
    rag_reranking_exit_runtime:
      'The reranking container exited with a runtime error (exit code {{exit_code}}).',
    rag_reranking_exit_oom:
      'The reranking container ran out of memory (OOM, exit code {{exit_code}}).',
    rag_reranking_exit_cancelled:
      'The reranking container was cancelled (exit code {{exit_code}}).',
    rag_index_failed: 'Indexing failed.',
    rag_evaluation_failed: 'The retrieval evaluation failed.',
  },
  questionText: {
    annexBadge: 'Annex XI {{item}}',
    sections: {
      motivation: 'Motivation',
      composition: 'Composition',
      collection: 'Collection process',
      preprocessing: 'Preprocessing and labeling',
      uses: 'Uses',
      maintenance: 'Maintenance',
      use: 'Use',
      limitations: 'Limitations',
      accountability: 'Accountability',
    },
    datasheet: {
      purpose: 'For what purpose was the dataset created?',
      creators: 'Who created it, and on whose behalf?',
      instances: 'What does each instance represent (document, event, conversation...)?',
      sampling: 'Is it the whole population or a sample? If a sample, how was it selected?',
      sensitive_content:
        'Does it contain personal data or sensitive content (health, identity, location...)?',
      known_gaps:
        'What are the known gaps? Which groups, situations or languages are not represented?',
      collection_process: 'How was the data collected (source, tool, people)?',
      consent: 'Is there consent from the data subjects or another legal basis?',
      collection_period: 'Over what time period was it collected?',
      cleaning: 'Which cleaning and filtering steps were applied?',
      labeling: 'How were the labels produced, and by whom?',
      intended_uses: 'Which uses is it suitable for?',
      unsuitable_uses: 'Which uses is it NOT suitable for?',
      maintainer: 'Who maintains it, and where should errors be reported?',
    },
    declarations: {
      intended_use:
        'Which tasks was the model built for, and what kinds of systems is it meant to be integrated into?',
      acceptable_use_policy: 'Acceptable use policy: which uses are PROHIBITED or unsuitable?',
      known_limitations: 'Known limitations and failure modes (in addition to the measured ones)?',
      contact: 'Where should questions and incident reports about the model be sent?',
    },
  },
  dossierText: {
    disclaimer:
      'This file follows the structure of Annex XI of the EU AI Act and shows the evidence for each item. It is not a legal conformity assessment.',
    title_1a: 'Tasks and integration',
    requirement_1a:
      'The tasks the model is intended to perform and the type and nature of AI systems in which it can be integrated.',
    title_1b: 'Acceptable use',
    requirement_1b: 'The acceptable use policies applicable.',
    title_1c: 'Release and distribution',
    requirement_1c: 'The date of release and the methods of distribution.',
    title_1d: 'Architecture and parameters',
    requirement_1d: 'The architecture and the number of parameters.',
    title_1e: 'Modality and format',
    requirement_1e: 'The modality and format of inputs and outputs.',
    title_1f: 'License',
    requirement_1f: 'The license.',
    title_2a: 'Integration tools',
    requirement_2a:
      'The technical means (instructions of use, infrastructure, tools) required for the model to be integrated into AI systems.',
    title_2b: 'Design and training method',
    requirement_2b:
      'The design specifications and training process: methodologies, key design choices and what the model is designed to optimise for.',
    title_2c: 'Data: type, provenance, curation',
    requirement_2c:
      'Training, testing and validation data: type and provenance, curation methodologies, number of data points and scope; how the data was obtained and selected.',
    title_2c_bias: 'Data unsuitability and bias detection',
    requirement_2c_bias:
      'Measures taken to detect the unsuitability of data sources and identifiable biases.',
    title_2d: 'Computational resources',
    requirement_2d:
      'The computational resources used to train the model (e.g. number of floating point operations), training time and other relevant details.',
    title_2e: 'Energy consumption',
    requirement_2e:
      'Known or estimated energy consumption. If unknown, it may be based on the computational resources used.',
    title_s2_1: 'Evaluation strategy',
    requirement_s2_1:
      'Evaluation strategies and results: criteria, metrics and the methodology for identifying limitations.',
    title_s2_2: 'Adversarial testing',
    requirement_s2_2:
      'Measures taken for internal and/or external adversarial testing (red teaming).',
    title_s2_3: 'System architecture',
    requirement_s2_3:
      'The system architecture, explaining how software components build on or feed into each other and integrate into the overall processing.',
    topic_govern_1_1: 'Legal and regulatory requirements are understood and managed',
    topic_govern_2_1: 'Roles, responsibilities and lines of communication are documented',
    topic_map_1_1: 'Intended purpose and context are documented',
    topic_map_4_1: 'Legal and technical risks of third-party data and components',
    topic_measure_2_5: 'Validity and reliability are demonstrated',
    topic_measure_2_11: 'Fairness and bias are evaluated',
    topic_measure_2_12: 'The environmental impact of training is assessed and documented',
    topic_manage_4_1: 'Post-deployment monitoring',
    note_manage_4_1:
      'The platform does not provide production serving (only time-limited development inference sessions); post-deployment monitoring is the responsibility of the system that runs the model.',
  },
  dossierSummary: {
    intended_use_missing: 'The intended use has not been declared.',
    policy_missing: 'No acceptable use policy has been declared.',
    release_exported:
      'Version created on {{created_date}}; {{export_count}} distribution formats produced.',
    release_not_exported: 'Version created on {{created_date}}; not exported yet.',
    param_count_missing: 'The base model’s parameter count is not recorded.',
    architecture: '{{family}} family, {{param_count}} parameters.',
    architecture_adapter: '{{family}} family, {{param_count}} parameters; LoRA adapter.',
    architecture_full: '{{family}} family, {{param_count}} parameters; full weights.',
    training_data_missing: 'No record of the training data.',
    modality: 'Modality: {{modality}}; task: {{task_type}}; data format: {{data_format}}.',
    licenses: 'Base model: {{base_license}}; dataset: {{data_license}}.',
    no_training_job: 'No source training job.',
    integration:
      'A usage example is in the model card; the library versions needed to load it were measured in the training container.',
    design:
      'Template {{template_key}} v{{template_version}}; seed {{seed}}; the resolved configuration is recorded.',
    data_documented:
      '{{row_count}} examples, content hash and split measured; provenance and curation declared in the datasheet.',
    datasheet_incomplete: 'Unanswered required questions in the datasheet: {{missing_count}}.',
    leakage_not_scanned: 'No train/eval leakage scan has been run.',
    leakage_scan: 'Leakage scan ({{method}}, threshold {{threshold}}): {{pair_count}} pairs.',
    minority_ratio: 'Minority class ratio {{minority_ratio}}.',
    subgroup_evaluations: 'Evaluations with subgroup analysis: {{evaluation_count}}.',
    no_subgroup_analysis: 'No subgroup analysis was done.',
    duration_missing: 'The training duration is not recorded.',
    flops: '{{total_flops}} FLOPs.',
    no_flops: 'The FLOP counter did not report.',
    duration: 'Duration {{duration_seconds}}.',
    accelerator: 'Accelerator: {{accelerator}}.',
    unknown_accelerator: 'Accelerator unknown.',
    energy_measured: '{{kwh}} kWh measured (coverage {{coverage_fraction}}).',
    energy_with_carbon:
      '{{kwh}} kWh measured (coverage {{coverage_fraction}}); ~{{carbon_grams}} g CO2e.',
    energy_reason: 'Energy could not be measured.',
    energy_reason_power_not_reported:
      'This hardware reports no power measurement (Apple MPS and some NVIDIA cards without a power counter); energy was not measured.',
    energy_reason_no_continuous_window: 'The power samples do not form a continuous window.',
    energy_reason_partial_coverage: 'Power telemetry covers only part of the run.',
    energy_reason_run_in_progress:
      'The run is still going; the value so far is not the run’s energy.',
    energy_reason_telemetry_exceeds_run:
      'Telemetry is longer than the run and the run’s window is unknown; the run’s share of the energy cannot be separated.',
    energy_derived:
      'Based on the computational resources, as Annex XI 2(e) allows (see 2d); no kWh value was produced.',
    energy_missing: 'Energy could not be measured and there is no compute record to base it on.',
    evaluations_complete:
      'Evaluations with complete evidence: {{evaluation_count}}; every metric comes with n, confidence interval, split hash and suite version.',
    evidence_incomplete: 'No evaluation has complete evidence lines; re-run the evaluation.',
    not_evaluated: 'The model has not been evaluated.',
    red_teaming_out_of_scope:
      'Adversarial testing (red teaming) is outside the platform’s scope; bringing it in would need a separate architecture decision (ADR). Section 2 is mandatory only for models with systemic risk.',
    system_architecture_out_of_scope:
      'This file documents a MODEL; the architecture of the system that contains it is the integrator’s responsibility.',
  },
  promoteGate: {
    mock_version: 'Versions derived from a mock (DEMO) run cannot be promoted to the registry.',
    no_gold_suite: 'The project has no gold set; the gate was not applied.',
    not_evaluated_on_gold:
      'This version has not been evaluated on the gold set. Run the gold set evaluation first.',
    first_promote: 'There is no promoted version yet; this is the first promotion.',
    incumbent_not_evaluated:
      'The current version has no gold set result; no comparison could be made.',
    precision_mismatch:
      'The candidate and the current version were measured at different precisions (candidate `{{candidate}}`, current `{{incumbent}}`); the comparison is invalid. Re-evaluate the current version on the gold suite.',
    precision_mismatch_unrecorded:
      'The current version’s measurement precision was not recorded (it predates the record; on CUDA it was usually a 4-bit base); the candidate was measured with `{{candidate}}`. Re-evaluate the current version on the gold suite.',
    metric_not_comparable:
      'The “{{metric}}” metric could not be compared; the gate was not applied.',
    better:
      'Better than the current version on the gold set “{{metric}}” metric ({{candidate}} / {{incumbent}}).',
    noise_caveat:
      'However, the difference is smaller than the measurement uncertainty: on this gold set a difference this size cannot be told apart from noise.',
    no_difference:
      'NO difference on the gold set “{{metric}}” metric ({{candidate}}). Not promoted, because it was not shown to be better.',
    below_detectable:
      'The difference on the gold set “{{metric}}” metric is BELOW the measurement uncertainty ({{candidate}} / {{incumbent}}). On this gold set ({{sample_count}} examples) a difference this size cannot be told apart from noise; not promoted.',
    worse:
      'WORSE than the current promoted version on the gold set “{{metric}}” metric ({{candidate}} / {{incumbent}}). Promotion blocked.',
    dossier_incomplete:
      'The compliance dossier is incomplete ({{missing_items}}); a version with missing evidence cannot be promoted.',
    dossier_incomplete_also:
      'Also, the compliance dossier is incomplete ({{missing_items}}); a version with missing evidence cannot be promoted.',
  },
  trainingBackend: {
    hf: 'Hugging Face (Transformers + PEFT)',
    unsloth: 'Unsloth',
  },
  configValue: {
    instruction_guard: {
      off: 'off',
      measure: 'measure only',
      stop: 'measure and stop on a drop',
    },
    quantization: {
      auto: 'automatic (bf16 LoRA if it fits, otherwise 4-bit QLoRA)',
      none: 'none (not quantized)',
      '8bit': '8-bit',
      '4bit-nf4': '4-bit NF4',
    },
    training_backend: {
      auto: 'auto (Unsloth on NVIDIA when possible)',
      hf: 'Hugging Face (Transformers + PEFT)',
      unsloth: 'Unsloth (NVIDIA only)',
    },
    class_weighting: {
      none: 'none',
      balanced: 'balanced',
    },
    augmentation: {
      none: 'none',
      light: 'light',
      medium: 'medium',
      strong: 'strong',
    },
  },
  hubBlocker: {
    hf_publish_token_missing:
      'No Hugging Face publish token is configured. Enter a token with write permission under Settings > Credentials > Publish token; the download token is not used for publishing.',
    mock_version_not_allowed:
      'DEMO (mock) versions cannot be published. The weights do not come from a real training run.',
    no_source_checkpoint: 'This version has no source checkpoint; there are no weights to upload.',
    base_license_unknown:
      'The base model’s license is unknown. Verify the license before distributing derived weights.',
    dossier_incomplete:
      'The compliance dossier is incomplete: {{missing_items}}. Complete the missing items before publishing.',
    version_not_validated:
      'The version status is “{{status}}”. Publishing an unvalidated model publicly can have unexpected consequences.',
    no_publishable_source:
      'This version comes from a template that produces a full model; Hub publishing currently supports a LoRA adapter or a completed merge/GGUF export. You can download the model files from the Files tab or with the “Packaged archive (zip)” export.',
  },
  credentialCheck: {
    hf_authenticated: 'Hugging Face account: {{account}} · token name: {{token_name}}',
    hf_invalid: 'The token is invalid or revoked: Hugging Face did not authenticate it.',
    hf_unreachable: 'Hugging Face could not be reached; the token was not tested.',
    hf_download_read_only: 'Read-only: the right choice for downloads.',
    hf_download_can_write:
      'Write access: broader than a download token needs. A read-only token is recommended.',
    hf_gated_granted: '{{repo}}: access granted',
    hf_gated_denied:
      '{{repo}}: no access. Request access on the repository page; once approved this token is enough.',
    hf_gated_unknown: '{{repo}}: access could not be checked',
    hf_no_gated_models: 'The catalog has no gated models; nothing to check.',
    hf_publish_can_write: 'Write access: can publish to the Hub.',
    hf_publish_read_only: 'Read-only: cannot publish to the Hub. Enter a token with write access.',
    hf_publish_namespaces: 'Can publish to: {{namespaces}}',
    hf_publish_no_namespace: 'This token cannot write a repository anywhere; publishing will fail.',
    hf_extra_permissions:
      'Broader permissions than needed: {{permissions}}. A new fine-grained token with only the needed permissions is recommended.',
    hf_classic_write:
      'A classic “Write” token can write to the whole account. A fine-grained token with only the needed permissions is recommended.',
    kaggle_authenticated: 'Kaggle authenticated the token.',
    kaggle_invalid: 'The Kaggle token is invalid or revoked.',
    kaggle_unreachable: 'Kaggle could not be reached; the token was not tested.',
  },
  tokenScope: {
    read: 'Read: projects, datasets, runs, evaluations, models.',
    datasets_write: 'Dataset upload, validation, datasheet and labeling.',
    training_write:
      'Start and cancel training, sweep, evaluation and RAG jobs; open inference sessions and chat with them.',
    models_write: 'Model version status, declarations and exports.',
  },
  runPreviewText: {
    egress_open:
      'Network access is open (ALLOW_TRAINING_EGRESS=true): the model can be downloaded from Hugging Face.',
    egress_isolated:
      'Network egress is off: the job runs on the `{{network}}` network, which has no internet access and reaches only MinIO, MLflow and the API. The model is read from the shared HF cache.',
    egress_not_enforced:
      'This provider cannot restrict the network at the network level; only Hugging Face offline mode is enabled.',
    job_token: 'Short-lived token issued only for this run.',
    s3_scoped: 'Temporary credential per job, authorized only for this job’s prefix (MinIO STS).',
    s3_root: 'MinIO root credential (S3_CREDENTIAL_MODE=root).',
    hf_offline: 'Network egress is off; the model is read only from the cache.',
    hf_token_configured:
      'Gated/private model: the download token (Settings > Credentials) is given to this job.',
    hf_token_not_needed: 'NOT GIVEN: the model is public; the job downloads without a token.',
    hf_token_missing: 'NOT CONFIGURED — gated models cannot be downloaded.',
    config_json_path: 'This JSON is available inside the container as `/workspace/config.json`.',
    placeholder_ids:
      '`run_id` and `mlflow_run_id` are generated when the run is queued; they are placeholders here.',
    dataset_copy:
      'Dataset files are copied under `/workspace/data`; the split manifest is computed ONCE on the platform and the container only applies it.',
    secrets_hidden: 'Secret values are not shown; only which variable is passed is listed.',
    exit_0: 'success',
    exit_1: 'general error',
    exit_2: 'out of memory (OOM)',
    exit_3: 'cancelled (clean exit after SIGTERM)',
  },
  localModels: {
    title: 'Local models',
    subtitle:
      'Add a model to the catalog from the server model directory, the Ollama store or your computer. A Hugging Face folder is used in training, sessions and evaluation; a GGUF in inference sessions (llama.cpp).',
    button: 'Local model',
    tabs: {
      server: 'Models on the server',
      upload: 'Upload from computer',
      added: 'Added',
    },
    disabledTitle: 'No local model directory configured',
    disabled:
      'Set LOCAL_MODELS_DIR (and optionally OLLAMA_MODELS_DIR) in the server .env to an absolute path, then restart the services. The directory is mounted into the API, the workers and the job containers at the same path.',
    roots: 'Scanned directories:',
    empty:
      'No models were found in the directories. Put a Hugging Face folder (config.json + .safetensors) or a .gguf file there, or upload one from your computer.',
    truncated: 'The list is limited to the first 500 models.',
    files: '{{count}} files',
    imported: 'in catalog',
    inspect: 'Inspect',
    size: 'Size',
    displayName: 'Name in the catalog',
    addToCatalog: 'Add to catalog',
    done: '{{name}} was added to the catalog.',
    ggufOnlyInference:
      'GGUF is a quantized inference format: it is served by llama.cpp in a session, and evaluation and RAG answers go through that session. Training needs the Hugging Face folder of the same model.',
    warnings: {
      param_count_estimated:
        'The parameter count could not be read from the safetensors header; it was estimated from the file size, so the memory estimate is approximate.',
      no_chat_template:
        'This GGUF carries no chat template: llama.cpp uses its default template. Export the model with its own template or use the completions endpoint.',
    },
    sources: {
      hf: 'Hugging Face',
      local: 'Server directory',
      ollama: 'Ollama',
      upload: 'Upload',
    },
    upload: {
      hint: 'Choose a single .gguf file or a Hugging Face folder (config.json, .safetensors and tokenizer files). Files are uploaded in chunks; if the connection drops the upload resumes where it stopped.',
      pickGguf: 'Choose GGUF file',
      pickFolder: 'Choose folder',
      selected: '{{format}} · {{count}} files · {{size}}',
      skipped: '{{count}} files will not be uploaded: {{files}}',
      badSelection:
        'The selection has no model to upload: choose a single .gguf file or a folder with config.json.',
      name: 'Model name',
      start: 'Upload',
      progress: '{{sent}} / {{total}}',
      uploaded: 'Upload finished; inspecting the model.',
      cancelled: 'Upload cancelled; partial files were deleted.',
      disabled: 'Uploading needs a writable local model directory: set LOCAL_MODELS_DIR in .env.',
    },
    added: {
      empty: 'No local models added yet.',
      remove: 'Remove',
      removeNamed: 'Remove {{name}}',
      removeHint:
        'If unused the entry is deleted; if a training, version or session record used it, it is disabled.',
      deleteFiles: 'Also delete the uploaded files',
      confirm: 'Remove',
      removed: '{{name}} was removed from the catalog.',
      disabled: '{{name}} was used, so it was disabled instead of deleted.',
    },
  },
  runWarnings: {
    openResumeJob: 'Open the resumed job',
    titles: {
      eta_exceeds_time_limit: 'Training will exceed the time limit',
      auto_resumed: 'Automatic resume',
      auto_resume_skipped: 'Not resumed automatically',
    },
    eta_exceeds_time_limit:
      'At this speed training takes about {{projected_seconds}}; the job time limit is {{limit_seconds}}. It stops at about step {{stop_step}}.',
    eta_exceeds_time_limit_auto:
      'At this speed training takes about {{projected_seconds}}; the job time limit is {{limit_seconds}}. It stops at about step {{stop_step}} and resumes from its last checkpoint on its own (at most {{auto_resume_max}} times).',
    eta_exceeds_time_limit_manual:
      'At this speed training takes about {{projected_seconds}}; the job time limit is {{limit_seconds}}. It stops at about step {{stop_step}}; automatic resume is off, so resume it from the last checkpoint by hand.',
    auto_resumed:
      'The job time limit was reached. Training is resuming on its own from the checkpoint at step {{resume_step}} (automatic resume {{attempt}}/{{max_attempts}}).',
    auto_resume_skipped: 'The job time limit was reached; training was not resumed automatically.',
    auto_resume_skipped_disabled:
      'The job time limit was reached; automatic resume is off (TRAINING_AUTO_RESUME_MAX=0). You can resume from the last checkpoint by hand.',
    auto_resume_skipped_unsupported:
      'The job time limit was reached; this template cannot resume from a checkpoint.',
    auto_resume_skipped_limit_reached:
      'The job time limit was reached; {{max_attempts}} automatic resumes in a row hit the limit. Resume by hand to continue.',
    auto_resume_skipped_no_progress:
      'The job time limit was reached but training wrote no new checkpoint since the last resume (step {{resumed_from_step}}); it may be stuck, so it was not resumed.',
    auto_resume_skipped_not_resumable:
      'The job time limit was reached; the checkpoint at step {{checkpoint_step}} carries no training state (trainer_state.json), so it cannot continue where it left off.',
    auto_resume_skipped_resume_already_active:
      'The job time limit was reached; a job resuming from this checkpoint already exists.',
  },
  displayPolicy: {
    cybersecurity:
      'Accuracy is not emphasized because of class imbalance; PR-AUC and FPR at a fixed TPR are the primary indicators.',
    health: 'Threshold selection that prioritizes calibration and sensitivity is shown.',
  },
} as const

/**
 * Every value in the tree is a plain string. Widening the literal types from
 * `typeof en` lets `tr.ts` be declared as `TranslationSchema`, so TypeScript
 * fails the build when either file gains or loses a key.
 */
export type DeepStrings<T> = {
  [K in keyof T]: T[K] extends string ? string : DeepStrings<T[K]>
}

export type TranslationSchema = DeepStrings<typeof en>

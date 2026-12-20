import { fireEvent, screen, waitFor, within } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { Route, Routes, useLocation } from 'react-router-dom'
import { beforeEach, describe, expect, it, vi } from 'vitest'
import HardwarePage from './HardwarePage'
import { apiError, stubApi, type RecordedCall } from '@/components/domain/lifecycle.testing'
import i18n from '@/i18n'
import { formatBytes, formatDecimal, formatNumber, formatRate, formatVram } from '@/lib/format'
import { useAuthStore } from '@/store/auth'
import profileFixture from '@/test/fixtures/hardware-profiles.json'
import { findRawKeys } from '@/test/rawKeys'
import { renderWithProviders } from '@/test/utils'

/**
 * This file exists because of a concrete bug: the frontend type declared the
 * `capabilities.notes` field, but the API NEVER sent it (the server merges the
 * notes into the top-level `notes`). `tsc` cannot catch the lie because the type
 * is hand-written. So the fixture is taken from a REAL API response; the page
 * is rendered with it.
 */

const METRICS = {
  source: 'container',
  source_description: 'Konteyner icinden okundu.',
  trustworthy: false,
  hostname: 'test',
  platform: 'Linux',
  machine: 'x86_64',
  cpu: {
    logical_cores: 8,
    physical_cores: 4,
    usage_percent: 3,
    model: 'Test CPU',
    load_average: [0, 0, 0],
  },
  memory: { total_mb: 4096, used_mb: 1024, used_percent: 25, swap_used_mb: 0 },
  disks: [{ path: '/', total_bytes: 100, used_bytes: 40 }],
  gpus: [],
  memory_bandwidth_gbps: null,
  agent_version: null,
  warnings: ['Donanim degerleri konteyner icinden okundu.'],
}

function stubFetch(overrides: Record<string, unknown> = {}) {
  vi.stubGlobal(
    'fetch',
    vi.fn(async (input: RequestInfo | URL) => {
      const url = typeof input === 'string' ? input : input.toString()
      const body =
        Object.entries(overrides).find(([fragment]) => url.includes(fragment))?.[1] ??
        (url.includes('/hardware/profiles')
          ? profileFixture
          : url.includes('/hardware/metrics')
            ? METRICS
            : url.includes('/hardware/detected')
              ? null
              : url.includes('/hardware/quantizations')
                ? []
                : url.includes('/base-models')
                  ? { items: [], total: 0, limit: 50, offset: 0 }
                  : { items: [], total: 0, limit: 50, offset: 0 })
      return new Response(JSON.stringify(body), {
        status: 200,
        headers: { 'content-type': 'application/json' },
      })
    }),
  )
}

describe('HardwarePage', () => {
  beforeEach(() => vi.unstubAllGlobals())

  it('renders the real profile response without crashing', async () => {
    stubFetch()
    renderWithProviders(<HardwarePage />)
    await waitFor(() => expect(screen.getByText('Hardware & Capacity')).toBeInTheDocument())
    expect(screen.queryByText(/Something went wrong/)).toBeNull()
    expect(screen.queryByText(/Cannot read properties/)).toBeNull()
  })

  it("the selected profile's capabilities and notes are shown", async () => {
    stubFetch()
    renderWithProviders(<HardwarePage />)
    // Before the measurement arrives, the FALLBACK profile is selected; the platform has
    // no fixed reference card. The fallback is also a CUDA profile, so the
    // bitsandbytes capability is visible.
    await waitFor(() => expect(screen.getByText('bitsandbytes')).toBeInTheDocument())
    expect(screen.getByText('llama.cpp')).toBeInTheDocument()
  })

  it('without a measurement it starts on the profile the installation is set to', async () => {
    // A server that cannot be measured but has DEFAULT_HARDWARE_PROFILE (e.g. a DGX
    // Spark) used to show the 8 GB assumption while the preflight planned with its profile.
    const configured = profileFixture.find((item) => item.key === 'apple-m4-pro-48gb')!
    stubFetch({ '/hardware/active': { source: 'configured', profile: configured } })
    renderWithProviders(<HardwarePage />)
    await waitFor(() =>
      expect(screen.getByText(/this installation is set to this profile/)).toBeInTheDocument(),
    )
    // The picker shows the configured profile.
    expect(screen.getAllByText(configured.name, { exact: false }).length).toBeGreaterThan(0)
  })

  it('stays on the assumption when the installation has no profile either', async () => {
    stubFetch({ '/hardware/active': { source: 'fallback', profile: profileFixture[0] } })
    renderWithProviders(<HardwarePage />)
    await waitFor(() => expect(screen.getByText('bitsandbytes')).toBeInTheDocument())
    expect(screen.queryByText(/this installation is set to this profile/)).toBeNull()
  })

  it("the profile note is built in the UI language from the server's code", async () => {
    // Notes come in ASCII Turkish and showed in Turkish in the English UI
    // as well. `note_items` carries the same note as code + numbers.
    const [fallback, ...rest] = profileFixture
    stubFetch({
      '/hardware/profiles': [
        {
          ...fallback,
          note_items: [
            {
              code: 'fallback_assumed',
              message: fallback.notes[0],
              detail: { assumed_memory_gb: 8 },
            },
          ],
        },
        ...rest,
      ],
    })
    renderWithProviders(<HardwarePage />)
    await waitFor(() =>
      expect(screen.getByText(/this profile is an ASSUMPTION \(8 GB\)/)).toBeInTheDocument(),
    )
    expect(screen.queryByText(fallback.notes[0])).toBeNull()
  })

  it('the untrusted measurement warning is shown', async () => {
    stubFetch()
    renderWithProviders(<HardwarePage />)
    await waitFor(() => expect(screen.getByText(/Not a trusted measurement/)).toBeInTheDocument())
  })

  it('does not crash when the profile list comes back empty either', async () => {
    stubFetch({ '/hardware/profiles': [] })
    renderWithProviders(<HardwarePage />)
    await waitFor(() => expect(screen.getByText('Hardware & Capacity')).toBeInTheDocument())
  })
})

/* --------------------- Default quantization (BUG-ui-16) -------------------- */

const MPS_PROFILE = profileFixture.find((profile) => profile.backend === 'mps')!

function spec(key: string, name: string, extra: Record<string, unknown> = {}) {
  return {
    key,
    name,
    family: 'none',
    bits: 16,
    bytes_per_param: 2,
    backends: ['mps', 'cuda', 'rocm', 'cpu'],
    requires_prequantized: false,
    quality_loss: 'yok',
    speed_note: '',
    description: '',
    recommended_for_8gb: false,
    ...extra,
  }
}

const MPS_CATALOG = [
  spec('none-bf16', 'bf16 (no quantization)'),
  spec('none-fp16', 'fp16 (no quantization)'),
  spec('none-fp32', 'fp32'),
]
const CUDA_CATALOG = [
  spec('4bit-nf4', '4-bit NF4 (QLoRA)', { backends: ['cuda'], recommended_for_8gb: true }),
  ...MPS_CATALOG,
]

const MODEL_PAGE = {
  items: [
    {
      id: '44444444-4444-4444-4444-444444444444',
      key: 'qwen2.5-0.5b-instruct',
      display_name: 'Qwen2.5 0.5B Instruct',
      param_count: 494_000_000,
      modality: 'text',
      task_types: ['llm-sft'],
    },
  ],
  total: 1,
  limit: 100,
  offset: 0,
}

function capacityResponse(training: Record<string, unknown>) {
  return {
    hardware: MPS_PROFILE,
    model_name: 'Qwen2.5 0.5B Instruct',
    training: {
      feasible: true,
      zone: 'green',
      estimate_mb: 1100,
      usable_memory_mb: 36864,
      utilization: 0.029,
      method: 'analytic',
      breakdown: { weights_mb: 1000 },
      blockers: [],
      suggestions: [],
      recommended_config: null,
      ...training,
    },
    inference: {
      feasible: true,
      zone: 'green',
      weights_mb: 400,
      kv_cache_mb: 50,
      overhead_mb: 100,
      total_mb: 550,
      usable_memory_mb: 36864,
      utilization: 0.015,
      context_length: 4096,
      max_context_tokens: 32768,
      estimated_tokens_per_sec: null,
      blockers: [],
    },
    quantization_matrix: [],
    recommended_config: null,
  }
}

/** Mock that records the bodies of capacity requests and returns a catalog per backend. */
function stubDevice(capacity: unknown, bodies: Array<Record<string, unknown>>) {
  vi.stubGlobal(
    'fetch',
    vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = new URL(typeof input === 'string' ? input : input.toString(), 'http://test')
      let body: unknown = { items: [], total: 0, limit: 50, offset: 0 }
      if (url.pathname.endsWith('/hardware/profiles')) body = profileFixture
      else if (url.pathname.endsWith('/hardware/metrics')) body = METRICS
      else if (url.pathname.endsWith('/hardware/detected')) body = MPS_PROFILE
      else if (url.pathname.endsWith('/hardware/quantizations/training'))
        body = url.searchParams.get('backend') === 'mps' ? MPS_CATALOG : CUDA_CATALOG
      else if (url.pathname.endsWith('/hardware/quantizations/export')) body = []
      else if (url.pathname.endsWith('/base-models')) body = MODEL_PAGE
      else if (url.pathname.endsWith('/hardware/capacity')) {
        bodies.push(JSON.parse(String(init?.body ?? '{}')) as Record<string, unknown>)
        body = capacity
      }
      return new Response(JSON.stringify(body), {
        status: 200,
        headers: { 'content-type': 'application/json' },
      })
    }),
  )
}

describe('HardwarePage: quantization options of the active device', () => {
  beforeEach(() => vi.unstubAllGlobals())

  it("on an MPS device the default quantization comes from the device's catalog", async () => {
    const bodies: Array<Record<string, unknown>> = []
    stubDevice(capacityResponse({}), bodies)
    renderWithProviders(<HardwarePage />)

    await waitFor(() => expect(bodies.length).toBeGreaterThan(0))
    await waitFor(() =>
      // The measured hardware is resolved on the server: the client does not send the
      // measured values as "custom hardware"; it sends the `__detected__` key.
      expect(bodies.at(-1)).toMatchObject({
        quantization: 'none-bf16',
        hardware_profile: '__detected__',
      }),
    )
    expect(bodies.at(-1)).not.toHaveProperty('custom_hardware')
    // No calculation is requested for the fallback profile (CUDA) before the measurement
    // arrives: on every open, one used to go for it first and a second one for the
    // measured device. An option the device lacks is NEVER sent to the MPS calculation.
    expect(bodies.every((body) => body.hardware_profile === '__detected__')).toBe(true)
    expect(bodies.every((body) => body.quantization === 'none-bf16')).toBe(true)
    expect(bodies).toHaveLength(1)
    // The catalog name is in the UI language (`hardware.quantization.catalog`); the server name
    // is a fallback.
    expect(screen.getAllByText('No quantization — bfloat16').length).toBeGreaterThan(0)
    expect(await screen.findByText('Can be trained')).toBeInTheDocument()
  })

  it('for an incompatible combination it says "not supported on this device", not "exceeds capacity"', async () => {
    const bodies: Array<Record<string, unknown>> = []
    stubDevice(
      capacityResponse({
        feasible: false,
        zone: 'red',
        utilization: 0.029,
        blockers: [
          {
            code: 'quantization_backend_mismatch',
            message: 'bitsandbytes bu cihazda yok.',
            severity: 'error',
            detail: {},
          },
        ],
      }),
      bodies,
    )
    renderWithProviders(<HardwarePage />)

    expect(await screen.findByText('Not supported on this device')).toBeInTheDocument()
    expect(screen.getByText('Not supported')).toBeInTheDocument()
    // Occupancy 2.9%: memory zone "Safe"; "Over capacity" / "Cannot be trained" are not shown.
    expect(screen.queryByText('Over capacity')).toBeNull()
    expect(screen.queryByText('Cannot be trained')).toBeNull()
  })
})

/* ---------------- Manual model, measured machine and handoff to New training ---------------- */

function LocationProbe() {
  const location = useLocation()
  return <p data-testid="location">{`${location.pathname}${location.search}`}</p>
}

function mountWithRoutes() {
  renderWithProviders(
    <Routes>
      <Route path="/app/hardware" element={<HardwarePage />} />
      <Route path="/app/runs/new" element={<LocationProbe />} />
    </Routes>,
    { route: '/app/hardware' },
  )
}

async function pick(label: string, option: string) {
  await userEvent.click(screen.getByRole('button', { name: new RegExp(`^${label}`) }))
  await userEvent.click(await screen.findByRole('option', { name: option }))
}

describe('HardwarePage: manual input and transfer', () => {
  beforeEach(() => vi.unstubAllGlobals())

  it('the shape of a model not in the catalog is entered by hand and goes into the calculation', async () => {
    const bodies: Array<Record<string, unknown>> = []
    stubDevice(capacityResponse({}), bodies)
    mountWithRoutes()
    await waitFor(() => expect(bodies.length).toBeGreaterThan(0))
    await pick(i18n.t('hardware.model.fromCatalog'), i18n.t('hardware.model.manual'))
    expect(await screen.findByTestId('manual-model')).toBeInTheDocument()
    await waitFor(() =>
      expect(bodies.at(-1)).toMatchObject({
        base_model_id: null,
        param_count: 7_000_000_000,
        hidden_size: 4096,
        num_layers: 32,
        vocab_size: 32000,
      }),
    )
  })

  it('the measured machine is transferred to my own machine and can be edited', async () => {
    const bodies: Array<Record<string, unknown>> = []
    stubDevice(capacityResponse({}), bodies)
    mountWithRoutes()
    await userEvent.click(
      await screen.findByRole('button', { name: i18n.t('hardware.editDetected') }),
    )
    await waitFor(() =>
      expect(bodies.at(-1)?.custom_hardware).toMatchObject({
        name: MPS_PROFILE.name,
        backend: 'mps',
        accelerator_memory_mb: MPS_PROFILE.accelerator_memory_mb,
      }),
    )
  })

  it('the suggested configuration is carried to New training', async () => {
    const recommended = {
      quantization: 'none-bf16',
      max_seq_length: 2048,
      per_device_batch_size: 2,
      gradient_accumulation_steps: 8,
      lora_r: 16,
      lora_alpha: 32,
      gradient_checkpointing: true,
      optim: 'adamw_torch',
      bf16: true,
      estimated_vram_mb: 3000,
      utilization: 0.1,
      zone: 'green',
      tight: false,
    }
    stubDevice({ ...capacityResponse({}), recommended_config: recommended }, [])
    mountWithRoutes()
    await userEvent.click(
      await screen.findByRole('button', { name: i18n.t('hardware.training.useInNewRun') }),
    )
    const location = await screen.findByTestId('location')
    const search = new URLSearchParams(location.textContent!.split('?')[1])
    expect(location.textContent).toMatch(/^\/app\/runs\/new\?/)
    expect(search.get('template')).toBe('llm-sft-lora')
    expect(search.get('base_model')).toBe(MODEL_PAGE.items[0]!.id)
    expect(JSON.parse(search.get('config')!)).toEqual({
      // The catalog's `none-bf16` maps to the template's `none`; the schema rejected the old value.
      quantization: 'none',
      max_seq_length: 2048,
      per_device_batch_size: 2,
      gradient_accumulation_steps: 8,
      lora_r: 16,
      lora_alpha: 32,
      gradient_checkpointing: true,
      optim: 'adamw_torch',
      bf16: true,
    })
  })
})

/* ------------------------- User actions (behaviour) ------------------------- */

const ADMIN = {
  id: 'u-admin',
  email: 'admin@example.com',
  display_name: 'Admin',
  is_active: true,
  last_login_at: null,
  roles: ['admin'],
}

const EXPORT_CATALOG = [
  {
    key: 'Q4_K_M',
    name: 'Q4_K_M',
    family: 'gguf',
    bits_per_weight: 4.8,
    bytes_per_param: 0.6,
    targets: ['llama.cpp', 'ollama'],
    quality: 'yuksek',
    recommended: true,
    description: '',
  },
  {
    key: 'Q8_0',
    name: 'Q8_0',
    family: 'gguf',
    bits_per_weight: 8.5,
    bytes_per_param: 1.06,
    targets: ['llama.cpp'],
    quality: 'cok-yuksek',
    recommended: false,
    description: '',
  },
]

function hardwareApi(overrides: Record<string, unknown> = {}) {
  return stubApi({
    'GET /v1/hardware/profiles': profileFixture,
    'GET /v1/hardware/metrics': METRICS,
    'GET /v1/hardware/detected': null,
    'GET /v1/hardware/quantizations/training': (call: RecordedCall) =>
      call.query.get('backend') === 'mps' ? MPS_CATALOG : CUDA_CATALOG,
    'GET /v1/hardware/quantizations/export': EXPORT_CATALOG,
    'GET /v1/base-models': MODEL_PAGE,
    'POST /v1/hardware/capacity': capacityResponse({}),
    ...overrides,
  })
}

const capacityBodies = (calls: RecordedCall[]) =>
  calls
    .filter((call) => call.method === 'POST' && call.path === '/v1/hardware/capacity')
    .map((call) => call.body as Record<string, unknown>)

async function choose(trigger: HTMLElement, option: string | RegExp) {
  await userEvent.click(trigger)
  await userEvent.click(await screen.findByRole('option', { name: option }))
}

const profileSelect = () => screen.getByRole('button', { name: /Unmeasured hardware|Apple M4/ })
const setNumber = (label: string, value: string) =>
  fireEvent.change(screen.getByLabelText(label), { target: { value } })

describe('HardwarePage: user actions', () => {
  beforeEach(() => {
    vi.unstubAllGlobals()
    useAuthStore.setState({ user: null })
  })

  it('if the profile list fails to load an error and a retry appear; retry requests the list again', async () => {
    let attempts = 0
    const { calls } = hardwareApi({
      'GET /v1/hardware/profiles': () =>
        ++attempts === 1 ? apiError(503, 'db_unavailable', 'veritabani yok') : profileFixture,
    })
    renderWithProviders(<HardwarePage />)
    expect(await screen.findByText('veritabani yok')).toBeInTheDocument()
    await userEvent.click(screen.getByRole('button', { name: i18n.t('app.retry') }))
    expect(await screen.findByText(i18n.t('hardware.title'))).toBeInTheDocument()
    expect(calls.filter((call) => call.path === '/v1/hardware/profiles')).toHaveLength(2)
  })

  it('custom machine: backend, memory, RAM, cores and unified memory go into the calculation request', async () => {
    const { calls } = hardwareApi()
    renderWithProviders(<HardwarePage />)
    await waitFor(() => expect(capacityBodies(calls).length).toBeGreaterThan(0))

    await choose(profileSelect(), i18n.t('hardware.customProfile'))
    await choose(
      screen.getByRole('button', { name: i18n.t('hardware.backend') }),
      i18n.t('hardware.backends.rocm'),
    )
    setNumber(`${i18n.t('hardware.acceleratorMemory')} (MB)`, '24576')
    setNumber(`${i18n.t('hardware.systemRam')} (MB)`, '65536')
    setNumber(i18n.t('hardware.cpuCores'), '16')
    await userEvent.click(screen.getByRole('switch', { name: i18n.t('hardware.unifiedMemory') }))

    await waitFor(() =>
      expect(capacityBodies(calls).at(-1)?.custom_hardware).toEqual({
        name: 'Custom',
        backend: 'rocm',
        accelerator_memory_mb: 24576,
        system_ram_mb: 65536,
        cpu_cores: 16,
        unified_memory: true,
        memory_bandwidth_gbps: null,
      }),
    )
    expect(capacityBodies(calls).at(-1)).not.toHaveProperty('hardware_profile')
    // The device's quantization catalog is requested for the selected backend.
    expect(
      calls.some(
        (call) =>
          call.path === '/v1/hardware/quantizations/training' &&
          call.query.get('backend') === 'rocm',
      ),
    ).toBe(true)

    // When Apple Silicon is selected, unified memory turns on automatically.
    await userEvent.click(screen.getByRole('switch', { name: i18n.t('hardware.unifiedMemory') }))
    await choose(
      screen.getByRole('button', { name: i18n.t('hardware.backend') }),
      i18n.t('hardware.backends.mps'),
    )
    expect(screen.getByRole('switch', { name: i18n.t('hardware.unifiedMemory') })).toHaveAttribute(
      'aria-checked',
      'true',
    )
    await waitFor(() =>
      expect(capacityBodies(calls).at(-1)?.custom_hardware).toMatchObject({
        backend: 'mps',
        unified_memory: true,
      }),
    )
  })

  it('training settings and quantization choices are written into the request; a choice not on the device drops out with its reason', async () => {
    const { calls } = hardwareApi()
    renderWithProviders(<HardwarePage />)
    await waitFor(() => expect(capacityBodies(calls).length).toBeGreaterThan(0))

    setNumber('max_seq_length', '2048')
    setNumber('batch_size', '4')
    setNumber('lora_r', '32')
    setNumber(i18n.t('hardware.inference.contextTokens'), '8192')
    await choose(
      screen.getByRole('button', { name: i18n.t('hardware.quantization.trainingCatalog') }),
      '4-bit NF4 (QLoRA)',
    )
    await choose(
      screen.getByRole('button', { name: i18n.t('hardware.quantization.exportCatalog') }),
      'Q8_0',
    )
    await waitFor(() =>
      expect(capacityBodies(calls).at(-1)).toMatchObject({
        hardware_profile: 'fallback-8gb',
        base_model_id: MODEL_PAGE.items[0]!.id,
        max_seq_length: 2048,
        per_device_batch_size: 4,
        lora_r: 32,
        inference_context_tokens: 8192,
        quantization: '4bit-nf4',
        inference_quantization: 'Q8_0',
      }),
    )

    // MPS profile has no 4-bit: the calculation uses the device default and states the reason.
    await choose(profileSelect(), 'Apple M4 Pro (48 GB)')
    expect(
      await screen.findByText(
        i18n.t('hardware.quantization.switchedForDevice', {
          choice: '4bit-nf4',
          fallback: 'none-bf16',
        }),
      ),
    ).toBeInTheDocument()
    await waitFor(() =>
      expect(capacityBodies(calls).at(-1)).toMatchObject({
        hardware_profile: 'apple-m4-pro-48gb',
        quantization: 'none-bf16',
      }),
    )
  })

  it('a hand-entered model shape is edited; an invalid shape does not say the catalog is empty, it states what is missing', async () => {
    const { calls } = hardwareApi()
    renderWithProviders(<HardwarePage />)
    await waitFor(() => expect(capacityBodies(calls).length).toBeGreaterThan(0))
    await choose(
      screen.getByRole('button', { name: i18n.t('hardware.model.fromCatalog') }),
      i18n.t('hardware.model.manual'),
    )
    setNumber(`${i18n.t('hardware.model.paramCount')} (B)`, '1.5')
    setNumber(i18n.t('hardware.model.hiddenSize'), '2048')
    setNumber(i18n.t('hardware.model.numLayers'), '24')
    setNumber(i18n.t('hardware.model.attentionHeads'), '16')
    setNumber(i18n.t('hardware.model.kvHeads'), '4')
    setNumber(i18n.t('hardware.model.contextLength'), '4096')
    await waitFor(() =>
      expect(capacityBodies(calls).at(-1)).toMatchObject({
        base_model_id: null,
        param_count: 1_500_000_000,
        hidden_size: 2048,
        num_layers: 24,
        num_attention_heads: 16,
        num_key_value_heads: 4,
        context_length: 4096,
      }),
    )

    const before = capacityBodies(calls).length
    setNumber(i18n.t('hardware.model.vocabSize'), '0')
    expect(await screen.findByText(i18n.t('hardware.model.shapeInvalid'))).toBeInTheDocument()
    expect(screen.queryByText(i18n.t('hardware.compatibility.empty'))).toBeNull()
    // No calculation is requested for an invalid shape.
    expect(capacityBodies(calls)).toHaveLength(before)
  })

  it('the quantization matrix, blockers and the tight suggestion are shown in the result panel', async () => {
    const base = capacityResponse({
      blockers: [
        {
          code: 'unknown_blocker_for_test',
          message: 'Bellek sinirda.',
          severity: 'warning',
          detail: {},
        },
      ],
    })
    const response = {
      ...base,
      inference: { ...base.inference, estimated_tokens_per_sec: 42.5 },
      quantization_matrix: [
        {
          ...spec('4bit-nf4', '4-bit NF4 (QLoRA)', { bits: 4, bytes_per_param: 0.5 }),
          supported_on_hardware: true,
          feasible: true,
          zone: 'yellow',
          estimate_mb: 6144,
          blockers: [],
        },
        {
          ...spec('8bit', '8-bit LLM.int8()', { bits: 8, bytes_per_param: 1 }),
          supported_on_hardware: false,
          feasible: false,
          zone: 'red',
          estimate_mb: 9000,
          blockers: [],
        },
      ],
      recommended_config: {
        quantization: 'none-bf16',
        max_seq_length: 1024,
        per_device_batch_size: 1,
        gradient_accumulation_steps: 16,
        lora_r: 8,
        lora_alpha: 16,
        gradient_checkpointing: true,
        optim: 'adamw_torch',
        bf16: true,
        estimated_vram_mb: 7000,
        utilization: 0.9,
        zone: 'yellow',
        tight: true,
      },
    }
    hardwareApi({ 'POST /v1/hardware/capacity': response })
    renderWithProviders(<HardwarePage />)

    const supported = (await screen.findByText('4-bit NF4 (QLoRA)', { selector: 'p' })).closest(
      'tr',
    )!
    expect(within(supported).getByText(formatVram(6144))).toBeInTheDocument()
    expect(within(supported).getByText(i18n.t('hardware.zones.yellow'))).toBeInTheDocument()
    const unsupported = screen.getByText('8-bit LLM.int8()', { selector: 'p' }).closest('tr')!
    expect(
      within(unsupported).getByText(i18n.t('hardware.quantization.unsupported')),
    ).toBeInTheDocument()
    expect(within(unsupported).queryByText(formatVram(9000))).toBeNull()

    expect(screen.getByText(i18n.t('hardware.severities.warning'))).toBeInTheDocument()
    expect(screen.getByText(i18n.t('hardware.training.tight'))).toBeInTheDocument()
    expect(screen.getByText(i18n.t('hardware.inference.speedHint'))).toBeInTheDocument()
    // `llama.cpp` is a capability name (not a translation key).
    expect(findRawKeys().filter((key) => key !== 'llama.cpp')).toEqual([])
  })

  it('the compatibility tab requests the matrix with the same request and shows the rows', async () => {
    const row = {
      base_model_id: MODEL_PAGE.items[0]!.id,
      key: 'qwen2.5-0.5b-instruct',
      display_name: 'Qwen2.5 0.5B Instruct',
      param_count: 494_000_000,
      family: 'qwen2',
      modality: 'text',
      license: 'apache-2.0',
      requires_hf_token: false,
      is_verified_on_this_gpu: false,
      trainable: true,
      training_zone: 'green',
      training_estimate_mb: 1100,
      best_training_quantization: 'none-bf16',
      recommended_config: null,
      inferable: true,
      inference_zone: 'yellow',
      inference_estimate_mb: 600,
      max_context_tokens: 32768,
      estimated_tokens_per_sec: 85.3,
      blockers: [],
    }
    const blocked = {
      ...row,
      base_model_id: 'bm-big',
      key: 'llama-70b',
      display_name: 'Llama 70B',
      param_count: 70_000_000_000,
      trainable: false,
      training_zone: 'red',
      best_training_quantization: null,
      inferable: false,
      inference_zone: 'red',
      max_context_tokens: 0,
      estimated_tokens_per_sec: null,
    }
    const { calls } = hardwareApi({
      'POST /v1/hardware/compatibility': {
        hardware: profileFixture[0],
        rows: [row, blocked],
        trainable_count: 1,
        inferable_count: 1,
      },
    })
    renderWithProviders(<HardwarePage />)
    await waitFor(() => expect(capacityBodies(calls).length).toBeGreaterThan(0))
    await userEvent.click(screen.getByRole('tab', { name: i18n.t('hardware.compatibility.title') }))

    expect(
      await screen.findByText(
        i18n.t('hardware.compatibility.summary', { trainable: 1, inferable: 1, total: 2 }),
      ),
    ).toBeInTheDocument()
    const compatibility = calls.find((call) => call.path === '/v1/hardware/compatibility')
    expect(compatibility?.method).toBe('POST')
    expect(compatibility?.body).toMatchObject({
      hardware_profile: 'fallback-8gb',
      quantization: 'none-bf16',
    })

    const okRow = screen.getByText('Qwen2.5 0.5B Instruct', { selector: 'p' }).closest('tr')!
    expect(within(okRow).getByText(i18n.t('hardware.zones.green'))).toBeInTheDocument()
    expect(within(okRow).getByText(i18n.t('hardware.zones.yellow'))).toBeInTheDocument()
    expect(within(okRow).getByText('none-bf16')).toBeInTheDocument()
    expect(within(okRow).getByText(formatNumber(32768))).toBeInTheDocument()
    expect(
      within(okRow).getByText(formatRate(85.3, i18n.t('hardware.inference.tokensPerSecUnit'))),
    ).toBeInTheDocument()
    const blockedRow = screen.getByText('Llama 70B').closest('tr')!
    expect(within(blockedRow).getAllByText(i18n.t('app.no'))).toHaveLength(2)
    expect(within(blockedRow).getByText(i18n.t('hardware.bandwidthUnknown'))).toBeInTheDocument()
  })

  it('the catalog tab shows the training and export quantization tables', async () => {
    hardwareApi({
      'GET /v1/hardware/quantizations/training': [
        ...CUDA_CATALOG,
        spec('gptq-4bit', 'GPTQ', {
          family: 'gptq',
          requires_prequantized: true,
          quality_loss: 'dusuk',
        }),
      ],
    })
    renderWithProviders(<HardwarePage />)
    await userEvent.click(
      await screen.findByRole('tab', { name: i18n.t('hardware.quantization.title') }),
    )
    expect(await screen.findByText(i18n.t('hardware.quantization.catalogHint'))).toBeInTheDocument()

    const gptq = screen
      .getByText(i18n.t('hardware.quantization.catalog.training.gptq-4bit.name'), {
        selector: 'p',
      })
      .closest('tr')!
    expect(within(gptq).getByText(i18n.t('app.yes'))).toBeInTheDocument()
    expect(
      within(gptq).getByText(i18n.t('hardware.quantization.lossLevels.dusuk')),
    ).toBeInTheDocument()

    const q4 = screen.getByText('Q4_K_M', { selector: 'p' }).closest('tr')!
    expect(
      within(q4).getByText(i18n.t('hardware.quantization.qualityLevels.yuksek')),
    ).toBeInTheDocument()
    expect(within(q4).getByText('ollama')).toBeInTheDocument()
    expect(
      within(q4).getByText(i18n.t('hardware.quantization.catalog.export.Q4_K_M.description')),
    ).toBeInTheDocument()
  })

  it('the measured hardware tab shows GPU details and disks', async () => {
    hardwareApi({
      'GET /v1/hardware/metrics': {
        ...METRICS,
        source: 'host-agent',
        trustworthy: true,
        memory: { ...METRICS.memory, bandwidth_gbps: 120 },
        agent_version: '1.4.0',
        gpus: [
          {
            name: 'NVIDIA GB10',
            count: 2,
            memory_total_mb: 131072,
            memory_used_mb: 4096,
            unified_memory: true,
            utilization_percent: 37,
            temperature_c: 51.4,
            power_watts: 23.45,
            driver_version: '580.95',
            cuda_version: '13.0',
            compute_capability: '12.1',
            source: 'worker',
          },
          { name: null, memory_total_mb: 8192, source: 'agent' },
        ],
        disks: [{ path: '/data', total_bytes: 2 * 1024 ** 4, used_bytes: 1024 ** 4 }],
      },
    })
    renderWithProviders(<HardwarePage />)
    await userEvent.click(
      await screen.findByRole('tab', { name: i18n.t('hardware.measured.title') }),
    )
    expect(await screen.findByText('NVIDIA GB10')).toBeInTheDocument()
    expect(screen.getByText(i18n.t('hardware.measured.trustworthy'))).toBeInTheDocument()
    expect(screen.getByText(i18n.t('hardware.measured.gpuSourceWorker'))).toBeInTheDocument()
    expect(screen.getByText(i18n.t('hardware.measured.gpuSourceAgent'))).toBeInTheDocument()
    expect(screen.getByText(`${formatVram(4096)} / ${formatVram(131072)}`)).toBeInTheDocument()
    expect(screen.getByText('580.95')).toBeInTheDocument()
    expect(screen.getByText('12.1')).toBeInTheDocument()
    expect(screen.getByText('51 °C')).toBeInTheDocument()
    expect(screen.getByText(`${formatDecimal(23.45, 1)} W`)).toBeInTheDocument()
    expect(
      screen.getByText(i18n.t('hardware.measured.bandwidthValue', { value: formatNumber(120) })),
    ).toBeInTheDocument()
    expect(screen.getByText('/data')).toBeInTheDocument()
    expect(
      screen.getByText(`${formatBytes(1024 ** 4)} / ${formatBytes(2 * 1024 ** 4)}`),
    ).toBeInTheDocument()
    // A reliable measurement shows no container warning.
    expect(screen.queryByText(i18n.t('hardware.measured.containerWarning'))).toBeNull()
  })

  it('build/buy: not computed before prices are entered; calculation request and result table', async () => {
    const result = {
      currency: 'USD',
      assumptions: {
        cloud_relative_speed: 2,
        cloud_speed_is_measured: false,
        bias: 'own',
        practical_duty_cycle: 0.7,
      },
      measured: { tokens_per_second: 1234.4, tokens_per_hour: 4_443_840, power_watts: 115 },
      demand: {
        tokens_per_month: 10_000_000,
        hours_per_month: 2.25,
        exceeds_capacity: true,
        practical_capacity_tokens_per_month: 2_000_000,
      },
      own: {
        monthly_amortization: 41.67,
        electricity_per_month: 0.05,
        marginal_cost_per_hour: 0.02,
        total_per_month: 41.72,
        cost_per_million_tokens: 4.17,
      },
      cloud: [
        {
          key: 'h100-80gb',
          name: 'H100 kiralama',
          kind: 'per_hour',
          price: 2.99,
          as_of: '2026-09',
          note: 'tipik fiyat',
          cloud_cost_per_hour: 2.99,
          cloud_hours_per_month: 1.1,
          cloud_cost_per_month: 3.36,
          delta_per_month: 38.36,
          own_is_cheaper: false,
          breakeven_hours_per_month: 14,
          breakeven_tokens_per_month: 62_000_000,
          breakeven_reachable: false,
        },
        {
          key: 'yerel-test',
          name: 'Ozel teklif',
          kind: 'per_token',
          price: 9,
          as_of: '2026-10',
          note: 'sunucu notu',
          cloud_cost_per_hour: 0,
          cloud_hours_per_month: 0,
          cloud_cost_per_month: 90,
          delta_per_month: -48.28,
          own_is_cheaper: true,
          breakeven_hours_per_month: null,
          breakeven_tokens_per_month: null,
          breakeven_reachable: null,
        },
      ],
      throughput_source: {
        measured: true,
        run_count: 3,
        tokens_per_second: 1234.4,
        overridden: false,
        power_source: 'profile_tdp',
        power_profile: 'rtx-4060-8gb',
      },
    }
    const { calls } = hardwareApi({ 'POST /v1/hardware/make-or-buy': result })
    renderWithProviders(<HardwarePage />)
    await userEvent.click(
      await screen.findByRole('tab', { name: i18n.t('hardware.makeOrBuy.title') }),
    )
    const calculate = await screen.findByRole('button', {
      name: i18n.t('hardware.makeOrBuy.calculate'),
    })
    expect(calculate).toBeDisabled()
    expect(screen.getByText(i18n.t('hardware.makeOrBuy.pricesRequired'))).toBeInTheDocument()
    await waitFor(() =>
      expect(
        screen.getByText(
          i18n.t('hardware.makeOrBuy.throughputScope', { model: 'Qwen2.5 0.5B Instruct' }),
        ),
      ).toBeInTheDocument(),
    )

    setNumber(`${i18n.t('hardware.makeOrBuy.hardwarePrice')}*`, '1500')
    expect(calculate).toBeDisabled()
    setNumber(`${i18n.t('hardware.makeOrBuy.electricity', { currency: 'USD' })}*`, '0.2')
    fireEvent.change(
      screen.getByRole('spinbutton', { name: i18n.t('hardware.makeOrBuy.cloudSpeed') }),
      { target: { value: '2' } },
    )
    fireEvent.change(
      screen.getByRole('spinbutton', { name: i18n.t('hardware.makeOrBuy.amortization') }),
      { target: { value: '24' } },
    )
    fireEvent.change(
      screen.getByRole('spinbutton', { name: i18n.t('hardware.makeOrBuy.tokensPerMonth') }),
      { target: { value: '20000000' } },
    )
    expect(calculate).toBeEnabled()
    expect(screen.queryByText(i18n.t('hardware.makeOrBuy.pricesRequired'))).toBeNull()
    await userEvent.click(calculate)

    expect(
      await screen.findByText(
        i18n.t('hardware.makeOrBuy.throughputSource', {
          count: 3,
          tokens: formatNumber(1234),
          power: i18n.t('hardware.makeOrBuy.powerProfile', {
            watts: formatNumber(115),
            profile: 'rtx-4060-8gb',
          }),
        }),
      ),
    ).toBeInTheDocument()
    const request = calls.find((call) => call.path === '/v1/hardware/make-or-buy')
    expect(request?.method).toBe('POST')
    expect(request?.body).toEqual({
      tokens_per_month: 20_000_000,
      hardware_price: 1500,
      amortization_months: 24,
      electricity_price_per_kwh: 0.2,
      hardware_profile: 'fallback-8gb',
      cloud_relative_speed: 2,
      base_model_id: MODEL_PAGE.items[0]!.id,
    })
    expect(
      screen.getByText(i18n.t('hardware.makeOrBuy.biasUserRatio', { ratio: formatDecimal(2, 1) })),
    ).toBeInTheDocument()
    expect(screen.getByText(i18n.t('hardware.makeOrBuy.exceedsCapacity'))).toBeInTheDocument()
    expect(screen.getByText(`${formatDecimal(41.72, 2)} USD`)).toBeInTheDocument()

    // A known option's name is in the UI language; an unknown one's comes from the server.
    const h100 = screen
      .getByText(i18n.t('hardware.makeOrBuy.cloudOptions.h100-80gb.name'))
      .closest('tr')!
    expect(within(h100).getByText(i18n.t('hardware.makeOrBuy.cloudCheaper'))).toBeInTheDocument()
    expect(
      within(h100).getByText(
        `${i18n.t('hardware.makeOrBuy.breakevenTokens', { tokens: formatNumber(62_000_000) })} — ${i18n.t('hardware.makeOrBuy.breakevenUnreachable')}`,
      ),
    ).toBeInTheDocument()
    const custom = screen.getByText('Ozel teklif').closest('tr')!
    expect(within(custom).getByText('sunucu notu')).toBeInTheDocument()
    expect(within(custom).getByText(i18n.t('hardware.makeOrBuy.ownCheaper'))).toBeInTheDocument()
    expect(
      within(custom).getByText(i18n.t('hardware.makeOrBuy.breakevenNever')),
    ).toBeInTheDocument()
    // `llama.cpp` is a capability name (not a translation key).
    expect(findRawKeys().filter((key) => key !== 'llama.cpp')).toEqual([])
  })

  it('build/buy: missing measurement and power with separate warnings, other rejections with the server message', async () => {
    const responses = [
      apiError(409, 'throughput_not_measured', 'olcum yok'),
      apiError(409, 'power_not_known', 'guc yok'),
      apiError(400, 'pricing_unavailable', 'Fiyat tablosu okunamadi.'),
    ]
    const { calls } = hardwareApi({
      'POST /v1/hardware/make-or-buy': () => responses.shift(),
    })
    renderWithProviders(<HardwarePage />)
    // A manually entered machine has no vendor TDP: nothing is calculated until power is entered.
    await choose(await waitFor(profileSelect), i18n.t('hardware.customProfile'))
    await userEvent.click(screen.getByRole('tab', { name: i18n.t('hardware.makeOrBuy.title') }))
    expect(screen.getByText(i18n.t('hardware.makeOrBuy.powerRequiredCustom'))).toBeInTheDocument()
    setNumber(`${i18n.t('hardware.makeOrBuy.hardwarePrice')}*`, '2000')
    setNumber(`${i18n.t('hardware.makeOrBuy.electricity', { currency: 'USD' })}*`, '0.15')
    const calculate = screen.getByRole('button', { name: i18n.t('hardware.makeOrBuy.calculate') })
    expect(calculate).toBeDisabled()
    setNumber(i18n.t('hardware.makeOrBuy.powerWatts'), '450')
    expect(calculate).toBeEnabled()

    await userEvent.click(calculate)
    expect(
      await screen.findByText(i18n.t('hardware.makeOrBuy.throughputMissing')),
    ).toBeInTheDocument()
    const body = calls.find((call) => call.path === '/v1/hardware/make-or-buy')?.body
    // The server does not know the `__custom__` profile: the key is not sent, the power is.
    expect(body).not.toHaveProperty('hardware_profile')
    expect(body).toMatchObject({ power_watts: 450, hardware_price: 2000 })

    await userEvent.click(calculate)
    expect(await screen.findByText(i18n.t('hardware.makeOrBuy.powerMissing'))).toBeInTheDocument()
    expect(screen.queryByText(i18n.t('hardware.makeOrBuy.throughputMissing'))).toBeNull()

    await userEvent.click(calculate)
    expect(await screen.findByText('Fiyat tablosu okunamadi.')).toBeInTheDocument()
  })

  it('a user with catalog permission opens and closes the local model and Hugging Face dialogs', async () => {
    useAuthStore.setState({ user: ADMIN })
    const { calls } = hardwareApi({
      'GET /v1/base-models/local': {
        enabled: false,
        roots: [],
        candidates: [],
        uploads_enabled: false,
        truncated: false,
      },
    })
    renderWithProviders(<HardwarePage />)

    await userEvent.click(await screen.findByRole('button', { name: i18n.t('localModels.button') }))
    const local = await screen.findByRole('dialog', { name: i18n.t('localModels.title') })
    await waitFor(() =>
      expect(calls.some((call) => call.path === '/v1/base-models/local')).toBe(true),
    )
    await userEvent.click(within(local).getByRole('button', { name: i18n.t('app.close') }))
    expect(screen.queryByRole('dialog')).toBeNull()

    await userEvent.click(
      screen.getByRole('button', { name: i18n.t('hardware.import.addToCatalog') }),
    )
    const hub = await screen.findByRole('dialog', { name: i18n.t('hardware.import.title') })
    await userEvent.click(within(hub).getByRole('button', { name: i18n.t('app.close') }))
    expect(screen.queryByRole('dialog')).toBeNull()
  })

  it('a user without catalog permission does not see the add model buttons', async () => {
    hardwareApi()
    renderWithProviders(<HardwarePage />)
    expect(await screen.findByText(i18n.t('hardware.model.title'))).toBeInTheDocument()
    expect(screen.queryByRole('button', { name: i18n.t('localModels.button') })).toBeNull()
    expect(
      screen.queryByRole('button', { name: i18n.t('hardware.import.addToCatalog') }),
    ).toBeNull()
  })
})

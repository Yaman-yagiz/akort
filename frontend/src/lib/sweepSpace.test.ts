import { describe, expect, it } from 'vitest'
import { buildSearchSpace, initialRows, newRow, sweepableFields, type SweepRow } from './sweepSpace'
import type { JsonSchema } from '@/lib/types'

const SCHEMA: JsonSchema = {
  properties: {
    learning_rate: { type: 'number', default: 0.0002, exclusiveMinimum: 0 },
    lora_r: { type: 'integer', default: 16, minimum: 1 },
    lr_scheduler: { enum: ['cosine', 'linear'], default: 'cosine' },
    packing: { type: 'boolean', default: false },
    system_prompt: { anyOf: [{ type: 'string' }, { type: 'null' }], default: null },
    retention: { type: 'object' },
    sample_prompts: { type: 'array', items: { type: 'string' }, maxItems: 20 },
    dataset_format: { enum: ['instruction', 'messages'] },
  },
}

function row(patch: Partial<SweepRow>): SweepRow {
  return { ...newRow(undefined), ...patch }
}

describe('sweepableFields', () => {
  it('lists only numeric, choice and boolean fields', () => {
    const fields = sweepableFields(SCHEMA, ['dataset_format'])
    expect(fields.map((field) => field.key)).toEqual([
      'learning_rate',
      'lora_r',
      'lr_scheduler',
      'packing',
    ])
  })

  it('puts commonly swept fields first, keeps the schema order for the rest', () => {
    const fields = sweepableFields({
      properties: {
        seed: { type: 'integer', default: 42 },
        bf16: { type: 'boolean', default: false },
        per_device_batch_size: { type: 'integer', default: 8 },
        learning_rate: { type: 'number', default: 0.0001 },
      },
    })
    expect(fields.map((field) => field.key)).toEqual([
      'learning_rate',
      'per_device_batch_size',
      'seed',
      'bf16',
    ])
  })
})

describe('initialRows', () => {
  it('suggests the learning rate at half the default, the default and double', () => {
    const [first] = initialRows(sweepableFields(SCHEMA))
    expect(first!.field).toBe('learning_rate')
    expect(first!.list).toBe('0.0001, 0.0002, 0.0004')
  })
})

describe('buildSearchSpace', () => {
  const fields = sweepableFields(SCHEMA)

  it("converts lists, ranges and choices into the server's format", () => {
    const built = buildSearchSpace(
      [
        row({ field: 'learning_rate', list: '1e-4; 2e-4 4e-4' }),
        row({ field: 'lora_r', mode: 'range', min: '8', max: '32', count: '3' }),
        row({ field: 'lr_scheduler', choices: ['cosine', 'linear'] }),
        row({ field: 'packing', choices: ['true', 'false'] }),
      ],
      fields,
    )
    expect(built.errors).toEqual({})
    expect(built.space).toEqual({
      learning_rate: [1e-4, 2e-4, 4e-4],
      lora_r: { min: 8, max: 32, count: 3 },
      lr_scheduler: ['cosine', 'linear'],
      packing: [true, false],
    })
  })

  it('marks a logarithmic range', () => {
    const built = buildSearchSpace(
      [row({ field: 'learning_rate', mode: 'range', min: '1e-5', max: '1e-3', log: true })],
      fields,
    )
    expect(built.space.learning_rate).toEqual({ min: 1e-5, max: 1e-3, count: 3, scale: 'log' })
  })

  it('returns invalid rows together with the reason', () => {
    const rows = [
      row({ id: 'a', field: 'learning_rate', list: 'hizli' }),
      row({ id: 'b', field: 'lora_r', list: '8, 8.5' }),
      row({ id: 'c', field: 'lora_r', mode: 'range', min: '32', max: '8' }),
      row({ id: 'd', field: 'learning_rate', list: '1e-4' }),
      row({ id: 'e', field: 'packing', choices: [] }),
      row({ id: 'f', field: '' }),
    ]
    const built = buildSearchSpace(rows, fields)
    expect(built.errors).toEqual({
      a: 'number',
      b: 'integer',
      c: 'range_order',
      e: 'empty',
      f: 'field',
    })
    // `d` is the first valid learning_rate row; a second row for the same field would be rejected.
    expect(built.space).toEqual({ learning_rate: [1e-4] })
  })

  it('does not sweep the same field twice or try the same value twice', () => {
    const built = buildSearchSpace(
      [
        row({ id: 'a', field: 'learning_rate', list: '1e-4' }),
        row({ id: 'b', field: 'learning_rate', list: '2e-4' }),
        row({ id: 'c', field: 'lora_r', list: '8, 8' }),
      ],
      fields,
    )
    expect(built.errors).toEqual({ b: 'duplicate_field', c: 'duplicate_value' })
  })

  it('zero and a non-positive lower bound are not accepted in a logarithmic range', () => {
    const built = buildSearchSpace(
      [row({ id: 'a', field: 'learning_rate', mode: 'range', min: '0', max: '1', log: true })],
      fields,
    )
    expect(built.errors).toEqual({ a: 'range_log' })
  })
})

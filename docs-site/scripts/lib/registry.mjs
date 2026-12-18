/**
 * Reads the chapter registry of the in-app guide (`DOC_CHAPTERS` in
 * frontend/src/lib/docs.ts) without copying it: the array literal is cut out of the
 * TypeScript source and evaluated as plain data. The module itself cannot be imported
 * in Node because it uses Vite's `import.meta.glob`.
 */
import { readFileSync } from 'node:fs'
import { resolve } from 'node:path'
import { runInNewContext } from 'node:vm'
import { REPO_DIR } from './site.mjs'

export const REGISTRY_FILE = resolve(REPO_DIR, 'frontend/src/lib/docs.ts')

/**
 * The text of the array or object literal assigned to `export const <name>`, found by
 * bracket matching that skips strings and comments.
 */
export function extractLiteral(source, name) {
  const declaration = new RegExp(`export const ${name}\\b[^=]*=\\s*`).exec(source)
  if (!declaration) throw new Error(`registry: \`export const ${name}\` not found`)
  const start = declaration.index + declaration[0].length
  const open = source[start]
  if (open !== '[' && open !== '{') {
    throw new Error(`registry: ${name} is not an array or object literal`)
  }
  const stack = []
  for (let i = start; i < source.length; i += 1) {
    const char = source[i]
    if (char === '"' || char === "'" || char === '`') {
      i = skipString(source, i)
      continue
    }
    if (char === '/' && source[i + 1] === '/') {
      i = source.indexOf('\n', i)
      if (i === -1) break
      continue
    }
    if (char === '/' && source[i + 1] === '*') {
      i = source.indexOf('*/', i + 2) + 1
      if (i === 0) break
      continue
    }
    if (char === '[' || char === '{' || char === '(') stack.push(char)
    if (char === ']' || char === '}' || char === ')') {
      stack.pop()
      if (stack.length === 0) return source.slice(start, i + 1)
    }
  }
  throw new Error(`registry: unbalanced literal for ${name}`)
}

function skipString(source, start) {
  const quote = source[start]
  for (let i = start + 1; i < source.length; i += 1) {
    if (source[i] === '\\') {
      i += 1
      continue
    }
    if (quote === '`' && source[i] === '$' && source[i + 1] === '{') {
      throw new Error('registry: template literals with expressions are not supported')
    }
    if (source[i] === quote) return i
  }
  throw new Error('registry: unterminated string')
}

/**
 * Evaluates a data-only literal (strings, numbers, arrays, objects) in an empty context
 * and returns plain objects of this realm.
 */
export function evaluateLiteral(literal) {
  const value = runInNewContext(`(${literal})`, Object.create(null), { timeout: 1000 })
  return JSON.parse(JSON.stringify(value))
}

/**
 * The chapters in registry order:
 * `{ slug, group, en: { title, summary }, tr: { title, summary } }`.
 */
export function readChapters(source = readFileSync(REGISTRY_FILE, 'utf-8')) {
  const chapters = evaluateLiteral(extractLiteral(source, 'DOC_CHAPTERS'))
  if (!Array.isArray(chapters) || chapters.length === 0) {
    throw new Error('registry: DOC_CHAPTERS is empty')
  }
  const seen = new Set()
  return chapters.map((chapter, index) => {
    const fields = [chapter?.slug, chapter?.title, chapter?.summary, chapter?.en?.title]
    if (!fields.every((value) => typeof value === 'string' && value.trim())) {
      throw new Error(`registry: chapter ${index} lacks a slug, title, summary or en.title`)
    }
    if (!/^[a-z0-9-]+$/.test(chapter.slug) || seen.has(chapter.slug)) {
      throw new Error(`registry: bad or duplicate slug "${chapter.slug}"`)
    }
    seen.add(chapter.slug)
    return {
      slug: chapter.slug,
      group: chapter.group,
      en: { title: chapter.en.title, summary: chapter.en.summary ?? '' },
      tr: { title: chapter.title, summary: chapter.summary },
    }
  })
}

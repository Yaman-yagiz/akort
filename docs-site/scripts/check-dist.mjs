#!/usr/bin/env node
/**
 * Checks a finished build (dist/): both languages have their pages and a search index.
 * Broken internal links already fail `astro build` (starlight-links-validator).
 */
import { existsSync, readFileSync } from 'node:fs'
import { resolve } from 'node:path'
import { readChapters } from './lib/registry.mjs'
import { SITE_DIR } from './lib/site.mjs'

const dist = resolve(SITE_DIR, 'dist')
const problems = []
const entryPath = resolve(dist, 'pagefind/pagefind-entry.json')

if (!existsSync(entryPath)) {
  problems.push('dist/pagefind/pagefind-entry.json is missing: no search index')
} else {
  const { languages } = JSON.parse(readFileSync(entryPath, 'utf-8'))
  for (const language of ['en', 'tr']) {
    const count = languages?.[language]?.page_count ?? 0
    if (count === 0) problems.push(`no pages in the ${language} search index`)
    else console.log(`search index ${language}: ${count} pages`)
  }
}

for (const { slug } of readChapters()) {
  for (const prefix of ['', 'tr/']) {
    const page = resolve(dist, `${prefix}guide/${slug}/index.html`)
    if (!existsSync(page)) problems.push(`missing page: ${prefix}guide/${slug}/`)
    else if (!readFileSync(page, 'utf-8').includes('data-pagefind-body')) {
      problems.push(`${prefix}guide/${slug}/ is not indexed for search`)
    }
  }
}
for (const page of ['index.html', 'tr/index.html', 'install/index.html', 'tr/install/index.html']) {
  if (!existsSync(resolve(dist, page))) problems.push(`missing page: ${page}`)
}

if (problems.length) {
  console.error(`dist check failed:\n  - ${problems.join('\n  - ')}`)
  process.exit(1)
}
console.log('dist check: both languages built and indexed')

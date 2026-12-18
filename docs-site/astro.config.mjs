// @ts-check
import { defineConfig } from 'astro/config'
import starlight from '@astrojs/starlight'
import starlightLinksValidator from 'starlight-links-validator'
import starlightOpenAPI, { createOpenAPISidebarGroup } from 'starlight-openapi'
import { guideHeadingIds } from './scripts/lib/anchors.mjs'
import { readChapters } from './scripts/lib/registry.mjs'
import { buildSidebar } from './scripts/lib/sidebar.mjs'
import { BASE, REPO_URL, SITE } from './scripts/lib/site.mjs'
import { syncContent, watchSources } from './scripts/sync-content.mjs'

/**
 * Builds src/content/docs from the repository's documents before Astro reads it and
 * keeps it current while `astro dev` runs (`astro preview` serves dist/ as it is).
 * Also gives guide chapters the in-app heading anchors (/app/docs/<slug>#<anchor>): the
 * plugin goes first into Astro's Markdown pipeline, before Starlight's heading ids.
 * @returns {import('astro').AstroIntegration}
 */
function contentSync() {
  return {
    name: 'akort-content-sync',
    hooks: {
      'astro:config:setup': ({ command, config, logger }) => {
        const processor = /** @type {any} */ (config.markdown.processor)
        if (processor?.name !== 'satteri') {
          throw new Error('akort-content-sync expects the default Markdown processor (satteri)')
        }
        processor.options.hastPlugins.unshift(guideHeadingIds)
        if (command !== 'preview') logger.info(syncContent())
      },
      'astro:server:setup': ({ server, logger }) => {
        const stop = watchSources(
          (summary) => logger.info(summary),
          (error) => logger.error(error.message),
        )
        server.httpServer?.once('close', stop)
      },
    },
  }
}

/** Generated pages of the HTTP API (docs/api/openapi.json), placed under Reference. */
const apiGroup = createOpenAPISidebarGroup()

export default defineConfig({
  site: SITE,
  base: BASE,
  trailingSlash: 'always',
  integrations: [
    contentSync(),
    starlight({
      title: 'Akort',
      description: 'Train, evaluate and ship your own AI models on your own hardware — as a team.',
      logo: {
        light: './src/assets/generated/logo-lockup.svg',
        dark: './src/assets/generated/logo-lockup-white.svg',
        alt: 'Akort',
        replacesTitle: true,
      },
      favicon: '/favicon.svg',
      social: [{ icon: 'github', label: 'GitHub', href: REPO_URL }],
      defaultLocale: 'root',
      locales: {
        root: { label: 'English', lang: 'en' },
        tr: { label: 'Türkçe', lang: 'tr' },
      },
      sidebar: buildSidebar(readChapters(), { apiGroup }),
      routeMiddleware: './src/routeData.ts',
      customCss: ['./src/styles/brand.css'],
      expressiveCode: {
        // Languages the docs use that Shiki does not know.
        shiki: { langAlias: { cron: 'txt' } },
      },
      plugins: [
        // One page per endpoint, from the schema the backend generates (make openapi).
        starlightOpenAPI([
          {
            base: 'api',
            schema: '../docs/api/openapi.json',
            sidebar: { label: 'API endpoints', group: apiGroup, operations: { badges: true } },
          },
        ]),
        starlightLinksValidator({
          // Pages without a Turkish version are served in English under /tr/; Turkish
          // pages link to those fallback pages on purpose.
          errorOnFallbackPages: false,
          // The install guides tell readers to open http://localhost:8080.
          errorOnLocalLinks: false,
        }),
      ],
    }),
  ],
})

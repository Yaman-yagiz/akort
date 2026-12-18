import { defineRouteMiddleware } from '@astrojs/starlight/route-data'

/**
 * starlight-openapi builds the endpoint group with one label for every language, and the
 * endpoint pages exist in English only. Under /tr/ the group gets a Turkish label that
 * says so. Runs after the plugin's middleware (`await next()` first).
 */
const API_GROUP = 'API endpoints'
const API_GROUP_TR = 'API uç noktaları (İngilizce)'

type Entry = { type: string; label: string; entries?: Entry[] }

function relabel(entries: Entry[]): void {
  for (const entry of entries) {
    if (entry.type !== 'group') continue
    if (entry.label === API_GROUP) entry.label = API_GROUP_TR
    if (entry.entries) relabel(entry.entries)
  }
}

export const onRequest = defineRouteMiddleware(async (context, next) => {
  await next()
  const route = context.locals.starlightRoute
  if (route.locale === 'tr') relabel(route.sidebar as Entry[])
})

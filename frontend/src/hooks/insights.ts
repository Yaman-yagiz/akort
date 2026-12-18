import { useQuery } from '@tanstack/react-query'
import { queryKeys } from '@/hooks/queries'
import { api } from '@/lib/api'
import type { DashboardData, NavPulse, Uuid } from '@/lib/types'

/**
 * ONE light query for the menu badges and the sidebar pulse.
 *
 * The sidebar used to fetch the full infrastructure summary (nodes,
 * telemetry, host agent) every 10 seconds. Now the badges (running jobs,
 * pending approvals) and the pulse (disk, VRAM, queue) come from the same
 * small response. Polling stops while the tab is in the background
 * (react-query default).
 */
export function useNavPulse(projectId: Uuid | null | undefined) {
  return useQuery({
    queryKey: ['nav-pulse', projectId ?? null],
    queryFn: () => api.get<NavPulse>('/v1/dashboard/pulse', { project_id: projectId ?? undefined }),
    refetchInterval: 20_000,
    staleTime: 10_000,
  })
}

/**
 * Dashboard data. Polled often while a job is running, rarely otherwise: a
 * heavy summary query every 15 seconds was unnecessary in an idle lab.
 */
export function useDashboardLive(projectId: Uuid | null | undefined) {
  return useQuery({
    queryKey: queryKeys.dashboard(projectId),
    queryFn: () => api.get<DashboardData>('/v1/dashboard', { project_id: projectId ?? undefined }),
    refetchInterval: (query) => ((query.state.data?.active_runs.length ?? 0) > 0 ? 10_000 : 60_000),
  })
}

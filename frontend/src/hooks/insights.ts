import { useQuery } from '@tanstack/react-query'
import { queryKeys } from '@/hooks/queries'
import { api } from '@/lib/api'
import type { DashboardData, NavPulse, Uuid } from '@/lib/types'

/**
 * Menu rozetleri ve kenar cubugu nabzi icin TEK hafif sorgu.
 *
 * Eskiden kenar cubugu her 10 saniyede tam altyapi ozetini (dugumler,
 * telemetri, host ajani) cekiyordu. Artik rozetler (calisan is, bekleyen
 * onay) ve nabiz (disk, VRAM, kuyruk) ayni kucuk yanittan gelir. Sekme
 * arka plandayken yoklama durur (react-query varsayilani).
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
 * Panel verisi. Calisan is varken sik, yokken seyrek yoklanir: bos bir
 * laboratuvarda her 15 saniyede agir bir ozet sorgusu gereksizdi.
 */
export function useDashboardLive(projectId: Uuid | null | undefined) {
  return useQuery({
    queryKey: queryKeys.dashboard(projectId),
    queryFn: () => api.get<DashboardData>('/v1/dashboard', { project_id: projectId ?? undefined }),
    refetchInterval: (query) => ((query.state.data?.active_runs.length ?? 0) > 0 ? 10_000 : 60_000),
  })
}

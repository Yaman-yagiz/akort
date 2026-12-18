/**
 * Enterprise layer: API tokens, two-person approval, project governance,
 * webhooks. Same patterns as `queries.ts`; a separate file because that one
 * is already very large.
 */
import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query'
import { api } from '@/lib/api'
import type {
  ApiTokenCreated,
  ApiTokenInfo,
  ApiTokenScope,
  ApprovalAction,
  ApprovalRequest,
  PermissionRecord,
  Project,
  ProjectMember,
  RoleRecord,
  ProjectQuota,
  Uuid,
  WebhookDeliveryInfo,
  WebhookInfo,
} from '@/lib/types'

export const enterpriseKeys = {
  tokens: ['api-tokens'] as const,
  tokenScopes: ['api-tokens', 'scopes'] as const,
  approvals: (projectId: string, params: Record<string, unknown> = {}) =>
    ['approvals', projectId, params] as const,
  members: (projectId: string) => ['project-members', projectId] as const,
  quota: (projectId: string) => ['project-quota', projectId] as const,
  webhooks: ['webhooks'] as const,
  webhookEvents: ['webhooks', 'events'] as const,
  deliveries: (webhookId: string) => ['webhooks', webhookId, 'deliveries'] as const,
  oidc: ['oidc-config'] as const,
  roles: ['roles'] as const,
  permissions: ['roles', 'permissions'] as const,
}

/* ------------------------------- SSO -------------------------------------- */

export function useOidcConfig() {
  return useQuery({
    queryKey: enterpriseKeys.oidc,
    queryFn: () => api.get<{ enabled: boolean; provider_name: string }>('/v1/auth/oidc/config'),
    staleTime: 5 * 60_000,
    retry: false,
  })
}

/* ---------------------------- API tokens ------------------------------- */

export function useApiTokens() {
  return useQuery({
    queryKey: enterpriseKeys.tokens,
    queryFn: () => api.get<ApiTokenInfo[]>('/v1/api-tokens'),
  })
}

export function useApiTokenScopes() {
  return useQuery({
    queryKey: enterpriseKeys.tokenScopes,
    queryFn: () =>
      api.get<{ scopes: ApiTokenScope[]; max_lifetime_days: number }>('/v1/api-tokens/scopes'),
    staleTime: Infinity,
  })
}

export function useCreateApiToken() {
  const client = useQueryClient()
  return useMutation({
    mutationFn: (body: { name: string; scopes: string[]; lifetime_days: number }) =>
      api.post<ApiTokenCreated>('/v1/api-tokens', body),
    onSuccess: () => client.invalidateQueries({ queryKey: enterpriseKeys.tokens }),
  })
}

export function useRevokeApiToken() {
  const client = useQueryClient()
  return useMutation({
    mutationFn: ({ id, confirmName }: { id: Uuid; confirmName: string }) =>
      api.post<ApiTokenInfo>(`/v1/api-tokens/${id}/revoke`, { confirm_name: confirmName }),
    onSuccess: () => client.invalidateQueries({ queryKey: enterpriseKeys.tokens }),
  })
}

/* ---------------------------- Two-person approval -------------------------- */

export function useApprovals(
  projectId: Uuid | null | undefined,
  params: { status?: string; object_id?: Uuid } = {},
  enabled = true,
) {
  return useQuery({
    queryKey: enterpriseKeys.approvals(projectId ?? '', params),
    queryFn: () =>
      api.get<ApprovalRequest[]>('/v1/approval-requests', { project_id: projectId, ...params }),
    enabled: Boolean(projectId) && enabled,
    // Frequent while a request is pending (so the decision shows up at once), rare otherwise.
    refetchInterval: (query) =>
      query.state.data?.some((item) => item.status === 'pending') ? 15_000 : 60_000,
  })
}

function useApprovalMutation<T>(fn: (input: T) => Promise<unknown>) {
  const client = useQueryClient()
  return useMutation({
    mutationFn: fn,
    onSettled: () => {
      void client.invalidateQueries({ queryKey: ['approvals'] })
      void client.invalidateQueries({ queryKey: ['model-version'] })
      void client.invalidateQueries({ queryKey: ['exports'] })
    },
  })
}

export function useRequestApproval() {
  return useApprovalMutation(
    (body: {
      action: ApprovalAction
      model_version_id: Uuid
      override_reason?: string
      config?: Record<string, unknown>
    }) => api.post<ApprovalRequest>('/v1/approval-requests', body),
  )
}

export function useDecideApproval() {
  return useApprovalMutation(
    ({ id, decision, note }: { id: Uuid; decision: 'approve' | 'reject'; note?: string }) =>
      api.post(`/v1/approval-requests/${id}/${decision}`, { note: note || null }),
  )
}

export function useCancelApproval() {
  return useApprovalMutation((id: Uuid) => api.post(`/v1/approval-requests/${id}/cancel`))
}

/* ------------------------------ Governance --------------------------------- */

export function useProjectQuota(projectId: Uuid | null | undefined) {
  return useQuery({
    queryKey: enterpriseKeys.quota(projectId ?? ''),
    queryFn: () => api.get<ProjectQuota>(`/v1/projects/${projectId}/quota`),
    enabled: Boolean(projectId),
  })
}

export function useUpdateGovernance() {
  const client = useQueryClient()
  return useMutation({
    mutationFn: ({
      projectId,
      ...body
    }: {
      projectId: Uuid
      require_two_person: boolean
      quota_gpu_hours_month: number | null
      quota_storage_gb: number | null
    }) => api.put<Project>(`/v1/projects/${projectId}/governance`, body),
    onSuccess: (_data, variables) => {
      void client.invalidateQueries({ queryKey: ['projects'] })
      void client.invalidateQueries({ queryKey: enterpriseKeys.quota(variables.projectId) })
    },
  })
}

export function useProjectMembers(projectId: Uuid | null | undefined) {
  return useQuery({
    queryKey: enterpriseKeys.members(projectId ?? ''),
    queryFn: () => api.get<ProjectMember[]>(`/v1/projects/${projectId}/members`),
    enabled: Boolean(projectId),
  })
}

export function useAddMember() {
  const client = useQueryClient()
  return useMutation({
    mutationFn: ({ projectId, email, role }: { projectId: Uuid; email: string; role?: string }) =>
      api.post(`/v1/projects/${projectId}/members`, { email, ...(role ? { role } : {}) }),
    onSuccess: (_data, variables) =>
      client.invalidateQueries({ queryKey: enterpriseKeys.members(variables.projectId) }),
  })
}

export function useRemoveMember() {
  const client = useQueryClient()
  return useMutation({
    mutationFn: ({
      projectId,
      userId,
      confirmName,
    }: {
      projectId: Uuid
      userId: Uuid
      confirmName: string
    }) =>
      api.post(`/v1/projects/${projectId}/members/${userId}/remove`, {
        confirm_name: confirmName,
      }),
    onSuccess: (_data, variables) =>
      client.invalidateQueries({ queryKey: enterpriseKeys.members(variables.projectId) }),
  })
}

export function useUpdateMemberRole() {
  const client = useQueryClient()
  return useMutation({
    mutationFn: ({ projectId, userId, role }: { projectId: Uuid; userId: Uuid; role: string }) =>
      api.patch(`/v1/projects/${projectId}/members/${userId}`, { role }),
    onSuccess: (_data, variables) =>
      client.invalidateQueries({ queryKey: enterpriseKeys.members(variables.projectId) }),
  })
}

/* ------------------------------- Roles (RBAC) ------------------------------- */

export function useRoles(enabled = true) {
  return useQuery({
    queryKey: enterpriseKeys.roles,
    queryFn: () => api.get<RoleRecord[]>('/v1/roles'),
    enabled,
    staleTime: 60_000,
  })
}

export function usePermissionCatalog(enabled = true) {
  return useQuery({
    queryKey: enterpriseKeys.permissions,
    queryFn: () => api.get<PermissionRecord[]>('/v1/roles/permissions'),
    enabled,
    staleTime: 5 * 60_000,
  })
}

export interface RoleDraft {
  name: string
  scope: 'global' | 'project'
  title: string
  description: string | null
  permissions: string[]
  read_only: boolean
}

export function useSaveRole() {
  const client = useQueryClient()
  return useMutation({
    mutationFn: ({ id, draft }: { id: Uuid | null; draft: RoleDraft }) =>
      id
        ? api.patch<RoleRecord>(`/v1/roles/${id}`, {
            title: draft.title,
            description: draft.description,
            permissions: draft.permissions,
            read_only: draft.read_only,
          })
        : api.post<RoleRecord>('/v1/roles', draft),
    onSuccess: () => client.invalidateQueries({ queryKey: enterpriseKeys.roles }),
  })
}

export function useDeleteRole() {
  const client = useQueryClient()
  return useMutation({
    mutationFn: (id: Uuid) => api.delete<RoleRecord>(`/v1/roles/${id}`),
    onSuccess: () => client.invalidateQueries({ queryKey: enterpriseKeys.roles }),
  })
}

/* ------------------------------- Webhooks ----------------------------------- */

export function useWebhooks(enabled = true) {
  return useQuery({
    queryKey: enterpriseKeys.webhooks,
    queryFn: () => api.get<WebhookInfo[]>('/v1/webhooks'),
    enabled,
  })
}

export function useWebhookEvents(enabled = true) {
  return useQuery({
    queryKey: enterpriseKeys.webhookEvents,
    queryFn: () =>
      api.get<{
        events: { key: string; description: string }[]
        signature: { header: string; timestamp_header: string; scheme: string }
        min_secret_length: number
      }>('/v1/webhooks/events'),
    enabled,
    staleTime: Infinity,
  })
}

export function useWebhookDeliveries(webhookId: Uuid | null) {
  return useQuery({
    queryKey: enterpriseKeys.deliveries(webhookId ?? ''),
    queryFn: () => api.get<WebhookDeliveryInfo[]>(`/v1/webhooks/${webhookId}/deliveries`),
    enabled: Boolean(webhookId),
    refetchInterval: 5_000,
  })
}

function useWebhookMutation<T>(fn: (input: T) => Promise<unknown>) {
  const client = useQueryClient()
  return useMutation({
    mutationFn: fn,
    onSettled: () => client.invalidateQueries({ queryKey: enterpriseKeys.webhooks }),
  })
}

export function useCreateWebhook() {
  return useWebhookMutation(
    (body: {
      name: string
      url: string
      events: string[]
      secret: string
      project_id: Uuid | null
    }) => api.post<WebhookInfo>('/v1/webhooks', body),
  )
}

export function useUpdateWebhook() {
  return useWebhookMutation(({ id, ...body }: { id: Uuid; is_active?: boolean }) =>
    api.patch<WebhookInfo>(`/v1/webhooks/${id}`, body),
  )
}

export function useDeleteWebhook() {
  return useWebhookMutation(({ id, confirmName }: { id: Uuid; confirmName: string }) =>
    api.post(`/v1/webhooks/${id}/delete`, { confirm_name: confirmName }),
  )
}

export function useTestWebhook() {
  return useWebhookMutation((id: Uuid) => api.post<WebhookDeliveryInfo>(`/v1/webhooks/${id}/test`))
}

export function useRedeliver() {
  return useWebhookMutation(({ webhookId, deliveryId }: { webhookId: Uuid; deliveryId: Uuid }) =>
    api.post(`/v1/webhooks/${webhookId}/deliveries/${deliveryId}/redeliver`),
  )
}

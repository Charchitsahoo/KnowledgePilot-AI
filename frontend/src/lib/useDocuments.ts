import { useCallback, useEffect, useState } from 'react'
import { api, errorMessage } from '../api/client'
import type { DocumentItem } from '../api/types'

export function useDocuments() {
  const [documents, setDocuments] = useState<DocumentItem[]>([])
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState<string | null>(null)

  const refresh = useCallback(async () => {
    try {
      const list = await api.listDocuments()
      setDocuments(list.items)
      setError(null)
    } catch (err) {
      setError(errorMessage(err))
    } finally {
      setLoading(false)
    }
  }, [])

  useEffect(() => {
    let cancelled = false
    api
      .listDocuments()
      .then((list) => !cancelled && setDocuments(list.items))
      .catch((err) => !cancelled && setError(errorMessage(err)))
      .finally(() => !cancelled && setLoading(false))
    return () => {
      cancelled = true
    }
  }, [])

  return { documents, setDocuments, loading, error, refresh }
}

import { useState, type FormEvent } from 'react'
import { Link, Navigate } from 'react-router'
import { errorMessage } from '../api/client'
import { useAuth } from '../auth/useAuth'
import { Alert } from '../components/Alert'
import { Logo } from '../components/Logo'

export function AuthPage({ mode }: { mode: 'login' | 'register' }) {
  const { user, login, register } = useAuth()
  const [email, setEmail] = useState('')
  const [password, setPassword] = useState('')
  const [error, setError] = useState<string | null>(null)
  const [busy, setBusy] = useState(false)
  const isRegister = mode === 'register'

  if (user) return <Navigate to="/" replace />

  async function onSubmit(e: FormEvent) {
    e.preventDefault()
    setError(null)
    if (isRegister && password.length < 10) {
      setError('Password must be at least 10 characters.')
      return
    }
    setBusy(true)
    try {
      await (isRegister ? register(email, password) : login(email, password))
    } catch (err) {
      setError(errorMessage(err))
    } finally {
      setBusy(false)
    }
  }

  return (
    <main className="flex min-h-screen items-center justify-center px-4">
      <div className="w-full max-w-sm">
        <div className="mb-8 flex flex-col items-center gap-3 text-center">
          <Logo className="h-10 w-10" />
          <h1 className="text-2xl font-semibold">{isRegister ? 'Create your account' : 'Sign in to KnowledgePilot'}</h1>
          <p className="text-sm text-slate-500">Grounded answers from your own documents, with citations.</p>
        </div>
        <form onSubmit={onSubmit} className="card space-y-4 p-6" noValidate>
          {error && <Alert kind="error">{error}</Alert>}
          <label className="block space-y-1.5">
            <span className="text-sm font-medium">Email</span>
            <input
              className="input"
              type="email"
              autoComplete="email"
              required
              value={email}
              onChange={(e) => setEmail(e.target.value)}
            />
          </label>
          <label className="block space-y-1.5">
            <span className="text-sm font-medium">Password</span>
            <input
              className="input"
              type="password"
              autoComplete={isRegister ? 'new-password' : 'current-password'}
              required
              minLength={isRegister ? 10 : 1}
              maxLength={128}
              value={password}
              onChange={(e) => setPassword(e.target.value)}
              aria-describedby={isRegister ? 'password-hint' : undefined}
            />
          </label>
          {isRegister && (
            <p id="password-hint" className="-mt-2 text-xs text-slate-500">
              At least 10 characters.
            </p>
          )}
          <button type="submit" className="btn-primary w-full" disabled={busy || !email || !password}>
            {busy ? 'Please wait…' : isRegister ? 'Create account' : 'Sign in'}
          </button>
        </form>
        <p className="mt-6 text-center text-sm text-slate-600">
          {isRegister ? 'Already have an account? ' : 'New here? '}
          <Link className="font-medium text-indigo-600 hover:underline" to={isRegister ? '/login' : '/register'}>
            {isRegister ? 'Sign in' : 'Create an account'}
          </Link>
        </p>
      </div>
    </main>
  )
}

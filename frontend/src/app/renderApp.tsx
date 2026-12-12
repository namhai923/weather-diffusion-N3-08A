import { render, screen } from '@testing-library/react'
import App from './App'

// Test helper: the whole app at /app (the landing page is at /), once its lazily loaded shell
// is on screen.
export async function renderApp(path = '/app') {
  window.history.replaceState(null, '', path)
  const result = render(<App />)
  await screen.findByRole('navigation', { name: 'Main' }, { timeout: 5000 })
  return result
}

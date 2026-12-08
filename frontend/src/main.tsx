import { StrictMode } from 'react'
import { createRoot } from 'react-dom/client'
import './app/index.css'
import './app/App.css' // the shell and shared pieces first: feature styles load after them
import App from './app/App.tsx'

createRoot(document.getElementById('root')!).render(
  <StrictMode>
    <App />
  </StrictMode>,
)

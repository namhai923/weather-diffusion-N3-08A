import { StrictMode } from 'react'
import { createRoot } from 'react-dom/client'
import './app/index.css'
import './app/App.css' // the shell and shared pieces first: feature styles load after them
import './app/responsive.css' // smaller and larger windows, fingers
import './app/motion.css' // hover, press and ambient motion (off with reduced motion)
import './shared/i18n/i18n' // languages, before any component reads a string
import App from './app/App.tsx'

createRoot(document.getElementById('root')!).render(
  <StrictMode>
    <App />
  </StrictMode>,
)

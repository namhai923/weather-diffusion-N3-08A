import '@testing-library/jest-dom/vitest'
import { cleanup } from '@testing-library/react'
import { afterEach } from 'vitest'
import './shared/i18n/i18n' // English, as the tests read the English strings

// Vitest globals are off, so Testing Library cannot register its auto-cleanup
afterEach(() => cleanup())

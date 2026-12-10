import { render, screen } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { useState } from 'react'
import { describe, expect, it } from 'vitest'
import { START_WEATHER } from '../../lib/presets'
import { PhotoTimeField, WeatherSettings } from './WeatherSettings'

function Card() {
  const [weather, setWeather] = useState(START_WEATHER)
  return <WeatherSettings name="t" weather={weather} onChange={setWeather} />
}

const chipOf = (name: string) => screen.getByRole('radio', { name }).closest('.chip')!

describe('WeatherSettings chips', () => {
  it('burst a ring when pressed, also when already on, but not when on from the start', async () => {
    const user = userEvent.setup()
    render(<Card />)
    expect(screen.getByRole('radio', { name: 'Rainy' })).toBeChecked()
    expect(chipOf('Rainy').querySelector('.chip-burst')).toBeNull()
    await user.click(screen.getByRole('radio', { name: 'Rainy' })) // already on: the echo still plays
    expect(chipOf('Rainy').querySelector('.chip-burst')).not.toBeNull()
    await user.click(screen.getByRole('radio', { name: 'Foggy' }))
    expect(screen.getByRole('radio', { name: 'Foggy' })).toBeChecked()
    expect(chipOf('Foggy').querySelector('.chip-burst')).not.toBeNull()
  })
})

describe('PhotoTimeField', () => {
  it('is a pill with the short choice inside and a menu of the four', async () => {
    const seen: string[] = []
    const { rerender } = render(<PhotoTimeField value="auto" onChange={(v) => seen.push(v)} />)
    const pill = screen.getByRole('button', { name: 'Taken at Auto' })
    await userEvent.click(pill)
    expect(screen.getByRole('menuitemradio', { name: 'Auto-detect' })).toHaveAttribute('aria-checked', 'true')
    expect(screen.getByRole('menuitemradio', { name: 'Auto-detect' })).toHaveFocus()
    await userEvent.click(screen.getByRole('menuitemradio', { name: 'Night' }))
    expect(seen).toEqual(['night'])
    expect(screen.queryByRole('menu')).not.toBeInTheDocument()
    expect(pill).toHaveFocus()
    rerender(<PhotoTimeField value="night" onChange={() => {}} />)
    expect(screen.getByRole('button', { name: 'Taken at Night' })).toBeInTheDocument()
  })

  it('shows what was detected only on Auto', async () => {
    const { rerender } = render(<PhotoTimeField value="auto" detected="day" onChange={() => {}} />)
    await userEvent.click(screen.getByRole('button', { name: 'Taken at Auto · day' }))
    expect(screen.getByRole('menuitemradio', { name: 'Auto-detect · day' })).toBeInTheDocument()
    rerender(<PhotoTimeField value="daytime" detected="day" onChange={() => {}} />)
    expect(screen.getByRole('button', { name: 'Taken at Day' })).toBeInTheDocument()
  })

  it('cannot be opened while a run goes', () => {
    render(<PhotoTimeField value="auto" disabled onChange={() => {}} />)
    expect(screen.getByRole('button', { name: 'Taken at Auto' })).toBeDisabled()
  })
})

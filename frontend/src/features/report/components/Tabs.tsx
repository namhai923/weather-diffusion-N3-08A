import { useId, useRef, useState, type KeyboardEvent, type ReactNode } from 'react'

export type TabItem = { id: string; tab: ReactNode; panel: ReactNode; className?: string }

// Tabs drawn as a row of steps (methods A–E, the pipeline). Arrow keys move between them.
export function StepTabs({
  label,
  items,
  initial,
  listClass,
  tabClass,
  panelClass,
}: {
  label: string
  items: TabItem[]
  initial: string
  listClass: string
  tabClass: string
  panelClass: string
}) {
  const [selected, setSelected] = useState(initial)
  const base = useId()
  const refs = useRef<(HTMLButtonElement | null)[]>([])
  const onKey = (e: KeyboardEvent, i: number) => {
    const d = e.key === 'ArrowRight' ? 1 : e.key === 'ArrowLeft' ? -1 : 0
    if (!d) return
    e.preventDefault()
    const n = (i + d + items.length) % items.length
    setSelected(items[n].id)
    refs.current[n]?.focus()
  }
  return (
    <>
      <div className={listClass} role="tablist" aria-label={label}>
        {items.map((it, i) => (
          <button
            key={it.id}
            ref={(el) => {
              refs.current[i] = el
            }}
            type="button"
            role="tab"
            id={`${base}-t-${it.id}`}
            aria-controls={`${base}-p-${it.id}`}
            aria-selected={it.id === selected}
            tabIndex={it.id === selected ? 0 : -1}
            className={[tabClass, it.className].filter(Boolean).join(' ')}
            onClick={() => setSelected(it.id)}
            onKeyDown={(e) => onKey(e, i)}
          >
            {it.tab}
          </button>
        ))}
      </div>
      {items.map((it) => (
        <div key={it.id} role="tabpanel" id={`${base}-p-${it.id}`} aria-labelledby={`${base}-t-${it.id}`} hidden={it.id !== selected} className={panelClass}>
          {it.panel}
        </div>
      ))}
    </>
  )
}

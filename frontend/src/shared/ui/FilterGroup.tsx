import type { ReactNode } from 'react'

// A row of pill buttons that pick one filter (aria-pressed on the chosen one). Extra toggles
// that are not part of the choice (e.g. "+ Passed") go in children. Styles: .filters in App.css.
export function FilterGroup<T extends string>({
  label,
  options,
  value,
  onChange,
  children,
}: {
  label: string
  options: readonly { value: T; label: ReactNode }[]
  value: T
  onChange: (value: T) => void
  children?: ReactNode
}) {
  return (
    <div className="filters" role="group" aria-label={label}>
      {options.map((o) => (
        <button key={o.value} type="button" aria-pressed={value === o.value} onClick={() => onChange(o.value)}>
          {o.label}
        </button>
      ))}
      {children}
    </div>
  )
}

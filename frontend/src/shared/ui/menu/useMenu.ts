import { useEffect, useId, useRef, useState, type KeyboardEvent } from 'react'

// A button with a small menu under (or over) it: "+ Labels", "Taken at". Opening focuses the
// chosen item (or the first); arrow keys, Home and End move between the items (a
// checkbox in it counts as one); Escape or a click elsewhere closes it and focus goes back to the button; Tab closes it and moves on.
// Wrap button and menu in an element with `ref={box}` and class "menu-box" (Menu.css).
export function useMenu() {
  const [open, setOpen] = useState(false)
  const id = useId()
  const box = useRef<HTMLSpanElement>(null)
  const button = useRef<HTMLButtonElement>(null)
  const items = () => [...(box.current?.querySelectorAll<HTMLElement>('[role^=menuitem], .menu input') ?? [])]

  useEffect(() => {
    if (!open) return
    const list = items()
    ;(list.find((el) => el.matches('[role=menuitemradio][aria-checked=true]')) ?? list[0])?.focus()
    const onDown = (e: PointerEvent) => {
      if (!box.current?.contains(e.target as Node)) setOpen(false)
    }
    document.addEventListener('pointerdown', onDown)
    return () => document.removeEventListener('pointerdown', onDown)
  }, [open])

  const close = () => {
    setOpen(false)
    button.current?.focus()
  }

  const onMenuKeyDown = (e: KeyboardEvent) => {
    const list = items()
    const at = list.indexOf(document.activeElement as HTMLElement)
    const to = (i: number) => {
      e.preventDefault()
      list[(i + list.length) % list.length]?.focus()
    }
    if (e.key === 'Escape') {
      e.preventDefault()
      close()
    } else if (e.key === 'ArrowDown') to(at + 1)
    else if (e.key === 'ArrowUp') to(at - 1)
    else if (e.key === 'Home') to(0)
    else if (e.key === 'End') to(list.length - 1)
    else if (e.key === 'Tab') setOpen(false)
  }

  return {
    open,
    id,
    box,
    button,
    close,
    toggle: () => setOpen(!open),
    // spread on the button
    buttonProps: { 'aria-haspopup': 'menu' as const, 'aria-expanded': open, 'aria-controls': open ? id : undefined },
    // spread on the menu
    menuProps: { id, role: 'menu', className: 'menu', onKeyDown: onMenuKeyDown },
  }
}

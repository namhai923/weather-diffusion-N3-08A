import { fireEvent, render, screen, within } from '@testing-library/react'
import { afterAll, beforeAll, describe, expect, it } from 'vitest'
import i18n from '../../../shared/i18n/i18n'
import { ReportPage } from './ReportPage'

describe('ReportPage', () => {
  beforeAll(async () => {
    await i18n.changeLanguage('vi')
  })
  afterAll(async () => {
    await i18n.changeLanguage('en')
  })

  it('has the report sections and a contents list', () => {
    render(<ReportPage />)
    expect(screen.getByRole('heading', { level: 1 })).toHaveTextContent('Đổi thời tiết cho ảnh lái xe mà vẫn giữ nhãn')
    for (const name of ['Bài toán', 'Kiến trúc', 'Kết quả', 'Điểm minh bạch cần lưu ý', 'Tính khả thi', 'Hướng phát triển'])
      expect(screen.getByRole('heading', { level: 2, name: new RegExp(name) })).toBeInTheDocument()
    const toc = screen.getByRole('navigation', { name: 'Mục lục' })
    expect(within(toc).getAllByRole('link')).toHaveLength(16)
    expect(document.title).toBe('WeatherGen · Báo cáo kỹ thuật')
  })

  it('opens E first and switches methods with the tabs', () => {
    render(<ReportPage />)
    const tabs = within(screen.getByRole('tablist', { name: 'Các phương pháp' })).getAllByRole('tab')
    expect(tabs.map((t) => t.getAttribute('aria-selected'))).toEqual(['false', 'false', 'false', 'false', 'true'])
    fireEvent.click(tabs[0])
    expect(screen.getByRole('tabpanel', { name: /A/ })).toHaveTextContent('6.1 s/ảnh')
    fireEvent.keyDown(tabs[0], { key: 'ArrowLeft' })
    expect(tabs[4]).toHaveAttribute('aria-selected', 'true')
  })

  it('switches the A–D chart metric', () => {
    render(<ReportPage />)
    const group = screen.getAllByRole('group', { name: 'Chỉ số' })[0]
    fireEvent.click(within(group).getByRole('button', { name: 'VRAM' }))
    expect(within(group).getByRole('button', { name: 'VRAM' })).toHaveAttribute('aria-pressed', 'true')
    expect(screen.getByRole('img', { name: /VRAM đỉnh: A 4.57 GB/ })).toBeInTheDocument()
  })

  it('compares E with the source photo or with D, for the condition picked', () => {
    render(<ReportPage />)
    const before = () => screen.getByRole('img', { name: /^(Ảnh gốc|.*ảnh do D tạo)/ })
    expect(before()).toHaveAttribute('src', '/report/rain-source.webp')
    fireEvent.click(screen.getByRole('button', { name: 'Bản D' }))
    expect(before()).toHaveAttribute('src', '/report/rain-d.webp')
    fireEvent.click(within(screen.getByRole('group', { name: 'Chọn điều kiện' })).getByRole('button', { name: 'Sương mù' }))
    expect(before()).toHaveAttribute('src', '/report/fog-d.webp')
    fireEvent.click(screen.getByRole('checkbox', { name: 'Hiện khung kiểm định' }))
    expect(screen.getByRole('img', { name: /ảnh do E tạo/ })).toHaveAttribute('src', '/report/fog-e-boxes.webp')
  })

  it('opens a condition from its chart row', () => {
    render(<ReportPage />)
    fireEvent.click(screen.getByRole('button', { name: /^Tuyết rơi: D .*Xem ảnh mẫu/ }))
    expect(screen.getByRole('img', { name: /ảnh do E tạo/ })).toHaveAttribute('src', '/report/snow-e.webp')
  })

  it('keeps #ids out of the address', () => {
    render(<ReportPage />)
    fireEvent.click(screen.getByRole('link', { name: '4. Kết quả' }))
    expect(window.location.hash).toBe('')
  })
})

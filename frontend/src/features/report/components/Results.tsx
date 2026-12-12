import { useRef, useState, type CSSProperties } from 'react'
import { CONDITIONS } from '../model/conditions'
import { prefersMotion } from '../../../shared/ui/motion/prefersMotion'
import { ConditionChart, DecisionBars, MethodsChart } from './Charts'
import { BeforeAfter, Gallery } from './Figure'

const DELTAS: ['good' | 'flat' | 'bad', string, string, string][] = [
  ['good', 'Giữ vật thể', '78.7% → 90.4%', '310/343 box · ▲ 11.7'],
  ['good', 'Vật thể nhỏ ở xa', '50.5% → 79.4%', '77/97 box · ▲ 28.9'],
  ['good', 'Theo YOLOv8l', '75.0% → 87.9%', '334/380 box · ▲ 12.9'],
  ['good', 'Cạnh biển báo và đèn', '0.730 → 0.880', '▲ 0.150'],
  ['good', 'Bố cục (Canny SSIM)', '0.759 → 0.773', '▲ 0.013'],
  ['good', 'MUSIQ / NIQE', '47.6 → 49.4 / 4.40 → 4.18', 'cả hai tốt hơn'],
  ['flat', 'Đúng thời tiết (CLIP)', '57.4% → 59.6%', '27 → 28 trên 47 · gần như không đổi'],
  ['bad', 'Vẻ ảnh chụp (CLIP)', '0.476 → 0.445', '▼ kém tự nhiên hơn'],
  ['bad', 'Phát hiện không khớp nhãn', '0.22 → 0.28 / ảnh', '▲ nhiều hơn'],
]

// E's value is bold where it is better than D's.
const NIGHT: [string, number, number, string, string, boolean][] = [
  ['Giữ vật thể', 35, 50, 'D 35% (7/20)', 'E 50% (10/20)', true],
  ['Vật thể nhỏ', 0, 0, 'D 0/5', 'E 0/5', false],
  ['Đúng thời tiết', 80, 100, 'D 4/5', 'E 5/5', true],
]

export function Results() {
  const [current, setCurrent] = useState(CONDITIONS[0].key)
  const figure = useRef<HTMLElement>(null)
  // A row of the condition chart opens its sample in figure 1 and brings the figure into view.
  const openSample = (key: string) => {
    setCurrent(key)
    figure.current?.scrollIntoView?.({ behavior: prefersMotion() ? 'smooth' : 'auto', block: 'center' })
  }
  return (
    <section id="results">
      <h2>
        <span className="rp-n">4</span>Kết quả
      </h2>
      <h3 id="results-runs">Hai lượt benchmark</h3>
      <div className="rp-runs">
        <div className="rp-run">
          <span className="rp-rtag">Lượt 1 · chọn phương pháp nền</span>
          <div className="rp-rflow">
            <span className="rp-rk">A</span>
            <span className="rp-rk">B</span>
            <span className="rp-rk">C</span>
            <span className="rp-rk rp-d">D</span>
            <span className="rp-rwin">→ chọn D</span>
          </div>
          <ul>
            <li>44 ảnh BDD100K (A: 36), 6 điều kiện</li>
            <li>YOLO, chấm trước lớp vật lý</li>
            <li>Có đo thời gian, VRAM, ảnh dùng được mỗi giờ</li>
          </ul>
        </div>
        <div className="rp-run">
          <span className="rp-rtag">Lượt 2 · đo phần E thêm vào</span>
          <div className="rp-rflow">
            <span className="rp-rk rp-d">D</span>
            <span className="rp-rvs">vs</span>
            <span className="rp-rk rp-e">E</span>
            <span className="rp-rwin">→ chọn E</span>
          </div>
          <ul>
            <li>50 cặp ảnh BDD100K, 12 điều kiện, seed 42</li>
            <li>YOLO11m độc lập (YOLOv8l chỉ dùng để chọn bản sửa của E)</li>
            <li>Không đo thời gian và VRAM</li>
          </ul>
        </div>
      </div>
      <p className="rp-callout">
        Hai lượt dùng bộ ảnh và bộ nhận diện khác nhau, nên số của D ở hai lượt không so trực tiếp được (giữ vật thể 66.5% ở lượt 1, 78.7% ở lượt 2). Cả hai khớp nhãn theo loại
        vật thể với IoU ≥ 0.5 và chỉ tính box mà bộ nhận diện thấy trên ảnh gốc; box nhỏ là box dưới 32 × 32 px.
      </p>

      <h3 id="results-ad">Chọn D trong bốn phương pháp</h3>
      <MethodsChart />
      <p>
        A chạy nhanh gấp gần ba lần nhưng phần lớn ảnh làm mất nhãn, nên số ảnh dùng được thấp. D giữ nhãn tốt nhất và đúng thời tiết nhiều nhất, nên cho nhiều ảnh dùng được
        nhất. C cho ảnh gần ảnh thật nhất, nhưng sai thời tiết ở gần một phần ba số ảnh. "Dùng được" nghĩa là ảnh giữ ít nhất 70% vật thể.
      </p>

      <h3 id="results-de">Từ D đến E trên 50 ảnh</h3>
      <div className="rp-deltas">
        {DELTAS.map(([tone, name, value, note]) => (
          <div key={name} className={`rp-delta rp-${tone}`}>
            <span>{name}</span>
            <b>{value}</b>
            <small>{note}</small>
          </div>
        ))}
      </div>
      <div className="rp-card">
        <h4 className="rp-ch">Quyết định của bước kiểm tra tự động</h4>
        <DecisionBars />
        <p className="rp-muted rp-small">So từng ảnh: E tốt hơn D ở 22 ảnh, ngang D ở 25 ảnh, kém D ở 0 ảnh; 3 ảnh không có vật thể nào để chấm.</p>
      </div>

      <h3 id="results-cond">Theo 12 điều kiện</h3>
      <ConditionChart conditions={CONDITIONS} current={current} onPick={openSample} />
      <p className="rp-muted">Bấm một dòng để xem ảnh mẫu của điều kiện đó bên dưới.</p>
      <BeforeAfter ref={figure} conditions={CONDITIONS} current={current} onPick={setCurrent} />
      <Gallery conditions={CONDITIONS} current={current} onPick={openSample} />

      <h3 id="results-night">5 ảnh đêm có nhãn tay</h3>
      <div className="rp-mini">
        {NIGHT.map(([name, d, e, dText, eText, better]) => (
          <div key={name} className="rp-mrow">
            <span>{name}</span>
            <span className="rp-bars">
              <i className="rp-b rp-d" style={{ '--v': `${d}%` } as CSSProperties} />
              <i className="rp-b rp-e" style={{ '--v': `${e}%` } as CSSProperties} />
            </span>
            <span className="rp-mv">
              {dText} → {better ? <b>{eText}</b> : eText}
            </span>
          </div>
        ))}
      </div>
      <p className="rp-muted">Lượt nhỏ chạy riêng chiều đêm → ngày. Kết hợp với 11 ảnh trong lượt 50 ảnh (E 70%), đây vẫn là chiều yếu nhất.</p>
    </section>
  )
}

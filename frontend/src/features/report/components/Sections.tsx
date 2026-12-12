import { Fragment } from 'react'
import { StepTabs } from './Tabs'

// The report's text sections. Numbers come from the two benchmark runs (README, Benchmark results).

export function Summary() {
  return (
    <section id="summary" className="rp-hero-s">
      <p className="rp-kicker">Báo cáo dự án N3-08A · Weather Diffusion · BDD100K</p>
      <h1>Đổi thời tiết cho ảnh lái xe mà vẫn giữ nhãn</h1>
      <p className="rp-lead">
        WeatherGen chuyển ảnh lái xe ban ngày, trời quang sang mưa, sương mù, tuyết, hoàng hôn hoặc ban đêm. Vị trí xe, người đi bộ và biển báo được giữ nguyên, nên bộ nhãn
        bounding box có sẵn dùng lại được. Nhóm thử bốn phương pháp (A–D), chọn D, rồi thêm một vòng phục hồi vật thể thành phương pháp E.
      </p>
      <div className="rp-stats">
        <div className="rp-stat">
          <b>90.4%</b>
          <span>vật thể giữ đúng vị trí</span>
          <small>
            <i className="rp-up">▲ 11.7</i> so với D (78.7%)
          </small>
        </div>
        <div className="rp-stat">
          <b>79.4%</b>
          <span>vật thể nhỏ ở xa giữ được</span>
          <small>
            <i className="rp-up">▲ 28.9</i> so với D (50.5%)
          </small>
        </div>
        <div className="rp-stat">
          <b>5 / 50</b>
          <span>ảnh bị loại (Reject)</span>
          <small>
            <i className="rp-up">▼ 11 ảnh</i> so với D (16 / 50)
          </small>
        </div>
        <div className="rp-stat">
          <b>82.7</b>
          <span>ảnh dùng được mỗi giờ trên T4</span>
          <small>đo trên bản D</small>
        </div>
      </div>
      <p className="rp-fine">Số của E đo trên 50 ảnh BDD100K, 12 điều kiện thời tiết và ánh sáng, chấm bằng YOLO11m độc lập. Chi tiết ở mục 4.</p>
    </section>
  )
}

const FLOW = [
  ['Ảnh ngày quang', '+ nhãn BDD100K'],
  ['WeatherGen', 'đổi ánh sáng, giữ hình học'],
  ['Ảnh mưa, sương, đêm…', 'cùng bộ nhãn'],
  ['Kiểm tra tự động', 'Pass / Review / Reject'],
  ['Người duyệt', 'quyết định cuối'],
]

export function Problem() {
  return (
    <section id="problem">
      <h2>
        <span className="rp-n">1</span>Bài toán
      </h2>
      <p>
        Mô hình nhận diện vật thể cho xe tự lái có rất ít ảnh mưa, sương mù, tuyết và ban đêm. Đi chụp thêm thì tốn kém và nguy hiểm, còn gán nhãn lại bằng tay thì tốn nhiều
        công. Ý tưởng: lấy ảnh ban ngày đã có nhãn, đổi thời tiết, và giữ nguyên vị trí mọi vật thể để dùng lại nhãn.
      </p>
      <div className="rp-flow" aria-label="Luồng dữ liệu">
        {FLOW.map(([b, s], i) => (
          <Fragment key={b}>
            {i > 0 && (
              <span className="rp-farrow" aria-hidden="true">
                →
              </span>
            )}
            <div className={`rp-fbox${i === 1 ? ' rp-hl' : ''}`}>
              <b>{b}</b>
              <span>{s}</span>
            </div>
          </Fragment>
        ))}
      </div>
      <div className="rp-two">
        <div className="rp-card">
          <h3>Vì sao không dùng thẳng mô hình sinh ảnh</h3>
          <ul className="rp-ico rp-bad">
            <li>
              <b>Lệch hoặc mất nhãn.</b> Mô hình vẽ lại hình dáng xe, làm nhòe hoặc xóa biển báo, đèn và người ở xa.
            </li>
            <li>
              <b>Vật thể ảo.</b> Thêm xe không có trong ảnh gốc, tức là thêm nhãn sai.
            </li>
            <li>
              <b>Khó điều khiển.</b> Prompt văn bản không chỉnh mượt được lượng mưa hay độ dày sương.
            </li>
            <li>
              <b>Phần cứng.</b> Phải chạy trên GPU phổ thông (T4), không cần cụm cỡ H100.
            </li>
          </ul>
        </div>
        <div className="rp-card">
          <h3>Hai chỉ số đánh giá</h3>
          <ol className="rp-metrics">
            <li>
              <b>Tỷ lệ ảnh giữ đúng nhãn gốc</b>
              <span>đo tự động, xác nhận bằng duyệt tay</span>
            </li>
            <li>
              <b>Số ảnh có nhãn dùng được mỗi giờ</b>
              <span>trên một GPU T4</span>
            </li>
          </ol>
          <p className="rp-muted">Người duyệt luôn quyết định cuối cùng; hệ thống không tự xóa ảnh nào.</p>
        </div>
      </div>
    </section>
  )
}

const METHODS: [string, string, string, string][] = [
  [
    'A',
    'ControlNet viền + chiều sâu, rồi lớp vật lý',
    'ControlNet theo viền (Canny) và chiều sâu, rồi phủ sương, mưa, nắng bằng lớp vật lý.',
    'Nhanh nhất (6.1 s/ảnh) nhưng chỉ giữ 46.7% vật thể, nên chỉ 49 ảnh dùng được mỗi giờ; vật thể nhỏ ở xa dễ bị nhòe.',
  ],
  ['B', 'Đổi nền trước khi vẽ', 'Đổi ánh sáng bầu trời và mặt đường trước khi diffusion chạy, để màu và ngữ cảnh ổn định.', 'Bố cục ổn định nhưng thời tiết đôi khi chưa tự nhiên; chậm nhất (18.1 s/ảnh).'],
  [
    'C',
    'Ba ControlNet + phục hồi chi tiết',
    'Ba ControlNet song song (viền, chiều sâu, màu và chất liệu) kèm bước phục hồi chi tiết.',
    'Ảnh gần ảnh thật nhất (KID 0.89) nhưng chỉ 68.2% ảnh đúng thời tiết; giữ nhãn chưa đạt.',
  ],
  [
    'D',
    'Gộp A + B + C, ghim vùng vật thể',
    'Gộp ưu điểm của A, B, C; sửa lỗi prompt mưa bị cắt; ghim vùng vật thể (box pinning).',
    '82.7 ảnh dùng được mỗi giờ, nhiều nhất trong bốn bản. Vẫn mất gần một nửa vật thể nhỏ ở xa (chỉ giữ 50.5%).',
  ],
  [
    'E',
    'D + vòng phục hồi vùng vật thể',
    'Giữ nguyên pipeline của D, thêm một vòng cuối: tìm vật thể bị mờ hoặc mất sau khi đổi thời tiết, sửa cục bộ đúng vùng đó, rồi kiểm tra lại.',
    'Giữ 90.4% vật thể (D: 78.7%) và 79.4% vật thể nhỏ (D: 50.5%), không ảnh nào kém hơn D. Đổi lại ảnh kém tự nhiên hơn một chút.',
  ],
]

export function Method() {
  return (
    <section id="method">
      <h2>
        <span className="rp-n">2</span>Phương pháp: từ A–D đến E
      </h2>
      <p>
        Nguyên tắc chung: <b>đổi ánh sáng, không đổi hình học, rồi đo lại</b>. Mọi bản đều dùng Stable Diffusion 1.5 (Realistic Vision 5.1) và không cần huấn luyện lại. Bấm từng
        bản để xem ý tưởng và kết quả.
      </p>
      <StepTabs
        label="Các phương pháp"
        initial="E"
        listClass="rp-mline"
        tabClass="rp-mstep"
        panelClass="rp-mpanel"
        items={METHODS.map(([k, short, idea, result]) => ({
          id: k,
          className: 'DE'.includes(k) ? 'rp-chosen' : undefined,
          tab: (
            <>
              <span className="rp-mk">{k}</span>
              <span className="rp-ms">{short}</span>
            </>
          ),
          panel: (
            <>
              <div>
                <h4>Ý tưởng</h4>
                <p>{idea}</p>
              </div>
              <div>
                <h4>{'DE'.includes(k) ? 'Kết quả' : 'Hạn chế'}</h4>
                <p>{result}</p>
              </div>
            </>
          ),
        }))}
      />
    </section>
  )
}

const STEPS: [string, string, string][] = [
  [
    'Thanh trượt → prompt',
    'CLIP · 77 token',
    '6 tham số theo chuẩn CARLA cộng thêm tuyết được đổi thành prompt và cường độ chỉnh sửa. Từ khóa thời tiết đứng đầu để CLIP không cắt mất ở giới hạn 77 token.',
  ],
  ['Depth map', 'Depth Anything V2', 'Chạy một lần mỗi ảnh. Kết quả dùng cho ba việc: giữ bố cục vật thể ở xa, dẫn hướng đổi nền và tính sương theo khoảng cách.'],
  [
    'Chuẩn bị nền',
    'SegFormer',
    'Tách trời, mặt đường và xe để đổi trước ánh sáng đêm hoặc hoàng hôn, mặt đường ướt hay lớp tuyết. Nhờ vậy diffusion đi đúng hướng ngay từ đầu.',
  ],
  [
    'Diffusion có khóa hình học',
    '3 ControlNet + box pinning',
    'Canny giữ đường viền, Depth giữ bố cục, Tile giữ màu và chất liệu. Box pinning giữ vùng vật thể; vòng phục hồi của E sửa lại vật thể bị mờ.',
  ],
  [
    'Lớp vật lý và kiểm tra',
    'Koschmieder · YOLO + CLIP',
    'Sương mù (Koschmieder trên depth map), vệt mưa và bông tuyết được vẽ bằng công thức, nên không thể làm lệch xe. Sau đó YOLO và CLIP chấm nhãn độc lập.',
  ],
]

export function Architecture() {
  return (
    <section id="arch">
      <h2>
        <span className="rp-n">3</span>Kiến trúc
      </h2>
      <h3 id="arch-pipeline">Pipeline cho một ảnh</h3>
      <p className="rp-muted">Bấm một bước để xem nó làm gì.</p>
      <StepTabs
        label="Các bước của pipeline"
        initial="3"
        listClass="rp-pline"
        tabClass="rp-pstep"
        panelClass="rp-ppanel"
        items={STEPS.map(([name, tool, body], i) => ({
          id: String(i),
          tab: (
            <>
              <span className="rp-pn">{i + 1}</span>
              <span className="rp-pname">{name}</span>
              <span className="rp-ptool">{tool}</span>
            </>
          ),
          panel: (
            <>
              <b>
                {i + 1}. {name}.
              </b>{' '}
              {body}
            </>
          ),
        }))}
      />
      <h3 id="arch-system">Hệ thống</h3>
      <div className="rp-sys">
        <div className="rp-sbox">
          <span className="rp-stag">Frontend</span>
          <b>React + Vite + TypeScript</b>
          <span>Vercel</span>
          <p>Tạo một ảnh, chạy lô tới 200 ảnh, hàng đợi duyệt. Kết quả duyệt lưu trong IndexedDB; máy chủ không giữ ảnh người dùng.</p>
        </div>
        <div className="rp-slink" aria-hidden="true">
          <span>Job API</span>⇄<span>tiến độ + ảnh xem trước</span>
        </div>
        <div className="rp-sbox">
          <span className="rp-stag">Backend GPU</span>
          <b>FastAPI + Modal serverless</b>
          <span>GPU T4</span>
          <p>Xem nhanh trên CPU (~3s) hoặc diffusion trên GPU (~15s). Tự tắt sau 5 phút không dùng.</p>
        </div>
        <div className="rp-slink" aria-hidden="true">
          <span>mỗi ảnh</span>→<span>chấm nhãn</span>
        </div>
        <div className="rp-sbox">
          <span className="rp-stag">Kiểm định</span>
          <b>YOLO + Hungarian + OpenCLIP</b>
          <span>backend/verify</span>
          <p>So nhãn gốc với ảnh sinh, kiểm tra thời tiết đích và bố cục, xếp Pass / Review / Reject kèm audit metadata JSON.</p>
        </div>
      </div>
      <h3 id="arch-app">Ứng dụng web</h3>
      <div className="rp-apps">
        <div className="rp-card rp-app">
          <h4>Tạo một ảnh</h4>
          <p>
            4 nhóm thời tiết × 4 thời điểm, thanh trượt mây, mưa, sương, độ ướt, tuyết và seed. Cảnh báo khi ảnh gốc đã mưa hoặc là ảnh đêm. "How it was made" cho xem depth map,
            mặt nạ phân đoạn và từng bước.
          </p>
        </div>
        <div className="rp-card rp-app">
          <h4>Chạy lô</h4>
          <p>
            Tới 200 ảnh, đọc nhãn BDD100K 2018 và 2020, khớp theo tên file. Đếm Đạt / Cần xem / Loại theo thời gian thực. Xuất <code>.zip</code> gồm ảnh, <code>.json</code> và{' '}
            <code>results.csv</code>.
          </p>
        </div>
        <div className="rp-card rp-app">
          <h4>Hàng đợi duyệt</h4>
          <p>
            Ảnh Loại và Cần xem lên đầu. Phím <kbd>K</kbd> giữ, <kbd>F</kbd> giữ kèm sửa nhãn, <kbd>R</kbd> tạo lại, <kbd>D</kbd> loại, <kbd>Space</kbd> xem ảnh gốc. Xuất ảnh
            được giữ, <code>labels.json</code> và <code>decisions.csv</code>.
          </p>
        </div>
        <div className="rp-card rp-app">
          <h4>Lưu vết</h4>
          <p>
            Mỗi khung được đánh dấu giữ được, bị mất hoặc mới xuất hiện. Audit metadata JSON lưu prompt, tham số, vùng đã ghim và phiên bản mô hình để chạy lại được.
          </p>
        </div>
      </div>
    </section>
  )
}

const LIMITS: [string, string, string][] = [
  [
    '0.476 → 0.445',
    'Đánh đổi nhỏ về độ tự nhiên',
    'Để giữ vật thể thật chắc, vài chi tiết nhỏ ở E có thể sắc hơn D một chút. Vẻ ảnh chụp giảm, KID cao hơn ở 7/9 điều kiện, phát hiện không khớp nhãn tăng từ 0.22 lên 0.28 mỗi ảnh.',
  ],
  [
    '59.6%',
    'Kiểm tra thời tiết còn yếu',
    'CLIP chỉ xác nhận đúng thời tiết ở 28/47 ảnh của E; với trời âm u, mưa phùn và ít mây là 0%, vì thay đổi quá nhẹ. Con số 97.7% ở lượt 1 đo trên 6 điều kiện rõ rệt hơn.',
  ],
  [
    '70%',
    'Đêm → ngày vẫn khó nhất',
    'E giữ 70% vật thể và 27% vật thể nhỏ, trong khi các điều kiện xuất phát từ ảnh ban ngày đạt 82%–100%: mô hình phải tự đoán chi tiết trong vùng tối.',
  ],
  ['82.7', 'Tốc độ là số của D', 'Lượt 2 không đo thời gian và VRAM, nên chưa biết vòng phục hồi của E làm chậm đi bao nhiêu.'],
  ['50 ảnh', 'Mẫu thử còn nhỏ', '3–11 ảnh mỗi điều kiện chưa đủ cho thống kê tin cậy. Ngưỡng Pass / Review / Reject chưa được hiệu chỉnh bằng duyệt tay.'],
]

export function Limits() {
  return (
    <section id="limits">
      <h2>
        <span className="rp-n">5</span>Điểm minh bạch cần lưu ý
      </h2>
      <div className="rp-lims">
        {LIMITS.map(([n, h, p]) => (
          <div key={h} className="rp-lim">
            <b className="rp-lnum">{n}</b>
            <h4>{h}</h4>
            <p>{p}</p>
          </div>
        ))}
      </div>
    </section>
  )
}

export function Feasibility() {
  return (
    <section id="feasibility">
      <h2>
        <span className="rp-n">6</span>Tính khả thi
      </h2>
      <div className="rp-feas">
        <div className="rp-card rp-f">
          <h4>Chi phí</h4>
          <p>Training-free. Modal T4 serverless lưu sẵn ~6 GB trọng số và tự tắt khi rảnh; cũng chạy trên Kaggle T4 miễn phí.</p>
        </div>
        <div className="rp-card rp-f">
          <h4>Năng suất</h4>
          <p>
            D: 16.8 s mỗi ảnh, 82.7 ảnh dùng được mỗi giờ, VRAM đỉnh 5.97 GB; lô tới 200 ảnh, xuất thẳng <code>labels.json</code> và <code>results.csv</code>.
          </p>
        </div>
        <div className="rp-card rp-f">
          <h4>Chất lượng</h4>
          <p>E giữ 90.4% vật thể và giảm hơn 3 lần số ảnh bị loại. Mọi ảnh qua kiểm định tự động và hàng đợi duyệt tay, có audit metadata.</p>
        </div>
        <div className="rp-card rp-f">
          <h4>Triển khai</h4>
          <p>Web app trên Vercel; API GPU tự triển khai lên Modal qua GitHub Actions CI/CD (lint, typecheck, pytest, vitest).</p>
        </div>
      </div>
      <div className="rp-two">
        <div className="rp-card rp-choose">
          <h4>✓ Hướng đã chọn</h4>
          <p>
            <b>SD 1.5 + ControlNet + lớp vật lý.</b> Vừa VRAM của T4; lớp vật lý (Koschmieder, mưa, tuyết) cho chỉnh cường độ bằng thanh trượt.
          </p>
          <p>
            <b>Chỉ làm chiều ngày quang → thời tiết xấu.</b> Đây là bài toán giảm hoặc đổi ánh sáng, đạt 82%–100% giữ vật thể.
          </p>
        </div>
        <div className="rp-card rp-reject">
          <h4>✕ Hướng đã loại</h4>
          <p>
            <b>2D → 3D → giả lập CARLA.</b> BDD100K không có nhãn 3D; CARLA dùng tài sản 3D riêng nên ảnh khác xa ảnh thật.
          </p>
          <p>
            <b>NVIDIA Cosmos Transfer, FLUX Kontext, Qwen-Image-Edit.</b> Cosmos cần GPU cỡ H100; các mô hình sửa ảnh cỡ lớn quá nặng cho T4 và khó điều khiển bằng thanh trượt số.
          </p>
        </div>
      </div>
    </section>
  )
}

const ROAD: [string, string, string[]][] = [
  [
    'Ngắn hạn',
    'Kiểm định quy mô lớn',
    ['Benchmark trên hàng trăm đến hàng nghìn ảnh thay vì 50.', 'Dùng decisions.csv để chỉnh ngưỡng Pass / Review / Reject.', 'Đo thời gian và VRAM của E; thêm một bộ nhận diện khác họ YOLO.'],
  ],
  [
    'Trung hạn',
    'Ca khó và nhiều GPU',
    ['Làm mượt vùng biên khi phục hồi vật thể nhỏ.', 'Cải thiện đêm → ngày (hiện 70%) và bãi đỗ xe đông.', 'Trạng thái job trong modal.Dict để chạy nhiều GPU song song.'],
  ],
  [
    'Dài hạn',
    'Thêm định dạng và video',
    ['Nhập và xuất COCO, YOLO format, KITTI.', 'Đo mức tăng mAP khi huấn luyện thêm dữ liệu WeatherGen E.', 'Video dashcam, thời tiết nhất quán giữa các khung hình.'],
  ],
]

// Wrap the file and module names in <code>, as the rest of the report does.
const withCode = (s: string) => s.split(/(decisions\.csv|modal\.Dict)/).map((part, i) => (i % 2 ? <code key={i}>{part}</code> : part))

export function Roadmap() {
  return (
    <section id="roadmap">
      <h2>
        <span className="rp-n">7</span>Hướng phát triển
      </h2>
      <ol className="rp-road">
        {ROAD.map(([when, title, items]) => (
          <li key={when}>
            <span className="rp-rp">{when}</span>
            <h4>{title}</h4>
            <ul>
              {items.map((t) => (
                <li key={t}>{withCode(t)}</li>
              ))}
            </ul>
          </li>
        ))}
      </ol>
    </section>
  )
}

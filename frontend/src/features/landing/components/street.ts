// The drawn street's weathers and its labeled objects (1280 x 720, like a BDD frame).
export type SceneWeather = 'clear' | 'rain' | 'fog' | 'snow' | 'night'

export const LABEL_BOXES = [
  { name: 'car', x: 292, y: 512, w: 336, h: 178 },
  { name: 'car', x: 598, y: 474, w: 86, h: 52 },
  { name: 'pedestrian', x: 1122, y: 478, w: 56, h: 170 },
  { name: 'traffic light', x: 979, y: 295, w: 42, h: 94 },
]

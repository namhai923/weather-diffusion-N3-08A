// A photo handed to Generate from outside the view (the landing page's "Drop a photo to try it").
// `id` changes on every hand-over, so the same file handed twice is taken twice.
export type HandedPhoto = { file: File; id: number }

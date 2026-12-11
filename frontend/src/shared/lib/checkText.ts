// What the weather check looked for, in plain words.
// "a photo of a street in heavy rain" -> "heavy rain"
export const targetName = (text: string) => text.replace(/^a photo of (a street (in |at |under |with )?)?/i, '')

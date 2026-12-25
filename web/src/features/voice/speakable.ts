/** Mirrors assistant/voice.py `ready_to_speak`: how much of a streaming answer can be spoken now. */
export function readyToSpeak(text: string, done: boolean): number {
  if (done) return text.length;
  let cut = 0;
  for (const match of text.matchAll(/[.!?…](?=\s)/g)) {
    const end = match.index + 1;
    const fences = text.slice(0, end).split("```").length - 1;
    if (fences % 2 === 0) cut = end;
  }
  return cut;
}

/** The column names of a CSV or TSV file, from the start of its text: the first line, split on the delimiter it uses. */

/** One line split into cells, honouring quotes ("a, b" is one cell and "" inside quotes is a quote). */
function cells(line: string, delimiter: string) {
  const result: string[] = []
  let cell = '', quoted = false
  for (let index = 0; index < line.length; index++) {
    const char = line[index]
    if (quoted) {
      if (char === '"' && line[index + 1] === '"') { cell += '"'; index++ } else if (char === '"') quoted = false
      else cell += char
    } else if (char === '"') quoted = true
    else if (char === delimiter) { result.push(cell); cell = '' }
    else cell += char
  }
  result.push(cell)
  return result.map((name) => name.trim())
}

/** The delimiter of a header line: a tab for a .tsv file, else whichever of comma, semicolon and tab appears most outside quotes. */
function delimiterOf(line: string, fileName: string) {
  if (fileName.toLowerCase().endsWith('.tsv')) return '\t'
  const outside = line.replace(/"[^"]*"/g, '')
  const counts = [',', ';', '\t'].map((char) => [char, outside.split(char).length - 1] as const)
  return counts.reduce((best, item) => item[1] > best[1] ? item : best, [',', 0] as readonly [string, number])[0]
}

/** The distinct, non-blank column names of the first line (a byte-order mark and blank lines at the start are ignored). */
export function headerOf(text: string, fileName: string) {
  const line = text.replace(/^﻿/, '').split(/\r\n|\n|\r/).find((candidate) => candidate.trim()) ?? ''
  const names = cells(line, delimiterOf(line, fileName)).filter(Boolean)
  return [...new Set(names)]
}

const LIKELY = ['situation', 'text', 'message', 'description', 'body', 'ticket', 'content']

/** The column most likely to hold the text to read: one named exactly like it, then one whose name contains such a word, else the first. */
export function guessColumn(names: string[]) {
  const lower = names.map((name) => name.toLowerCase())
  for (const match of [(name: string, word: string) => name === word, (name: string, word: string) => name.includes(word)]) {
    for (const word of LIKELY) {
      const index = lower.findIndex((name) => match(name, word))
      if (index >= 0) return names[index]
    }
  }
  return names[0] ?? ''
}

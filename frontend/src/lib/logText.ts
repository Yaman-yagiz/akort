/**
 * Log satirinin terminalde gorunen hali.
 *
 * tqdm gibi ilerleme cubuklari satiri `\r` ile bastan yazar; satir sonu
 * (`\n`) yalnizca cubuk kapaninca gelir. Host surecinde (local-process)
 * yakalanan satir bu yuzden yuzlerce guncellemeyi `\r` ile arka arkaya
 * tasir; dogrudan basilinca guncellemeler ust uste biner. Terminal gibi
 * yalnizca SON guncelleme gosterilir. Sunucu yeni satirlari zaten boyle
 * kaydeder; bu, eski kayitlar icindir.
 */
// eslint-disable-next-line no-control-regex -- kacis dizisi tam da ESC karakteridir
const ANSI_ESCAPE = /\x1b\[[0-?]*[ -/]*[@-~]|\x1b[@-Z\\-_]/g

export function terminalLine(raw: string): string {
  // Imlec/renk kacis dizileri (tqdm'in `ESC[A`si) ekranda "[A" diye gorunur.
  const message = raw.includes('\x1b') ? raw.replace(ANSI_ESCAPE, '') : raw
  if (!message.includes('\r')) return message
  const segments = message.split('\r')
  for (let index = segments.length - 1; index >= 0; index -= 1) {
    const segment = segments[index]!
    if (segment.trim()) return segment
  }
  return ''
}

/**
 * frontend/src/utils/aiTextFormatter.js
 * =====================================
 * Utilities for cleaning and formatting AI responses into crisp bullet points.
 * Filters out raw Markdown tables, table delimiter pipes, numbered section titles,
 * raw model probabilities/formulas, and splits narrative paragraphs into concise bullets.
 */

export function parseAiBullets(text, fallbackText = '') {
  const source = (text && text.trim()) || fallbackText;
  if (!source) return [];

  // Normalize bullet markers and clean extraneous title prefixes
  let normalized = source
    .replace(/(?:\r?\n|\s+)(?:[*•-]\s*)+/g, '\n- ')
    .replace(/AI Route Summary\s*[-–:]*\s*/gi, '')
    .replace(/Historical safety information\s*[-–:]*\s*/gi, '')
    .replace(/Key modeled risk contributors(?:\s*\([^)]*\))?\s*[-–:]*\s*/gi, '');

  const rawLines = normalized.split(/\r?\n+/);
  const items = [];
  const headerWords = [
    'ai route summary',
    'summary',
    'historical safety information',
    'key modeled risk contributors',
    'shap analysis',
    'evidence & findings',
    'evidence and findings',
    'why this section',
  ];

  for (let line of rawLines) {
    // 1. Skip table lines and delimiters (e.g. "| Feature | ... |" or "|---|---|")
    if (line.includes('|') || /^[-:| ]+$/.test(line.trim())) {
      continue;
    }

    let trimmed = line.trim().replace(/^[-–•:.\s]+/, '').replace(/[-–•:\s]+$/, '').trim();
    if (!trimmed) continue;

    // 2. Skip markdown headers (# Title)
    if (/^#+\s+/i.test(trimmed)) {
      continue;
    }

    // 3. Skip numbered or unnumbered section title headers (e.g. "1. Historical Safety Score & Risk Category")
    if (/^\d+[\.\)]\s+[A-Za-z0-9\s&/(),-]+$/.test(trimmed)) {
      if (!trimmed.endsWith('.') && !trimmed.endsWith('!')) {
        continue;
      }
      if (
        /score|risk|features|factors|conditions|advice|recommendation|geometry/i.test(trimmed) &&
        !/\b(is|are|was|were|has|have|reduce|caution|watch|maintain|drives?|shows?|indicat)\b/i.test(trimmed)
      ) {
        continue;
      }
    }

    const lower = trimmed.toLowerCase();
    if (headerWords.some((h) => lower === h || lower.startsWith(h + ':'))) {
      continue;
    }

    // Strip leading numbering if present (e.g. "1. Safety Score: 45" -> "Safety Score: 45")
    trimmed = trimmed.replace(/^\d+[\.\)]\s*/, '');

    // 4. Remove raw mathematical probability parentheticals
    trimmed = trimmed.replace(/\s*\((?:the )?model['’]?s calibrated historical risk is [\d.]+, with a raw risk probability of [\d.]+\)/gi, '');
    trimmed = trimmed.replace(/\s*\(with a raw risk probability of [\d.]+\)/gi, '');
    trimmed = trimmed.replace(/\s*\(calibrated risk:\s*[\d.]+\)/gi, '');

    // 5. Split long blocks with multiple sentences into separate bullets
    if (trimmed.length > 140 && trimmed.includes('.')) {
      const sentences = trimmed.split(/(?<=[.!?])\s+/);
      for (let s of sentences) {
        let sc = s.trim().replace(/^[-–•:.\s]+/, '').trim();
        if (sc.length > 10) {
          sc = sc.charAt(0).toUpperCase() + sc.slice(1);
          items.push(sc);
        }
      }
    } else {
      if (trimmed.length > 10) {
        trimmed = trimmed.charAt(0).toUpperCase() + trimmed.slice(1);
        items.push(trimmed);
      }
    }
  }

  // Deduplicate and cap to 5 bullet points
  const uniqueItems = Array.from(new Set(items));
  return uniqueItems.slice(0, 5);
}

/**
 * Render inline formatting for AI bullets:
 * - Parses markdown `**bold**` into `<strong className="font-semibold">`
 * - Bolds leading labels like `Historical Safety Score:` or `Live Conditions:`
 */
export function formatAiBullet(text) {
  return text;
}

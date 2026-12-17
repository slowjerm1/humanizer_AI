export const REFERENCE_STYLES = ['Harvard', 'APA 7', 'MLA 9', 'Chicago', 'IEEE', 'Vancouver'] as const;

export const REFERENCE_TYPES = ['Journal article', 'Book', 'Website', 'Report'] as const;

export type ReferenceStyle = (typeof REFERENCE_STYLES)[number];
export type ReferenceType = (typeof REFERENCE_TYPES)[number];

/** Build a formatted draft reference from supplied metadata. */
export function makeReference(style: string, type: string, fields: Record<string, string>): string {
  const author = fields.author.trim();
  const year = fields.year.trim() || 'n.d.';
  const title = fields.title.trim();
  const publication = fields.publication.trim();
  const doi = fields.doi.trim();
  const url = fields.url.trim();
  const access = fields.access.trim();
  if (!author || !title) return 'Enter at least an author or organisation and a title.';
  const doiUrl = doi ? `https://doi.org/${doi.replace(/^https?:\/\/(doi\.org\/)?/i, '')}` : '';
  const authorYear = `${author} (${year})`;
  let harvard = '';
  if (type === 'Book') harvard = `${authorYear}. ${title}. ${fields.edition || '1st ed.'} ${publication}.`;
  else if (type === 'Journal article') harvard = `${authorYear}. ‘${title}’, ${publication}.${doi ? ` ${doiUrl}` : ''}`;
  else if (type === 'Website') harvard = `${authorYear}. ${title}. ${publication ? `${publication}. ` : ''}${url ? `Available at: ${url}` : ''}${access ? ` (Accessed: ${access})` : ''}.`;
  else harvard = `${authorYear}. ${title}. ${publication}.${url ? ` Available at: ${url}` : ''}`;
  if (style === 'Harvard') return harvard;
  if (style === 'APA 7') return `${author}. (${year}). ${title}. ${publication}.${doi ? ` ${doiUrl}` : url ? ` ${url}` : ''}`;
  if (style === 'MLA 9') return `${author}. “${title}.” ${publication}, ${year}.${url ? ` ${url}` : ''}`;
  if (style === 'Chicago') return `${author}. “${title}.” ${publication} (${year}).${url ? ` ${url}` : ''}`;
  if (style === 'IEEE') return `[${year}] ${author}, “${title},” ${publication}.${doi ? ` doi: ${doi}` : ''}`;
  if (style === 'Vancouver') return `${author}. ${title}. ${publication}. ${year}.${doi ? ` doi:${doi}` : ''}`;
  return harvard;
}

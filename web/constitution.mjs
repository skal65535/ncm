// Keep each title with its first article so no source text is skipped.
export function passages(text) {
  return text.trim().split(/\n(?=Titre |ARTICLE )/).flatMap((block, i, blocks) => {
    if (block.startsWith('Titre ')) return [];
    const title = blocks[i - 1];
    return [{
      label: block.split('\n', 1)[0],
      text: title?.startsWith('Titre ') ? title + '\n' + block : block,
    }];
  });
}

import type { Nodes, Parent, PhrasingContent, Root, Text } from "mdast";

/**
 * Turns citation markers such as "[2]" or "[1, 3]" into sentence-level links.
 *
 * Each sentence that carries a marker is wrapped in <span class="cited" data-sources="1 3">, and
 * each marker becomes <sup class="cite-marker" data-n="1 3">. Markers that point past the list of
 * sources stay as plain text, so "[7]" in ordinary prose is left alone.
 */

const MARKER = /\[(\d{1,2}(?:\s*,\s*\d{1,2})*)\]/g;
const BOUNDARY = /([.!?])(\s+)/g;
const ENDS_SENTENCE = /[.!?]\s*$/;

type Item = { kind: "node"; node: PhrasingContent } | { kind: "marker"; ns: number[] } | { kind: "gap"; text: string };

export function parseMarker(inner: string, count: number): number[] | null {
  const ns = inner.split(",").map((part) => Number(part.trim()));
  return ns.every((n) => Number.isInteger(n) && n >= 1 && n <= count) ? ns : null;
}

function splitText(value: string, count: number): Item[] {
  const items: Item[] = [];
  let last = 0;
  let closedByMarker = false;
  for (const match of value.matchAll(MARKER)) {
    const ns = parseMarker(match[1] ?? "", count);
    if (ns === null) continue;
    const piece = value.slice(last, match.index);
    items.push(...splitSentences(piece, closedByMarker, true));
    items.push({ kind: "marker", ns });
    // "Beans need sun. [2] Water them." – the marker ends the sentence it follows.
    closedByMarker = ENDS_SENTENCE.test(piece);
    last = match.index + match[0].length;
  }
  items.push(...splitSentences(value.slice(last), closedByMarker, false));
  return items;
}

function splitSentences(piece: string, startsAfterSentence: boolean, beforeMarker: boolean): Item[] {
  const items: Item[] = [];
  let last = 0;
  const lead = startsAfterSentence ? /^\s+/.exec(piece) : null;
  if (lead) {
    items.push({ kind: "gap", text: lead[0] });
    last = lead[0].length;
  }
  for (const match of piece.matchAll(BOUNDARY)) {
    if (match.index < last) continue;
    const end = match.index + (match[1]?.length ?? 1);
    const whitespace = match[2] ?? " ";
    if (beforeMarker && end + whitespace.length === piece.length) break;
    items.push(textItem(piece.slice(last, end)));
    items.push({ kind: "gap", text: whitespace });
    last = end + whitespace.length;
  }
  if (last < piece.length) items.push(textItem(piece.slice(last)));
  return items.filter((item) => item.kind !== "node" || (item.node as Text).value !== "");
}

function textItem(value: string): Item {
  return { kind: "node", node: { type: "text", value } };
}

function markerNode(ns: number[]): PhrasingContent {
  const label = ns.join(", ");
  return {
    type: "text",
    value: label,
    data: { hName: "sup", hProperties: { className: ["cite-marker"], dataN: ns.join(" ") }, hChildren: [{ type: "text", value: label }] },
  } as unknown as PhrasingContent;
}

function sentenceNode(children: PhrasingContent[], ns: number[]): PhrasingContent {
  return {
    type: "emphasis",
    children,
    data: { hName: "span", hProperties: { className: ["cited"], dataSources: [...new Set(ns)].join(" ") } },
  };
}

export function linkSentences(children: PhrasingContent[], count: number): PhrasingContent[] {
  const items: Item[] = children.flatMap((child): Item[] =>
    child.type === "text" ? splitText(child.value, count) : [{ kind: "node", node: child }],
  );
  const out: PhrasingContent[] = [];
  let group: PhrasingContent[] = [];
  let cited: number[] = [];
  const flush = () => {
    if (cited.length > 0) out.push(sentenceNode(group, cited));
    else out.push(...group);
    group = [];
    cited = [];
  };
  for (const item of items) {
    if (item.kind === "gap") {
      flush();
      out.push({ type: "text", value: item.text });
    } else if (item.kind === "marker") {
      group.push(markerNode(item.ns));
      cited.push(...item.ns);
    } else {
      group.push(item.node);
    }
  }
  flush();
  return out;
}

const PHRASING_PARENTS = new Set(["paragraph", "heading", "tableCell"]);

/** A remark plugin: `[remarkCitations, { count }]`. */
export function remarkCitations(options: { count: number }) {
  return (tree: Root) => {
    if (options.count < 1) return;
    const walk = (node: Nodes) => {
      if (!("children" in node)) return;
      const parent = node as Parent;
      if (PHRASING_PARENTS.has(parent.type)) {
        parent.children = linkSentences(parent.children as PhrasingContent[], options.count);
        return;
      }
      for (const child of parent.children) walk(child);
    };
    walk(tree);
  };
}

/** The source numbers an answer actually cites, in order of first use. */
export function citedNumbers(text: string, count: number): number[] {
  const seen: number[] = [];
  for (const match of text.matchAll(MARKER)) {
    for (const n of parseMarker(match[1] ?? "", count) ?? []) if (!seen.includes(n)) seen.push(n);
  }
  return seen;
}

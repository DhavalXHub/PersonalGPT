import type { PhrasingContent } from "mdast";
import { describe, expect, it } from "vitest";
import { citedNumbers, linkSentences, parseMarker } from "./citations";

const text = (value: string): PhrasingContent => ({ type: "text", value });

interface Shaped {
  kind: "text" | "cited" | "marker" | "other";
  value?: string;
  sources?: string;
  parts?: Shaped[];
}

function shape(nodes: PhrasingContent[]): Shaped[] {
  return nodes.map((node): Shaped => {
    const data = node.data as { hName?: string; hProperties?: Record<string, string> } | undefined;
    if (data?.hName === "sup") return { kind: "marker", value: data.hProperties?.dataN ?? "" };
    if (data?.hName === "span" && "children" in node) {
      return { kind: "cited", sources: data.hProperties?.dataSources ?? "", parts: shape(node.children) };
    }
    if (node.type === "text") return { kind: "text", value: node.value };
    return { kind: "other" };
  });
}

describe("parseMarker", () => {
  it("accepts numbers within the source list", () => {
    expect(parseMarker("1, 3", 3)).toEqual([1, 3]);
    expect(parseMarker("4", 3)).toBeNull();
    expect(parseMarker("0", 3)).toBeNull();
  });
});

describe("linkSentences", () => {
  it("wraps only the sentence that carries the marker", () => {
    const out = shape(linkSentences([text("Mira planted beans [1]. The kettle is copper.")], 2));
    expect(out).toEqual([
      { kind: "cited", sources: "1", parts: [{ kind: "text", value: "Mira planted beans " }, { kind: "marker", value: "1" }, { kind: "text", value: "." }] },
      { kind: "text", value: " " },
      { kind: "text", value: "The kettle is copper." },
    ]);
  });

  it("keeps a marker after the full stop with its sentence", () => {
    const out = shape(linkSentences([text("Beans need sun. [2] Water them daily.")], 2));
    expect(out[0]).toMatchObject({ kind: "cited", sources: "2" });
    expect(out.at(-1)).toEqual({ kind: "text", value: "Water them daily." });
  });

  it("joins several sources and keeps inline nodes inside the sentence", () => {
    const strong: PhrasingContent = { type: "strong", children: [text("north fence")] };
    const out = shape(linkSentences([text("They grow by the "), strong, text(" [1, 2].")], 2));
    expect(out).toHaveLength(1);
    expect(out[0]).toMatchObject({ kind: "cited", sources: "1 2" });
    expect(out[0]?.parts?.[1]).toEqual({ kind: "other" });
  });

  it("leaves numbers outside the source list as text", () => {
    const out = shape(linkSentences([text("See item [7] in the list.")], 2));
    expect(out).toEqual([{ kind: "text", value: "See item [7] in the list." }]);
  });
});

describe("citedNumbers", () => {
  it("lists sources in order of first use", () => {
    expect(citedNumbers("A [2]. B [1, 2]. C [9].", 3)).toEqual([2, 1]);
  });
});

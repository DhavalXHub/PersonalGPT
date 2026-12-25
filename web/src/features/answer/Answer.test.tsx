import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it } from "vitest";
import type { Source } from "../../api/types";
import { Answer } from "./Answer";

function html(text: string, sources: Source[] = []): string {
  return renderToStaticMarkup(<Answer text={text} sources={sources} onOpenSource={() => undefined} />);
}

const SOURCE: Source = {
  n: 1,
  chunk_id: 7,
  path: "C:/demo/allotment.md",
  label: "allotment.md",
  page: 2,
  heading: "Water",
  text: "The troughs close in November.",
};

describe("answers are text, never live markup (section 13)", () => {
  it("drops raw HTML written by the model", () => {
    const out = html('Hello <script>alert(1)</script><img src="x" onerror="alert(2)"><iframe src="/"></iframe> there');
    expect(out).not.toMatch(/<script|<iframe|onerror|<img/i);
    expect(out).toContain("Hello");
  });

  it("shows a link's target as text instead of a link", () => {
    const out = html("See [the notes](http://attacker.test/?q=secret) and <http://plain.test>.");
    expect(out).not.toContain("<a");
    expect(out).toContain("the notes");
    expect(out).toContain("(http://attacker.test/?q=secret)");
    expect(out).toContain("http://plain.test");
  });

  it("shows an image as text, so nothing is fetched", () => {
    const out = html("![chart](http://attacker.test/pixel.png?q=secret)");
    expect(out).not.toContain("<img");
    expect(out).toContain("[image: chart (http://attacker.test/pixel.png?q=secret)]");
  });

  it("keeps a javascript: link from becoming anything clickable", () => {
    const out = html("[click](javascript:alert(1))");
    expect(out).not.toContain("<a");
    expect(out).not.toContain("href");
  });
});

describe("an answer that cites nothing still shows what it was given", () => {
  it("lists the passages under an uncited answer", () => {
    const out = html("The troughs close late in the year.", [SOURCE]);
    expect(out).toContain("This answer cites no passage");
    expect(out).toContain("allotment.md");
    expect(out).toContain("page 2");
  });

  it("lists only the cited passages, for widths where the margin is hidden", () => {
    const other: Source = { ...SOURCE, n: 2, chunk_id: 8, label: "minutes.docx" };
    const out = html("The troughs close in November [1].", [SOURCE, other]);
    expect(out).not.toContain("This answer cites no passage");
    expect(out).toContain("answer-inline-sources");
    expect(out.split("answer-inline-sources")[1]).toContain("allotment.md");
    expect(out.split("answer-inline-sources")[1]).not.toContain("minutes.docx");
  });

  it("adds nothing when there were no passages", () => {
    expect(html("Hello.")).not.toContain("This answer cites no passage");
  });
});

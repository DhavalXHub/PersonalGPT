import { expect, test } from "@playwright/test";
import { expectAccessible, useTheme, watchErrors, watchNetwork } from "./helpers";

// Forge studio over the e2e server's two invented runs (made-up curves and a tiny untrained model).
// Nothing here starts training: the start dialog is opened and cancelled.

test("training view: numbers, curves and a table view", async ({ page }) => {
  const outside = watchNetwork(page);
  const errors = watchErrors(page);
  await page.goto("/#/forge");
  await expect(page.getByRole("heading", { name: "Forge studio" })).toBeVisible();
  const runs = page.getByRole("complementary", { name: "Runs" });
  await expect(runs.getByText("demo-small")).toBeVisible();
  await runs.getByRole("button", { name: /demo-small/ }).click();
  await expect(page.getByRole("heading", { name: "demo-small" })).toBeVisible();
  await expect(page.getByText("1200 of 1200")).toBeVisible();
  await expect(page.getByText("Invented curves for browser tests, not a real run.")).toBeVisible();
  for (const title of ["Training loss", "Validation bits per byte", "Speed", "GPU temperature"]) {
    await expect(page.getByRole("img", { name: title, exact: true })).toBeVisible();
  }
  // Every chart is drawn at its card's width from the first frame, never past the card's edge.
  for (const width of [1440, 900]) {
    await page.setViewportSize({ width, height: 900 });
    const overflow = () =>
      page.locator("figure.viz svg").evaluateAll((svgs) =>
        Math.max(...svgs.map((svg) => Number(svg.getAttribute("width")) - (svg.parentElement?.clientWidth ?? 0))),
      );
    await expect.poll(overflow).toBeLessThanOrEqual(1);
  }
  // A finished run cannot be resumed, and nothing is training it, so Stop is off too.
  await expect(page.getByRole("button", { name: "Resume" })).toBeDisabled();
  await expect(page.getByRole("button", { name: "Stop" })).toBeDisabled();

  const bpb = page.getByRole("figure").filter({ hasText: "Validation bits per byte" });
  await bpb.getByRole("button", { name: "Show table" }).click();
  await expect(bpb.getByRole("table")).toBeVisible();
  await expect(bpb.getByRole("row")).toHaveCount(13); // header and validations at steps 100 to 1200
  await expectAccessible(page);

  await useTheme(page, "dark");
  await expectAccessible(page);
  expect(outside).toEqual([]);
  expect(errors).toEqual([]);
});

test("compare two runs on the same axes and read them with the keyboard", async ({ page }) => {
  await page.goto("/#/forge");
  await page.getByRole("checkbox", { name: "Compare demo-small" }).check();
  await page.getByRole("checkbox", { name: "Compare demo-wide" }).check();
  await page.getByRole("tab", { name: "Compare runs" }).click();
  const chart = page.getByRole("figure").filter({ hasText: "Validation bits per byte (lower is better)" });
  await expect(chart.getByRole("list", { name: "Legend" }).getByRole("listitem")).toHaveText(["demo-small", "demo-wide"]);
  await chart.getByRole("img").focus();
  await page.keyboard.press("ArrowLeft"); // the first press shows the last step (1200)
  await page.keyboard.press("ArrowLeft");
  const tip = chart.getByRole("status");
  await expect(tip).toContainText("Step 1100");
  await expect(tip).toContainText("demo-small");
  // demo-wide stopped at step 800, so it has no value at 1100 and shows the nearest one it has.
  await expect(tip).toContainText("demo-wide");
  await expectAccessible(page);
});

test("look inside a saved model", async ({ page }) => {
  const errors = watchErrors(page);
  await page.goto("/#/forge");
  await page.getByRole("complementary", { name: "Runs" }).getByRole("button", { name: /demo-wide/ }).click();
  await page.getByRole("tab", { name: "Inside the model" }).click();
  await page.getByLabel("Text to look at").fill("Mira planted beans");
  await page.getByRole("button", { name: "Look inside" }).click();
  const attention = page.getByRole("table", { name: "Attention weights, layer 1, head 1" });
  await expect(attention).toBeVisible();
  await page.getByRole("combobox", { name: "Layer" }).selectOption("2");
  await page.getByRole("combobox", { name: "Head" }).selectOption("3");
  await expect(page.getByRole("table", { name: "Attention weights, layer 2, head 3" })).toBeVisible();
  await expect(page.getByRole("rowheader", { name: "embeddings" })).toBeVisible();
  await expect(page.getByRole("rowheader", { name: "layer 2" })).toBeVisible();
  await expectAccessible(page);
  expect(errors).toEqual([]);
});

test("the start dialog lists configs and starts nothing until asked", async ({ page }) => {
  await page.goto("/#/forge");
  await page.getByRole("button", { name: "Start", exact: true }).click();
  const dialog = page.getByRole("dialog", { name: "Start a training run" });
  const select = dialog.getByLabel("Config");
  await expect(select.getByRole("option", { name: /demo-small/ })).toBeDisabled(); // finished
  await expect(select).toHaveValue("forge/configs/demo/demo-wide.json");
  await expectAccessible(page);
  await dialog.getByRole("button", { name: "Cancel" }).click();
  await expect(dialog).toBeHidden();
});

test("the studio's views follow the tabs pattern from the keyboard", async ({ page }) => {
  // Round 4 review, finding 15: the tabs had no arrow keys and no link to their panel.
  await page.goto("/#/forge");
  const training = page.getByRole("tab", { name: "Training" });
  await training.focus();
  await page.keyboard.press("ArrowRight");
  const compare = page.getByRole("tab", { name: "Compare runs" });
  await expect(compare).toBeFocused();
  await expect(compare).toHaveAttribute("aria-selected", "true");
  await expect(page.getByRole("tabpanel", { name: "Compare runs" })).toBeVisible();
  await page.keyboard.press("ArrowLeft");
  await expect(training).toBeFocused();
  await page.keyboard.press("End");
  await expect(page.getByRole("tab", { name: "Side by side" })).toBeFocused();
  await page.keyboard.press("Home");
  await expect(training).toHaveAttribute("aria-selected", "true");
  for (const box of await page.getByRole("checkbox", { name: /^Compare / }).all()) {
    const size = await box.locator("xpath=..").boundingBox();
    expect(Math.min(size?.width ?? 0, size?.height ?? 0)).toBeGreaterThanOrEqual(44);
  }
  // Every button on the screen, the charts' table toggles included (round 5, row 5.7: they were 26 px).
  await page.getByRole("tab", { name: "Training" }).click();
  const buttons = await page.getByRole("main").getByRole("button").all();
  expect(buttons.length).toBeGreaterThan(0);
  for (const button of buttons) {
    if (!(await button.isVisible())) continue;
    const size = await button.boundingBox();
    const name = (await button.getAttribute("aria-label")) ?? (await button.innerText());
    expect(size?.height ?? 0, name).toBeGreaterThanOrEqual(44);
  }
});

test("the studio's tabs stay on one line on a 768 px screen", async ({ page }) => {
  // Round 5's screen critique: "Inside the model" and "Side by side" wrapped onto three lines.
  await page.setViewportSize({ width: 768, height: 900 });
  await page.goto("/#/forge");
  const tabs = page.getByRole("tab");
  await expect(tabs).toHaveCount(4);
  for (const tab of await tabs.all()) {
    const size = await tab.boundingBox();
    expect(size?.height ?? 0, await tab.innerText()).toBeLessThanOrEqual(48);
  }
  await page.getByRole("tab", { name: "Training" }).focus();
  await page.keyboard.press("End");
  await expect(page.getByRole("tab", { name: "Side by side" })).toBeInViewport();
});

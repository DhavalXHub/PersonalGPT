import { expect, test } from "@playwright/test";
import { expectAccessible, watchErrors, watchNetwork } from "./helpers";

// Export everything, delete everything, and restore it, on the Privacy page. The restore puts back what
// the other specs rely on, so the order of spec files does not matter.
test.describe.configure({ mode: "serial" });

test("export, delete everything and restore on the Privacy page", async ({ page }, testInfo) => {
  const outside = watchNetwork(page);
  const errors = watchErrors(page);
  await page.goto("/");
  const conversations = page.getByRole("navigation", { name: "Conversations" });
  await expect(conversations.getByText("Seed order for spring").first()).toBeVisible();

  await page.goto("/#/privacy");
  const download = page.waitForEvent("download");
  await page.getByRole("link", { name: "Export everything" }).click();
  const file = await download;
  expect(file.suggestedFilename()).toMatch(/^personalgpt-export-\d{4}-\d{2}-\d{2}\.zip$/);
  const archive = testInfo.outputPath("export.zip");
  await file.saveAs(archive);

  await page.getByRole("button", { name: "Delete everything" }).click();
  const dialog = page.getByRole("dialog", { name: "Delete everything?" });
  const confirm = dialog.getByRole("button", { name: "Delete everything" });
  await expect(confirm).toBeDisabled();
  await expectAccessible(page);
  await dialog.getByLabel("Type “delete everything” to confirm").fill("delete everything");
  await confirm.click();
  await expect(page.getByText(/Deleted \d+ conversations/)).toBeVisible();
  await page.waitForLoadState("load");
  await page.goto("/");
  await expect(conversations.getByText("Seed order for spring")).toHaveCount(0);

  await page.goto("/#/privacy");
  await page.getByLabel("Export file to restore").setInputFiles(archive);
  await page.getByRole("dialog", { name: "Restore from this export?" }).getByRole("button", { name: "Replace and restore" }).click();
  await expect(page.getByText(/Restored \d+ conversations/)).toBeVisible();
  await page.goto("/");
  await expect(conversations.getByText("Seed order for spring").first()).toBeVisible();

  expect(outside).toEqual([]);
  expect(errors).toEqual([]);
});

test("the Privacy page shows where data lives, what is kept and the measured network status", async ({ page }) => {
  const outside = watchNetwork(page);
  await page.goto("/");
  await page.getByRole("navigation", { name: "Main" }).getByRole("link", { name: "Privacy" }).click();
  await expect(page.getByRole("heading", { name: "Privacy", level: 1 })).toBeVisible();
  await expect(page.getByText(/Connection guard on: the app and its file reader refuse every connection their own code opens to another computer\. \d+ connections? (was|were) refused/)).toBeVisible();
  await expect(page.getByText("No offline check has run on this computer yet")).toBeVisible();
  await expect(page.getByText(/Remembered: \d+ memor/)).toBeVisible();
  const where = page.getByRole("region", { name: "Where it lives" });
  await expect(where.getByText(/personalgpt\.db$/)).toBeVisible();
  await expect(page.getByRole("link", { name: "Export everything" })).toBeVisible();
  await expect(page.getByRole("heading", { name: "Resources", level: 2 })).toBeVisible();
  await expectAccessible(page);
  expect(outside).toEqual([]);
});

test("the Evaluation page shows each result with its date, and the command for what has not run", async ({ page }) => {
  await page.goto("/#/evaluation");
  await expect(page.getByRole("heading", { name: "Evaluation", level: 1 })).toBeVisible();
  const ui = page.getByRole("region", { name: "Interface speed and accessibility" });
  await expect(ui.getByText(/^Results from /)).toBeVisible();
  await expect(ui.getByRole("table")).toBeVisible();
  await expect(ui.getByRole("cell", { name: "1000 ms" })).toBeVisible();
  const memory = page.getByRole("region", { name: "Memory", exact: true });
  await expect(memory.getByText(/^Not run yet\. Command:/)).toBeVisible();
  await expect(memory.getByText(/^Results from /)).toHaveCount(0);
  await memory.getByText("The commands that produce it").click();
  await expect(memory.getByRole("listitem").filter({ hasText: "python -m evals.memory_eval --model qwen3.5-4b" })).toBeVisible();
  await expect(memory.getByRole("listitem").filter({ hasText: "python -m evals.memory_match" })).toBeVisible();
  await expectAccessible(page);
});

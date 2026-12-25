import { expect, test } from "@playwright/test";
import { expectAccessible, watchErrors, watchNetwork } from "./helpers";

// Export everything, delete everything, and restore it, through Settings. The restore puts back what
// the other specs rely on, so the order of spec files does not matter.
test.describe.configure({ mode: "serial" });

test("export, delete everything and restore through Settings", async ({ page }, testInfo) => {
  const outside = watchNetwork(page);
  const errors = watchErrors(page);
  await page.goto("/");
  const conversations = page.getByRole("navigation", { name: "Conversations" });
  await expect(conversations.getByText("Seed order for spring").first()).toBeVisible();

  await page.goto("/#/settings");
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

  await page.goto("/#/settings");
  await page.getByLabel("Export file to restore").setInputFiles(archive);
  await page.getByRole("dialog", { name: "Restore from this export?" }).getByRole("button", { name: "Replace and restore" }).click();
  await expect(page.getByText(/Restored \d+ conversations/)).toBeVisible();
  await page.goto("/");
  await expect(conversations.getByText("Seed order for spring").first()).toBeVisible();

  expect(outside).toEqual([]);
  expect(errors).toEqual([]);
});

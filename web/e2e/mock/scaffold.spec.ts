import { expect, test } from "@playwright/test";

test("the scaffold page shows the product name and the fictional clinic line", async ({ page }) => {
  await page.goto("/");
  await expect(page).toHaveTitle(/Duplex/);
  await expect(page.getByRole("heading", { name: "Duplex" })).toBeVisible();
  await expect(page.getByText("Harbourview Physio (fictional demo clinic)")).toBeVisible();
});

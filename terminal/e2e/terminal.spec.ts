import { expect, test, type Page } from "@playwright/test";

async function openDemo(page: Page) {
  const registration = await (await page.request.get("/api/runs")).json();
  await page.goto("/");
  const selector = page.getByRole("combobox", { name: "Data mode" });
  if (registration.default_run === "historical") {
    await expect(selector).toHaveValue("historical");
    await selector.selectOption("demo");
  }
  await expect(page.getByText("Replay connected")).toBeVisible({ timeout: 30_000 });
}

test("plays, seeks, switches policy, and audits actual replay packets", async ({ page }) => {
  const errors: string[] = [];
  page.on("pageerror", error => errors.push(error.message));
  await openDemo(page);
  await expect(page.getByRole("button", { name: /expert decision inputs/ })).toHaveCount(5);
  await expect(page.getByTestId("market-chart").locator("canvas")).toBeVisible();
  const timeline = page.getByRole("slider", {name: "Replay timeline"});
  const initial = Number(await timeline.inputValue());
  await page.getByRole("button", {name: "Step forward"}).click();
  await expect.poll(async () => Number(await timeline.inputValue())).toBeGreaterThan(initial);
  const stepped = Number(await timeline.inputValue());
  await page.getByRole("button", {name: "Play replay"}).click();
  await expect.poll(async () => Number(await timeline.inputValue())).toBeGreaterThan(stepped);
  await page.getByRole("button", {name: "Pause replay"}).click();
  await page.getByRole("button", {name: "Restart replay"}).click();
  await expect.poll(async () => Number(await timeline.inputValue())).toBeLessThan(initial);
  await page.getByRole("button", {name: "Switch", exact: true}).click();
  await page.getByRole("button", {name: "Inspect math"}).click();
  const audit = page.getByRole("dialog");
  await expect(audit.getByText("Recent MAE")).toBeVisible();
  await audit.getByRole("button", {name:"Close event details"}).click();
  await page.getByRole("combobox", {name:"Forecast policy"}).selectOption("B13");
  await expect(page.getByText("Largest mixture weight")).toBeVisible();
  await expect(page.getByText("Replay connected")).toBeVisible();
  await page.getByRole("combobox", {name:"Battery configuration"}).selectOption("1h");
  await expect(page.getByText("Replay connected")).toBeVisible();
  await expect(page.getByText("1 MWh · delivered physical state")).toBeVisible();
  await page.getByRole("button", {name:"Strategy race", exact:true}).click();
  await page.getByRole("button", {name:"Trade", exact:true}).click();
  await expect(page.getByRole("cell", { name: "Static XGBoost" })).toBeVisible();
  expect(errors).toEqual([]);
});

test("supports a bounded replay, retrospective cases and research exports on tablet", async ({ page }) => {
  await page.setViewportSize({width: 860, height: 900});
  await page.emulateMedia({ reducedMotion: "reduce" });
  await openDemo(page);
  await page.getByRole("button", { name:"Set range" }).click();
  await page.getByLabel("Range start UTC").fill("2025-11-19T06:00");
  await page.getByLabel("Range end UTC").fill("2025-11-19T06:01");
  await page.getByRole("button", { name:"Apply range" }).click();
  const timeline = page.getByRole("slider", {name: "Replay timeline"});
  const end = Date.parse("2025-11-19T06:01:00Z");
  await expect(timeline).toHaveAttribute("max", String(end));
  await page.getByRole("button", {name: "Play replay"}).click();
  await expect.poll(async () => Number(await timeline.inputValue())).toBe(end);
  await expect(page.getByRole("button", {name: "Play replay"})).toBeVisible();
  await page.getByRole("button", { name:"Case studies", exact:true }).click();
  await expect(page.getByRole("heading", { name:"Static outperforms" })).toBeVisible();
  await expect(page.getByRole("heading", { name:"Rapid wind forecast change" })).toBeVisible();
  await page.getByRole("button", { name:/Model handover/ }).click();
  await expect(page.getByRole("status")).toContainText("→");
  await expect(page.getByRole("button", {name: "Pause replay"})).toBeVisible();
  await page.getByRole("button", {name: "Pause replay"}).click();
  await page.getByRole("button", { name:"Research", exact:true }).click();
  await expect(page.getByRole("link", { name:"Export CSV" })).toBeVisible();
  const download = page.waitForEvent("download");
  await page.getByRole("button", {name:"Export SVG"}).click();
  expect((await download).suggestedFilename()).toBe("gridpulse-demonstration-evaluation.svg");
  expect(await page.evaluate(() => document.documentElement.scrollWidth)).toBeLessThanOrEqual(860);
});

test("registered historical run exposes delayed ID-AEP in Gridpulse", async ({ page }) => {
  const registration = await (await page.request.get("/api/runs")).json();
  test.skip(registration.default_run !== "historical", "Requires local empirical artifacts");
  await page.goto("/");
  await expect(page.getByRole("combobox", { name: "Data mode" })).toHaveValue("historical");
  await expect(page.getByText("Replay connected")).toBeVisible({ timeout: 35_000 });
  await expect(page.getByText("Observed ID-AEP").first()).toBeVisible();
  await expect(page.getByText("ID-AEP release rule", { exact: false })).toBeVisible();
  await expect(page.getByText(/no timestamped bids/).first()).toBeVisible();
  await expect(page.getByTestId("market-chart").locator("canvas")).toBeVisible();
  await page.getByRole("button", { name:"Wind expert decision inputs" }).click();
  await expect(page.getByRole("dialog").getByText("Recent MAE")).toBeVisible();
});

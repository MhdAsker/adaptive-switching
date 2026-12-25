import { mkdir } from "node:fs/promises";
import { resolve } from "node:path";
import { expect, test } from "@playwright/test";

test("Research Lab displays the empirical study and routes to historical replay", async ({page})=>{
  const study = await (await page.request.get("/api/lab")).json();
  test.skip(!study.available, "Phase 7 aggregate reports are required");
  await page.setViewportSize({width:1560,height:1040});
  await page.emulateMedia({reducedMotion:"reduce"});
  await page.goto("/");
  await page.getByRole("button",{name:"Research Lab",exact:true}).click();
  await expect(page.getByRole("heading",{name:"Forecast leaderboard"})).toBeVisible();
  await expect(page.getByRole("cell",{name:"Eligible day-ahead price",exact:true})).toBeVisible();
  const capture = process.env.MOE_CAPTURE_PHASE7 === "1";
  const folder = resolve("../docs/screenshots");
  const charts = page.getByRole("img",{name:"Interactive time-series chart"});
  if(capture) {
    await mkdir(folder,{recursive:true});
    await expect(charts).toHaveCount(2);
    await page.screenshot({path:resolve(folder,"phase7-performance.png")});
  }
  await page.getByRole("button",{name:"Failure analysis",exact:true}).click();
  await expect(page.getByRole("heading",{name:"Forecast calibration"})).toBeVisible();
  await expect(page.getByRole("cell",{name:"day_ahead_price_eur_mwh",exact:true})).toBeVisible();
  await expect(charts).toHaveCount(4);
  if(capture) await page.screenshot({path:resolve(folder,"phase7-failures.png")});
  await page.getByRole("button",{name:"Expert arena",exact:true}).click();
  if (study.local_replay) {
    await expect(page.getByText("Modeled outcome release",{exact:false})).toBeVisible();
    await expect(page.getByRole("heading",{name:"Weights leading up to issuance"})).toBeVisible();
    await expect(page.getByText("Retrospective Phase 6 hard decision",{exact:false})).toHaveCount(0);
    await page.getByLabel("Show retrospective Phase 6 decision outcome").check();
    await expect(page.getByText("Retrospective Phase 6 hard decision",{exact:false})).toBeVisible();
  }
  await page.getByRole("button",{name:"Before / after",exact:true}).click();
  await expect(page.getByRole("heading",{name:"Paired inference"})).toBeVisible();
  await expect(page.getByRole("combobox",{name:"Benchmark"})).toHaveValue("phase6");
  await expect(charts).toHaveCount(2);
  await expect(page.getByRole("cell",{name:"Validation-selected architecture",exact:true})).toBeVisible();
  if(capture) await page.screenshot({path:resolve(folder,"phase7-before-after.png")});
  await page.getByRole("button",{name:"Economic research",exact:true}).click();
  await expect(page.getByRole("heading",{name:"Executable BESS profitability is unmeasured"})).toBeVisible();
  await page.getByRole("button",{name:"Historical replay",exact:true}).click();
  await page.getByRole("button",{name:"Open historical replay"}).click();
  await expect(page.getByRole("heading",{name:"Trading command center"})).toBeVisible();
  if (study.local_replay) {
    await expect(page.getByLabel("Jump to next market event")).toBeVisible({timeout:30_000});
  }
});

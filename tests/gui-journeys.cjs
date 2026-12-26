'use strict';
// node --test tests/gui-journeys.cjs (requires Playwright and Python with [gui]).
// Set PYTHON to the wheel's interpreter, or JUNCTIONRL_GUI_SOURCE=1 for src/.
// Use Edge on Windows and Playwright Chromium elsewhere.
const test = require('node:test');
const assert = require('node:assert/strict');
const { expect: baseExpect } = require('playwright/test');
const { startWorkbench, field, navigate, reviewButton, help, assertReflow } = require('./guiHarness.cjs');

const expect = baseExpect.configure({ timeout: 6000 });
const limit = { timeout: 45000 };

test('compatibility: the direct Designer route exposes demo values and effective defaults', limit, async t => {
  const { page, url, assertNoExecution } = await startWorkbench(t);
  await page.goto(url + '#designer');
  await expect(page.getByRole('textbox', { name: 'Draft name' })).toBeEditable();
  await page.getByRole('navigation', { name: 'Designer sections' }).getByRole('button', { name: /Controller/ }).click();
  await page.locator('.vj-advanced summary').click();
  const steps = field(page, 'algorithm.parameters.n_steps');
  const batch = field(page, 'algorithm.parameters.batch_size');
  await expect(steps).toHaveValue('6');
  await expect(batch).toHaveValue('6');
  await expect(page.locator('[data-default-for="n_steps"]')).toContainText(/128.*This draft uses 6/);
  await steps.fill('');
  await expect(steps).toHaveAttribute('placeholder', '128');
  await expect(page.locator('[data-default-for="n_steps"]')).not.toContainText('This draft uses');
  await assertNoExecution();
});

test('journey: research presets and portable definitions open independent drafts', limit, async t => {
  const { page, url, assertNoExecution } = await startWorkbench(t);
  await page.goto(url + '#designer/new-research');
  const name = page.getByRole('textbox', { name: 'Draft name' });
  await expect(name).toHaveValue('Research example');
  await expect(field(page, 'environment.duration_s')).toHaveValue('900');
  const researchUrl = page.url();
  assert.match(new URL(researchUrl).hash, /^#designer\/[a-f0-9-]{36}$/);
  await page.reload();
  // A full reload reopens the catalogue and draft library from the local server.
  await expect(name).toHaveValue('Research example', { timeout: 12000 });
  await expect(page).toHaveURL(researchUrl);

  await reviewButton(page).click();
  const [definition] = await Promise.all([
    page.waitForEvent('download'),
    page.getByRole('button', { name: 'Export definition', exact: true }).click(),
  ]);
  await page.goto(url + '#review/import');
  await expect(page.getByRole('heading', { name: 'Import a study definition' })).toBeFocused();
  await expect(name).toHaveCount(0);
  const checkFile = page.getByRole('button', { name: 'Check definition file' });
  const openDraft = page.getByRole('button', { name: 'Open as new draft' });
  await expect(openDraft).toBeHidden();

  const [invalidFile] = await Promise.all([page.waitForEvent('filechooser'), checkFile.click()]);
  await invalidFile.setFiles({ name: 'broken.json', mimeType: 'application/json', buffer: Buffer.from('{') });
  await expect(page.locator('#definitionStatus')).toContainText('This file is not valid JSON');
  await expect(openDraft).toBeHidden();

  const [validFile] = await Promise.all([page.waitForEvent('filechooser'), checkFile.click()]);
  await validFile.setFiles(await definition.path());
  await expect(openDraft).toBeVisible();
  await expect(page).toHaveURL(/#review\/import$/);
  await expect(name).toHaveCount(0);
  await openDraft.click();
  await expect(name).toHaveValue(/^Imported /);
  await expect(page).not.toHaveURL(researchUrl);
  await expect(field(page, 'training.policy_seeds')).toHaveValue('41, 42, 43');
  await assertNoExecution();
});

test('journey: create, correct, save, reopen and confirm a named study', limit, async t => {
  const fixture = await startWorkbench(t);
  const { context, page, url, prepares, submissions, assertNoExecution } = fixture;
  await page.goto(url);
  await expect(page.getByRole('heading', { level: 1, name: /^Home$/ })).toBeVisible();
  const demo = page.locator('[data-new-study="demo"]');
  await expect(demo).toHaveAccessibleName(/demonstration|demo/i);
  await demo.press('Enter');
  await expect(page.getByRole('heading', { name: 'Experiment Designer', exact: true })).toBeVisible();
  const name = page.getByRole('textbox', { name: 'Draft name' });
  await expect(name).toHaveValue('Demonstration');
  await expect(field(page, 'environment.decision_s')).toHaveValue('9');
  const originalUrl = page.url();
  assert.match(new URL(originalUrl).hash, /^#designer\/[a-f0-9-]{36}$/);
  const studyName = 'Morning demand interval check';
  await name.fill(studyName);
  const studyTab = page.getByRole('navigation', { name: 'Designer sections' }).getByRole('button', { name: /Study/ });
  await studyTab.click();
  const alternative = field(page, 'comparison.values');
  await alternative.fill('6');
  const invalidSplit = field(page, 'validation.traffic_seeds');
  await expect(invalidSplit).toHaveValue('23');
  await invalidSplit.fill('101');
  await expect(invalidSplit).toHaveAttribute('aria-invalid', 'true');
  await expect(invalidSplit).toHaveAccessibleDescription(/101.*training/i);
  const issue = page.locator('#d-validation').getByRole('button', { name: /101.*training/i });
  await expect(issue).toBeVisible();
  await page.getByRole('button', { name: /Review study/ }).press('Enter');
  await expect(page.locator('#d-validation')).toBeFocused();
  await expect(page).toHaveURL(originalUrl);
  await issue.press('Enter');
  await expect(invalidSplit).toBeFocused();
  await invalidSplit.fill('23');
  await expect(invalidSplit).not.toHaveAttribute('aria-invalid', 'true');
  await expect(issue).toHaveCount(0);
  const matrix = page.locator('#matrix');
  await expect(matrix).toContainText('Discount half-life');
  await expect(matrix).toContainText('Reference interval');
  await expect(matrix.getByRole('row').filter({ hasText: /Baseline/ }).getByRole('cell').nth(2)).toHaveText('12');
  await expect(matrix.getByRole('row').filter({ hasText: /Variant 1/ }).getByRole('cell').nth(2)).toHaveText('18');
  const save = page.getByRole('button', { name: 'Save draft', exact: true });
  await save.press('Enter');
  await expect(save).toBeDisabled();
  await expect(page.getByRole('status').filter({ hasText: /Saved locally/i })).toBeVisible();
  await assertNoExecution();

  // A new tab discards sessionStorage and proves the draft reopened from disk.
  await page.close();
  const reopened = await context.newPage();
  reopened.setDefaultTimeout(6000);
  await reopened.goto(url);
  await reopened.locator('[data-new-study="demo"]').press('Enter');
  await expect(reopened.getByRole('textbox', { name: 'Draft name' })).toHaveValue('Demonstration');
  await expect(reopened).not.toHaveURL(originalUrl);
  await navigate(reopened, 'Studies').click();
  const card = reopened.getByRole('article').filter({ hasText: studyName });
  await card.getByRole('button', { name: 'Edit draft', exact: true }).click();
  await expect(reopened).toHaveURL(originalUrl);
  await expect(reopened.getByRole('textbox', { name: 'Draft name' })).toHaveValue(studyName);
  await reviewButton(reopened).click();
  await expect(reopened.getByRole('heading', { name: 'Study review', exact: true })).toBeVisible();
  await expect(reopened.getByText('1,296 s', { exact: true }).first()).toBeVisible();
  const run = reopened.getByRole('button', { name: /^Run locally/ });
  await expect(run).toBeEnabled();
  assert.equal(prepares.length, 0);
  assert.equal(submissions.length, 0);

  const dialog = reopened.getByRole('dialog', { name: 'Run this study locally?' });
  const confirm = dialog.getByRole('button', { name: 'Confirm and run', exact: true });
  await run.press('Enter');
  await expect(confirm).toBeEnabled();
  await expect(dialog.getByText(studyName, { exact: true })).toBeVisible();
  const yaml = dialog.getByText(/YAML$/);
  await expect(yaml).toHaveCount(2);
  await yaml.first().click();
  await expect(dialog.locator('pre').first()).toContainText(/decision_s: 9/);
  await yaml.last().click();
  await expect(dialog.locator('pre').last()).toContainText(/decision_s: 6/);
  const prepared = prepares[0];
  assert.deepEqual(prepared.definition.variants.map(({ config }) => config.environment.decision_s), [9, 6]);
  for (const { config } of prepared.definition.variants) {
    assert.deepEqual(config.training.policy_seeds, [11]);
    assert.deepEqual(config.training.traffic_seeds, [101, 102, 103, 104, 105, 106]);
    assert.deepEqual(config.validation.traffic_seeds, [23]);
    assert.deepEqual(config.evaluation.traffic_seeds, [24, 25]);
  }
  assert.equal(submissions.length, 0);
  await reopened.keyboard.press('Escape');
  await expect(dialog).toBeHidden();
  await expect(run).toBeFocused();

  const [secondApproval] = await Promise.all([
    reopened.waitForResponse(response => new URL(response.url()).pathname === '/prepare' && response.ok()),
    run.press('Enter'),
  ]);
  await expect(confirm).toBeEnabled();
  fixture.allowSimulatedSubmitFailure();
  await confirm.press('Enter');
  await expect(dialog.getByRole('alert')).toContainText(/Confirmation expired.*Review the study again/i);
  assert.equal(prepares.length, 2);
  assert.equal(submissions.length, 1);
  assert.equal(submissions[0].jobId, (await secondApproval.json()).jobId);
  assert.equal(submissions[0].definition.definitionId, prepared.definition.definitionId);
  assert.equal(submissions[0].workers, prepared.workers);
  await assertNoExecution();
});

test('journey: narrow layout supports keyboard navigation, help and missing draft recovery', limit, async t => {
  const { page, url, assertNoExecution } = await startWorkbench(t);
  await page.setViewportSize({ width: 390, height: 840 });
  await page.goto(url);
  await expect(page.getByRole('heading', { level: 1, name: 'Home' })).toBeVisible();
  await page.keyboard.press('Tab');
  const skip = page.getByRole('link', { name: 'Skip to content' });
  await expect(skip).toBeFocused();
  await page.keyboard.press('Enter');
  await expect(page.locator('#view')).toBeFocused();
  const toggle = page.getByRole('button', { name: /Toggle navigation/ });
  await toggle.press('Enter');
  await expect(toggle).toHaveAttribute('aria-expanded', 'true');
  await expect(navigate(page, 'Home')).toBeFocused();
  await page.keyboard.press('Escape');
  await expect(toggle).toHaveAttribute('aria-expanded', 'false');
  await expect(toggle).toBeFocused();
  await assertReflow(page);

  await page.locator('[data-new-study="demo"]').press('Enter');
  await expect(page.getByRole('heading', { name: 'Experiment Designer', exact: true })).toBeVisible();
  const durationHelp = help(page, /simulation runs before one episode ends/i);
  await durationHelp.scrollIntoViewIfNeeded();
  await durationHelp.focus();
  await expect(durationHelp).toBeFocused();
  const tooltip = page.getByRole('tooltip');
  await expect(tooltip).toContainText(/simulation runs before one episode ends/i);
  await page.keyboard.press('Escape');
  await expect(tooltip).toBeHidden();
  await durationHelp.press('Enter');
  await expect(tooltip).toBeVisible();
  const bounds = await tooltip.boundingBox();
  assert.ok(bounds && bounds.x >= 0 && bounds.x + bounds.width <= 391, JSON.stringify(bounds));
  await page.keyboard.press('Escape');
  await assertReflow(page);

  const invalid = new URL(page.url());
  invalid.hash = '#designer/00000000-0000-4000-8000-000000000000';
  await page.goto(invalid.href);
  await expect(page.getByRole('heading', { name: 'Draft unavailable', exact: true })).toBeVisible();
  await expect(page.getByRole('textbox', { name: 'Draft name' })).toHaveCount(0);
  await expect(page).toHaveURL(invalid.href);
  await assertNoExecution();
});

test('results retain job and held-out draw across Back and reload', limit, async t => {
  const { page, url, assertNoExecution } = await startWorkbench(t);
  const jobId = 'a'.repeat(32);
  const sample = loss => ({
    vehicle_time_loss_s: loss, mean_queue_vehicles: 2, scheduled: 20, inserted: 18, arrived: 16,
    routes_sha256: 'b'.repeat(64), teleports: 0, colliding_vehicles: 0,
  });
  const final = [24, 25].map(seed => ({
    traffic_seed: seed, ...sample(seed * 10), baselines: { fixed: sample(300), queue: sample(200) },
  }));
  await page.route(url + 'results', route => {
    assert.deepEqual(route.request().postDataJSON(), { jobId });
    return route.fulfill({ json: { indices: [0], total: 1, available: 1 } });
  });
  for (const path of ['catalog/0', 'data/0']) {
    await page.route(url + path, async route => {
      const response = await route.fetch();
      const base = await response.json();
      await route.fulfill({ json: { ...base, template: false, final, errors: [] } });
    });
  }
  await page.goto(url + '?job=' + jobId + '#library');
  await expect(page.locator('#toolbar h1')).toBeFocused();
  await page.locator('[data-open]').press('Enter');
  const draw = page.locator('#draw');
  await draw.selectOption('24');
  await expect(page.locator('.result-service-scroll').first()).toContainText('240.00');
  await page.locator('#inspect').click();
  await page.goBack();
  await expect(draw).toHaveValue('24');
  await draw.selectOption('25');
  await page.reload();
  await expect(draw).toHaveValue('25');
  assert.equal(new URL(page.url()).searchParams.get('job'), jobId);
  await page.setViewportSize({ width: 375, height: 812 });
  await assertReflow(page);
  await page.locator('#back-results').click();
  await expect(page.locator('.wb-scope')).toContainText(jobId.slice(0, 12));
  await page.locator('#wb-all-runs').click();
  assert.equal(new URL(page.url()).searchParams.has('job'), false);
  await assertNoExecution();
});

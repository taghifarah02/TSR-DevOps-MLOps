
import { test, expect } from '@playwright/test'
import path from 'node:path'

test('user uploads a traffic sign and receives a prediction', async ({ page }) => {
  await page.goto('/')

  // Vérifier le chargement de l'application
  await expect(
    page.getByRole('heading', { name: 'Traffic Sign Recognition' })
  ).toBeVisible()

  // Le bouton est désactivé avant l'importation
  const predictButton = page.getByRole('button', {
    name: 'Predict Traffic Sign',
  })
  await expect(predictButton).toBeDisabled()

  // Importer l'image de test
  const imagePath = path.join(
    process.cwd(),
    'e2e',
    'fixtures',
    'traffic-sign.png'
  )

  await page.locator('#image-upload').setInputFiles(imagePath)

  // Vérifier l'aperçu et activer le bouton
  await expect(
    page.getByRole('img', { name: 'Traffic sign preview' })
  ).toBeVisible()

  await expect(predictButton).toBeEnabled()

  // Lancer la prédiction
  await predictButton.click()

  // Vérifier le résultat retourné par l'API
  const resultSection = page.locator('.prediction-result')
  await expect(resultSection).toBeVisible({ timeout: 60_000 })

  await expect(resultSection.locator('h3')).not.toBeEmpty()
  await expect(resultSection).toContainText('Class ID:')
  await expect(resultSection).toContainText('Confidence')
})

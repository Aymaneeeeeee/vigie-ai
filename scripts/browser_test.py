"""End-to-end test against running API + Vite, with real model inference."""
import json
from pathlib import Path
import sys
from playwright.sync_api import sync_playwright, expect

ROOT=Path(__file__).resolve().parents[1]
base=sys.argv[1] if len(sys.argv)>1 else 'http://127.0.0.1:5173'
errors=[]
checks=[]
with sync_playwright() as p:
    browser=p.chromium.launch()
    page=browser.new_page(viewport={'width':1440,'height':1100},device_scale_factor=1)
    page.on('pageerror',lambda error:errors.append(str(error)))
    page.goto(base)
    expect(page.get_by_role('heading',name='Une longueur d’avance sur la fumée.')).to_be_visible()
    expect(page.get_by_text('Système disponible')).to_be_visible()
    expect(page.locator('.stat strong').nth(2)).to_have_text('71.4 %')
    page.screenshot(path=str(ROOT/'docs'/'dashboard.png'),full_page=True)
    checks.append('Dashboard : API connectée, métriques réelles et images chargées')
    page.get_by_role('button',name='Faux positif FP',exact=True).click()
    expect(page.locator('.demo-tabs button.selected')).to_contain_text('Faux positif')
    page.get_by_role('button',name='Lire la séquence',exact=True).click()
    page.wait_for_timeout(850)
    page.get_by_role('button',name='Pause',exact=True).click()
    checks.append('Démonstration : choix FP et lecture des observations')
    page.get_by_role('button',name='Comparaison',exact=True).click()
    expect(page.get_by_role('heading',name='Comparer au même seuil exploré : 0.21')).to_be_visible()
    page.locator('select').select_option('local')
    expect(page.get_by_role('heading',name='Comparer au même seuil exploré : 0.46')).to_be_visible()
    expect(page.locator('.stat strong').nth(2)).to_have_text('85.7 %')
    checks.append('Comparaison : changement de modèle, seuil de validation et métriques actualisées')
    page.locator('select').select_option('lstm')
    page.get_by_role('button',name='Détection vidéo',exact=True).click()
    page.get_by_label('Fichier vidéo').set_input_files(str(ROOT/'runtime'/'demo-test.mp4'))
    page.locator('input[type=number]').first.fill('1')
    page.get_by_role('checkbox').check()
    page.get_by_role('button',name='Analyser la vidéo',exact=True).click()
    expect(page.get_by_text('Terminée',exact=True)).to_be_visible(timeout=120000)
    expect(page.get_by_text('Essai hors distribution : cadence différente de l’entraînement.')).to_be_visible()
    checks.append('Import MP4 : décodage FFmpeg, inférence réelle, confirmation et statut hors distribution')
    page.get_by_role('button',name='Générer une explication de cette analyse').click()
    expect(page.get_by_alt_text('Superposition Grad-CAM')).to_be_visible(timeout=120000)
    checks.append('Grad-CAM : calcul réel et superposition affichée')
    page.get_by_role('button',name='Historique',exact=True).click()
    expect(page.get_by_role('cell',name='demo-test.mp4',exact=True)).to_be_visible()
    page.get_by_role('button',name='Supprimer demo-test.mp4',exact=True).click()
    expect(page.get_by_role('cell',name='demo-test.mp4',exact=True)).to_have_count(0)
    checks.append('SQLite : consultation et suppression de l’analyse')
    mobile=browser.new_page(viewport={'width':390,'height':844},is_mobile=True)
    mobile.goto(base)
    expect(mobile.get_by_role('heading',name='Une longueur d’avance sur la fumée.')).to_be_visible()
    assert mobile.evaluate('document.documentElement.scrollWidth <= window.innerWidth'),'Débordement horizontal mobile'
    mobile.screenshot(path=str(ROOT/'docs'/'mobile.png'),full_page=True)
    mobile.get_by_role('button',name='Menu',exact=True).click()
    mobile.get_by_role('button',name='Performances',exact=True).click()
    expect(mobile.get_by_role('heading',name='La mesure, sans compromis.')).to_be_visible()
    checks.append('Mobile 390 px : aucun débordement et navigation fonctionnelle')
    browser.close()
assert not errors,errors
result={'base':base,'checks':checks,'javascript_errors':errors}
(ROOT/'docs'/'browser-tests.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps(result,ensure_ascii=True,indent=2))
